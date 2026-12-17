"""Convert measured OpenArm handover exports to the lab's LeRobot v3 schema."""

import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

import av
import numpy as np
import pyarrow.parquet as pq

from camera_calibration import CAMERA_ROLES, IMAGE_VALIDATED, validate_camera_calibration

ACTION_DEFINITION = "next observed joint position delta (rad) and absolute next finger position (m)"
SIDES = ("right", "left")
MOTOR_NAMES = [f"{side[0].upper()}J{i}.pos" for i in range(1, 9) for side in SIDES]
HANDOFF = [[False, False], [False, True], [True, True], [True, False], [False, False]]
IMAGE = "observation.images."


def read_episode(root, fps, calibration, *, camera_smoke=False, image_validated=False):
    manifest = json.loads((root / "manifest.json").read_text())
    validation = manifest.get("validation", {})
    expected_classification = "camera-smoke" if camera_smoke else "training"
    if image_validated:
        expected_classification = IMAGE_VALIDATED
    if (manifest.get("training_eligible") is not (expected_classification == "training")
            or manifest.get("classification") != expected_classification
            or validation.get("measured_isaac") is not True
            or validation.get("status") != "kinematic_checks_passed" or validation.get("failures") != {}
            or set(validation.get("compared_reference_fields", ())) != {"count", "closed", "objects", "targets"}
            or validation.get("handoff_command_order") != HANDOFF):
        raise ValueError(f"{root}: full measured Isaac acceptance is required")
    dt = manifest["dt"]
    length = manifest["transitions"]
    if (not np.isclose(dt, 1 / 60, rtol=0, atol=1e-10) or validation.get("dt") != dt
            or length < 2 or manifest["observations"] != length + 1
            or validation.get("samples", 0) < 4 * length + 1
            or manifest.get("action_definition") != ACTION_DEFINITION
            or manifest.get("gripper_binary_order") != ["left", "right"]):
        raise ValueError(f"{root}: inconsistent validation coverage or source format")

    episode = manifest["episode_index"]
    rows = pq.read_table(root / f"episode_{episode:06d}.parquet").to_pydict()
    start, end = manifest["source_steps"]
    if (end != start + length or not np.array_equal(rows["frame_index"], np.arange(length))
            or not np.array_equal(rows["episode_index"], np.full(length, episode))
            or not np.array_equal(rows["sim_step"], np.arange(start, end))
            or not np.allclose(rows["timestamp"], np.arange(length) * dt, rtol=0, atol=1e-8)):
        raise ValueError(f"{root}: inconsistent time or episode indexing")

    names = manifest["joint_names"]
    joints = np.asarray(rows["joint_position"], dtype=np.float64)
    actions = np.asarray(rows["actions"], dtype=np.float64)
    order = [names.index(f"openarm_{side}_joint{i}") for i in range(1, 8) for side in SIDES]
    fingers = [names.index(f"openarm_{side}_finger_joint1") for side in SIDES]
    if (len(names) != 16 or len(set(names)) != 16 or joints.shape != (length, 16)
            or actions.shape != joints.shape or not np.isfinite(joints).all()
            or not np.isfinite(actions).all()):
        raise ValueError(f"{root}: invalid joint arrays")
    next_joints = joints + actions
    next_joints[:, fingers] = actions[:, fingers]
    np.testing.assert_allclose(next_joints[:-1], joints[1:], rtol=0, atol=5e-7)
    positions = np.vstack((joints, next_joints[-1:]))

    closed = np.asarray(rows["gripper_binary_cmd"])
    if closed.shape != (length, 2) or closed.dtype != np.bool_:
        raise ValueError(f"{root}: invalid gripper events")
    # The measured audit includes the terminal command. The Parquet omits the
    # terminal observation, which may itself carry the final open/open event.
    closed = np.vstack((closed, HANDOFF[-1]))
    phase_edges = np.r_[True, np.any(closed[1:] != closed[:-1], axis=1)]
    if closed[phase_edges].tolist() != HANDOFF:
        raise ValueError(f"{root}: incomplete gripper event stream")
    stride = 60 // fps
    starts = np.arange(0, length - stride + 1, stride)
    endpoints = starts + stride
    sampled_cmd = closed[endpoints]
    sampled_edges = np.r_[True, np.any(sampled_cmd[1:] != sampled_cmd[:-1], axis=1)]
    if sampled_cmd[sampled_edges].tolist() != HANDOFF:
        raise ValueError(f"{root}: {fps} Hz would lose or merge a gripper event")

    signs, offsets, opened, shut = [], [], [], []
    for i in range(1, 8):
        for side in SIDES:
            signs.append(calibration[side]["sign"][f"joint{i}"])
            offsets.append(calibration[side]["offset_rad"][f"joint{i}"])
    for side in SIDES:
        opened.append(calibration[side]["gripper"]["open_raw"])
        shut.append(calibration[side]["gripper"]["closed_raw"])
    if (not np.isin(signs, [-1, 1]).all() or not np.isfinite([*offsets, *opened, *shut]).all()
            or np.any(np.asarray(opened) == shut)):
        raise ValueError("Invalid lab motor calibration")
    motor_joints = positions[:, order] * signs + offsets
    finger_state = shut + np.clip(positions[:, fingers] / 0.044, 0, 1) * (np.asarray(opened) - shut)
    state = np.column_stack((motor_joints[starts], finger_state[starts])).astype(np.float32)
    action = np.column_stack((motor_joints[endpoints], np.where(sampled_cmd[:, ::-1], shut, opened)))
    events = [{"source_tick": int(t), "output_action_frame": int((t - 1) // stride),
               "closed_left_right": closed[t].tolist()} for t in np.flatnonzero(phase_edges)[1:]]
    return manifest, starts, state, action.astype(np.float32), events


def frames(path, starts, length, shape):
    with av.open(str(path)) as container:
        stream, = container.streams.video
        if stream.average_rate != 60 or (stream.height, stream.width, 3) != shape:
            raise ValueError(f"{path}: unexpected source fps or image shape")
        selected = iter(starts)
        target = next(selected, None)
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.pts * frame.time_base != Fraction(index, 60):
                raise ValueError(f"{path}: unexpected timestamp at frame {index}")
            count += 1
            if index == target:
                yield frame.to_ndarray(format="rgb24")
                target = next(selected, None)
        if count != length or target is not None:
            raise ValueError(f"{path}: video and Parquet lengths disagree")


def check_camera_rig(root, manifest, camera_smoke, *, image_validated=False):
    rig = manifest.get("camera_rig", {})
    expected = "nominal_uncalibrated" if camera_smoke else "calibrated"
    if image_validated:
        expected = IMAGE_VALIDATED
    if rig.get("status") != expected or (not camera_smoke and not rig.get("calibration_sha256")):
        raise ValueError(f"{root}: expected {expected} three-camera capture")
    validate_camera_calibration(rig)
    raw = (root / "camera_ticks.npz").read_bytes()
    if sha256(raw).hexdigest() != manifest.get("camera_ticks_sha256"):
        raise ValueError(f"{root}: camera tick evidence hash differs")
    with np.load(BytesIO(raw)) as ticks:
        first, last = manifest["source_steps"]
        frames = ticks["sensor_frame"]
        if (ticks["roles"].tolist() != list(CAMERA_ROLES)
                or not np.array_equal(ticks["sim_step"], np.arange(first, last + 1))
                or frames.shape != (manifest["observations"], len(CAMERA_ROLES))
                or not np.all(np.diff(frames, axis=0) == 1)):
            raise ValueError(f"{root}: camera tick evidence differs from the episode")


def convert(sources, output, repo_id, reference_root, calibration_path, camera_map, single_camera, fps,
            *, three_camera_smoke=False, image_validated=False):
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_metadata import CODEBASE_VERSION

    if fps not in (30, 60):
        raise ValueError("Output fps must be 30 or 60")
    if sum((single_camera, three_camera_smoke, image_validated)) > 1:
        raise ValueError("Choose one nonstandard camera mode")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    reference = json.loads((reference_root / "meta/info.json").read_text())
    if (reference["codebase_version"] != CODEBASE_VERSION or CODEBASE_VERSION != "v3.0"
            or reference["fps"] != 30 or reference["robot_type"] != "openarm_umeow"):
        raise ValueError("Expected the lab's OpenArm v3.0 30 Hz reference dataset")
    features = {}
    for key in ("observation.state", "action"):
        feature = reference["features"][key]
        if feature["names"] != MOTOR_NAMES or feature["shape"] != [16] or feature["dtype"] != "float32":
            raise ValueError(f"Unsupported lab feature {key}")
        features[key] = feature
    required = {"body_cam"} if single_camera else set(CAMERA_ROLES)
    if not single_camera and camera_map != {role: role for role in CAMERA_ROLES}:
        raise ValueError("Three-camera conversion requires the canonical source camera roles")
    if set(camera_map.values()) != required or len(camera_map) != len(required):
        raise ValueError(f"Provide a distinct measured source camera for each of {sorted(required)}")
    for cam in required:
        feature = reference["features"][IMAGE + cam]
        if feature["dtype"] != "video" or feature["shape"] != [480, 640, 3]:
            raise ValueError(f"Unexpected lab camera schema for {cam}")
        features[IMAGE + cam] = {k: feature[k] for k in ("dtype", "shape", "names")}
    tasks = pq.read_table(reference_root / "meta/tasks.parquet").to_pandas()
    task, = tasks.index
    calibration = json.loads(calibration_path.read_text())

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lerobot-", dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id, fps, features, root=staging, robot_type=reference["robot_type"],
            encoder_threads=2, video_backend="pyav",
        )
        provenance = []
        for root in sources:
            manifest, starts, state, action, events = read_episode(
                root, fps, calibration, camera_smoke=three_camera_smoke, image_validated=image_validated)
            if not single_camera:
                check_camera_rig(root, manifest, three_camera_smoke, image_validated=image_validated)
            if not set(camera_map).issubset(manifest["cameras"]):
                raise ValueError(f"{root}: camera map refers to unavailable calibrated views")
            with ExitStack() as stack:
                videos = {
                    IMAGE + lab: stack.enter_context(closing(frames(
                        root / f"{cam}.mp4", starts, manifest["transitions"],
                        tuple(features[IMAGE + lab]["shape"]),
                    ))) for cam, lab in camera_map.items()
                }
                for s, a in zip(state, action, strict=True):
                    images = {key: next(video) for key, video in videos.items()}
                    dataset.add_frame({"observation.state": s, "action": a, "task": task, **images})
                for video in videos.values():
                    if next(video, None) is not None:
                        raise ValueError(f"{root}: extra sampled frames")
            dataset.save_episode(parallel_encoding=False)
            provenance.append({
                "source": str(root.resolve()), "source_episode_index": manifest["episode_index"],
                "frames": len(starts), "source_start_step": manifest["source_steps"][0],
                "source_stride": 60 // fps, "gripper_events": events,
                "camera_rig": manifest.get("camera_rig"),
                "camera_ticks_sha256": manifest.get("camera_ticks_sha256"),
            })
        dataset.finalize()
        loaded = LeRobotDataset(repo_id, root=staging, video_backend="pyav")
        if loaded.num_episodes != len(provenance):
            raise ValueError("LeRobot episode count disagrees with conversion")
        shards = sorted((staging / "data").rglob("*.parquet"))
        data = pq.read_table(shards).to_pydict()
        cursor = 0
        for episode, (root, record) in enumerate(zip(sources, provenance, strict=True)):
            _, starts, state, action, _ = read_episode(
                root, fps, calibration, camera_smoke=three_camera_smoke, image_validated=image_validated)
            end = cursor + len(starts)
            for key, expected in {
                "action": action, "observation.state": state,
                "episode_index": np.full(len(starts), episode), "index": np.arange(cursor, end),
                "frame_index": np.arange(len(starts)),
            }.items():
                np.testing.assert_array_equal(data[key][cursor:end], expected)
            np.testing.assert_allclose(data["timestamp"][cursor:end], np.arange(len(starts)) / fps, atol=1e-6)
            for index in (cursor, end - 1):
                sample = loaded[index]
                if sample["task"] != task or any(
                        tuple(sample[key].shape) != (3, 480, 640) for key in loaded.meta.video_keys):
                    raise ValueError("LeRobot image or task read-back failed")
            np.testing.assert_array_equal(action[:-1, :14], state[1:, :14])
            cursor = end
        if cursor != len(loaded) or not {"action", "observation.state"}.issubset(loaded.meta.stats):
            raise ValueError("LeRobot normalization statistics or frame count missing")
        scope = "single_camera_smoke" if single_camera else "lab_schema"
        if three_camera_smoke:
            scope = "three_camera_smoke_uncalibrated"
        if image_validated:
            scope = IMAGE_VALIDATED
        (staging / "meta/r2r2r_conversion.json").write_text(json.dumps({
            "camera_map": camera_map, "scope": scope, "three_camera_training_eligible": scope == "lab_schema",
            "image_validated_training_eligible": image_validated,
            "reference": str(reference_root.resolve()), "fps": fps, "episodes": provenance,
        }, indent=2) + "\n")
        staging.rename(output)
    print(f"Verified {len(provenance)} LeRobot episodes and {cursor} frames at {fps} Hz: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="Accepted R2R2R episode folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Lab VR dataset root")
    parser.add_argument("--calibration", type=Path, required=True, help="Lab motor calibration JSON")
    parser.add_argument("--camera-map", action="append", metavar="SOURCE=LAB", required=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--single-camera-smoke", action="store_true")
    scope.add_argument("--three-camera-smoke", action="store_true",
                       help="Convert only nominal-camera diagnostic data for pipeline verification")
    scope.add_argument("--allow-image-validated", action="store_true",
                       help="Convert measured three-camera captures with image-validated research extrinsics")
    parser.add_argument("--fps", type=int, choices=(30, 60), default=30)
    args = parser.parse_args()
    camera_map = {}
    for item in args.camera_map:
        source, separator, lab = item.partition("=")
        if not separator or not source or not lab or source in camera_map or Path(source).name != source:
            parser.error("--camera-map requires unique camera names in SOURCE=LAB format")
        camera_map[source] = lab
    convert(args.sources, args.output, args.repo_id, args.reference, args.calibration,
            camera_map, args.single_camera_smoke, args.fps, three_camera_smoke=args.three_camera_smoke,
            image_validated=args.allow_image_validated)
