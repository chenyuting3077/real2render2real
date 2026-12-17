"""Export one isolated OpenArm recording as Parquet and RGB video."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import h5py
import numpy as np
import pandas as pd

from camera_calibration import CAMERA_ROLES, IMAGE_VALIDATED, WRIST_PARENTS, validate_camera_calibration


def export(recording, output, validation=None):
    started = perf_counter()
    meta = json.loads((recording / "replay.json").read_text())
    training = validation is not None
    if training:
        if (meta.get("classification") != "pending-training-validation" or not meta.get("rendered")
                or "diagnostic-only" in output.resolve().parts
                or "diagnostic-only" in recording.resolve().parts):
            raise ValueError("Training export requires a dedicated render outside diagnostic directories")
        report = json.loads(validation.read_text())
        if (report.get("status") != "kinematic_checks_passed" or report.get("failures") != {}
                or report.get("measured_isaac") is not True
                or set(report.get("compared_reference_fields", ())) != {"count", "closed", "objects", "targets"}):
            raise ValueError("The measured rendering did not pass the required trajectory checks")
        for filename, key in (("trajectory.npz", "trajectory_sha256"), ("links.npz", "links_sha256")):
            if sha256((recording / filename).read_bytes()).hexdigest() != report[key]:
                raise ValueError(f"{filename} does not match the validation report")
    elif meta.get("classification") != "diagnostic-only" or "diagnostic-only" not in output.resolve().parts:
        raise ValueError("Diagnostic recordings can only export to a diagnostic-only directory")
    if (recording / "simulation_failed").exists():
        raise ValueError("The simulation did not complete")
    dt = float(meta["dt"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid capture time step")
    episode = recording / "env_0"
    robot = episode / "robot_data"
    names = (robot / "joint_names.txt").read_text().splitlines()
    with h5py.File(robot / "robot_data.h5") as h5, np.load(recording / "trajectory.npz") as trace:
        joints = h5["joint_angles"][:]
        closed = h5["gripper_binary_cmd"][:]
        tcp = h5["ee_poses"][:]
        steps = trace["count"]
        if (
            names != meta["names"] or not np.array_equal(joints, trace["joints"])
            or not np.array_equal(closed, trace["closed"])
            or not np.allclose(tcp.reshape(-1, 2, 7), trace["ee"], atol=1e-6, rtol=0)
        ):
            raise ValueError("HDF5 and recorded trajectory are out of alignment")
    if len(steps) < 2 or np.any(np.diff(steps) != 1) or not np.isfinite(joints).all():
        raise ValueError("Incomplete diagnostic trajectory")
    if training and (report["dt"] != dt or report["samples"] < 4 * (len(steps) - 1) + 1):
        raise ValueError("Validation does not cover the capture clock and dense trajectory")
    cameras = sorted(p for p in episode.iterdir() if (p / "rgb").is_dir())
    if not cameras:
        raise ValueError("No RGB observations")
    rig = meta.get("camera_rig")
    camera_names = {camera.name for camera in cameras}
    if training and rig is None and camera_names.intersection(WRIST_PARENTS):
        raise ValueError("A wrist-camera training export requires capture calibration provenance")
    if rig is not None:
        validate_camera_calibration(rig)
        if not training or camera_names != set(CAMERA_ROLES):
            raise ValueError("Three-camera capture requires measured validation and all three RGB roles")
        camera_ticks = (recording / "camera_ticks.npz").read_bytes()
        with np.load(recording / "camera_ticks.npz") as ticks:
            frames = ticks["sensor_frame"]
            if (ticks["roles"].tolist() != list(CAMERA_ROLES)
                    or not np.array_equal(ticks["sim_step"], steps)
                    or frames.shape != (len(steps), len(CAMERA_ROLES))
                    or not np.all(np.diff(frames, axis=0) == 1)):
                raise ValueError("Camera ticks differ from the measured trajectory")
    camera_smoke = rig is not None and rig["status"] == "nominal_uncalibrated"
    image_validated = rig is not None and rig["status"] == IMAGE_VALIDATED
    if rig is not None and not camera_smoke and not rig.get("calibration_sha256"):
        raise ValueError("Calibrated capture must identify its calibration file")
    expected = [f"{i:04d}.jpg" for i in range(len(joints))]
    for camera in cameras:
        if sorted(p.name for p in (camera / "rgb").glob("*.jpg")) != expected:
            raise ValueError(f"Incomplete frame sequence for {camera.name}")
    length = len(joints) - 1
    actions = np.diff(joints, axis=0)
    fingers = [i for i, name in enumerate(names) if "finger" in name]
    actions[:, fingers] = joints[1:, fingers]
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(dict(
        episode_index=np.zeros(length, dtype=int), frame_index=np.arange(length),
        sim_step=steps[:-1], timestamp=np.arange(length) * dt,
        joint_position=joints[:-1].tolist(), actions=actions.tolist(),
        ee_poses=tcp[:-1].tolist(), gripper_binary_cmd=closed[:-1].tolist(),
    )).to_parquet(output / "episode_000000.parquet", index=False)
    fps = str(Fraction(1 / dt).limit_denominator(100000))
    for camera in cameras:
        video = output / f"{camera.name}.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-xerror", "-framerate", fps, "-i",
            str(camera / "rgb/%04d.jpg"), "-frames:v", str(length), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-threads", "2", str(video),
        ], check=True)
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(video),
        ], text=True)
        stream = json.loads(probe)["streams"][0]
        if int(stream["nb_read_frames"]) != length or Fraction(stream["avg_frame_rate"]) != Fraction(fps):
            raise ValueError(f"Video timestamp or frame count mismatch for {camera.name}")
    classification = "training" if training else "diagnostic-only"
    if camera_smoke:
        classification = "camera-smoke"
    if image_validated:
        classification = IMAGE_VALIDATED
    manifest = dict(
        classification=classification,
        training_eligible=classification == "training",
        format="single episode Parquet + per-camera MP4", episode_index=0,
        observations=len(joints), transitions=length, dt=dt,
        source_steps=[int(steps[0]), int(steps[-1])],
        joint_names=names, gripper_binary_order=["left", "right"],
        cameras=[p.name for p in cameras],
        action_definition="next observed joint position delta (rad) and absolute next finger position (m)",
        export_seconds=perf_counter() - started,
    )
    if rig is not None:
        (output / "camera_ticks.npz").write_bytes(camera_ticks)
        manifest.update(camera_rig=rig, camera_ticks_sha256=sha256(camera_ticks).hexdigest())
    if training:
        manifest["validation"] = report
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation", type=Path, help="Full measured Isaac validation for a training export")
    args = parser.parse_args()
    export(args.recording, args.output, args.validation)
