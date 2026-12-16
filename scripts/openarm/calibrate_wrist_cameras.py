"""Fit two link7-to-optical transforms from static ChArUco LeRobot v3 episodes."""

import argparse
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera_calibration import IMAGE_SIZE, WRIST_PARENTS, validate_camera_calibration


def samples(episode, indices, fps, detector, board, chain, parent, motor_names, motor, matrix, distortion,
            real_state_to_sim):
    if indices != sorted(set(indices)) or min(indices) < 0 or max(indices) >= len(episode["state"]):
        raise ValueError("Sample frames must be unique, increasing and within the named episode")
    by_index = {}
    with av.open(episode["video"]) as container:
        stream = container.streams.video[0]
        for image in container.decode(stream):
            index = round((float(image.pts * image.time_base) - episode["t0"]) * fps)
            if index > indices[-1]:
                break
            if index not in indices:
                continue
            if (image.width, image.height) != IMAGE_SIZE or index in by_index:
                raise ValueError(f"Invalid RGB frame {index}")
            corners, ids, *_ = detector.detectBoard(image.to_ndarray(format="gray"))
            if ids is None or len(ids) < 6 or board.checkCharucoCornersCollinear(ids):
                raise ValueError(f"Insufficient ChArUco corners in episode {episode['episode']} frame {index}")
            points = board.getChessboardCorners()[ids.ravel()]
            ok, rvec, tvec = cv2.solvePnP(points, corners, matrix, distortion)
            if not ok or tvec[2, 0] <= 0:
                raise ValueError(f"PnP failed at frame {index}")
            camera_board = np.eye(4)
            camera_board[:3, :3] = cv2.Rodrigues(rvec)[0]
            camera_board[:3, 3] = tvec.ravel()
            base_link = chain.pose(parent, real_state_to_sim(episode["state"][index], motor_names, motor))
            by_index[index] = (base_link, camera_board, points, corners.reshape(-1, 2))
    if set(by_index) != set(indices):
        raise ValueError("Selected frames were not all available in the episode video")
    return [by_index[i] for i in indices]


def solve_mount(fit, held_out, matrix, distortion):
    link, board, *_ = zip(*fit)
    relative = Rotation.from_matrix(np.asarray(link)[:, :3, :3] @ link[0][:3, :3].T).as_rotvec()
    if np.linalg.matrix_rank(relative, tol=np.deg2rad(5)) < 2:
        raise ValueError("Calibration poses must rotate about at least two independent axes")
    mounts = []
    for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI):
        rot, pos = cv2.calibrateHandEye(
            [t[:3, :3] for t in link], [t[:3, 3] for t in link],
            [t[:3, :3] for t in board], [t[:3, 3] for t in board], method=method,
        )
        if not np.isfinite(rot).all() or not np.isfinite(pos).all():
            raise ValueError("Hand-eye fit returned a non-finite transform")
        transform = np.eye(4)
        transform[:3, :3] = rot
        transform[:3, 3] = pos.ravel()
        mounts.append(transform)

    mount, comparison = mounts
    # Use one held-out frame to locate the moved board in base coordinates.
    # Every other held-out frame tests projection through the frozen wrist mount.
    base_board = held_out[0][0] @ mount @ held_out[0][1]
    errors = []
    for base_link, _, points, corners in held_out[1:]:
        camera_board = np.linalg.solve(base_link @ mount, base_board)
        rvec = cv2.Rodrigues(camera_board[:3, :3])[0]
        projected, _ = cv2.projectPoints(points, rvec, camera_board[:3, 3], matrix, distortion)
        errors.extend(np.sum((projected.reshape(-1, 2) - corners)**2, axis=1))
    return mount, dict(
        held_out_rms_px=float(np.sqrt(np.mean(errors))),
        method_translation_mm=float(1000 * np.linalg.norm(mount[:3, 3] - comparison[:3, 3])),
        method_rotation_deg=float(np.rad2deg(Rotation.from_matrix(
            mount[:3, :3].T @ comparison[:3, :3]
        ).magnitude())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--lab-sysid", type=Path, required=True, help="IsaacLab scripts/tools/sysid directory")
    parser.add_argument("--motor-calibration", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="Camera intrinsics and static frame selections")
    parser.add_argument("--square-m", type=float, required=True)
    parser.add_argument("--marker-m", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.marker_m < args.square_m:
        parser.error("Require measured board sizes with 0 < marker < square")
    sys.path.insert(0, str(args.lab_sysid))
    from real_states import load_episodes, real_state_to_sim
    from urdf_fk import URDFChain

    urdf = Path(__file__).resolve().parents[2] / "data/openarm_description/openarm_bimanual.urdf"
    chain = URDFChain(str(urdf))
    motor = json.loads(args.motor_calibration.read_text())
    inputs = json.loads(args.samples.read_text())
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((7, 5), args.square_m, args.marker_m, dictionary)
    detector = cv2.aruco.CharucoDetector(board)
    rig = dict(status="calibrated", convention="ros_optical", resolution=list(IMAGE_SIZE),
               source_dataset=str(args.dataset.resolve()), sample_file=str(args.samples.resolve()),
               board={"squares": [7, 5], "square_m": args.square_m, "marker_m": args.marker_m}, wrists={})
    for role, parent in WRIST_PARENTS.items():
        spec = inputs[role]
        fx, fy, cx, cy = spec["intrinsics"]
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        distortion = np.asarray(spec["distortion"], dtype=float)
        episodes, names, fps = load_episodes(str(args.dataset), role)
        by_id = {e["episode"]: e for e in episodes}
        if (spec["fit"]["episode"] == spec["held_out"]["episode"]
                or len(spec["fit"]["frames"]) < 6 or len(spec["held_out"]["frames"]) < 3):
            raise ValueError("Select at least six fit and three held-out poses in different episodes")
        fit, held_out = [
            samples(by_id[selection["episode"]], selection["frames"], fps, detector, board, chain,
                    parent, names, motor, matrix, distortion, real_state_to_sim)
            for selection in (spec["fit"], spec["held_out"])
        ]
        mount, metrics = solve_mount(fit, held_out, matrix, distortion)
        x, y, z, w = Rotation.from_matrix(mount[:3, :3]).as_quat()
        rig["wrists"][role] = dict(
            parent=parent, position_m=mount[:3, 3].tolist(), orientation_wxyz=[w, x, y, z],
            serial=spec["serial"], intrinsics=spec["intrinsics"], distortion=spec["distortion"],
            fit=spec["fit"], held_out=spec["held_out"], validation=metrics,
        )
        print(role, metrics)
    validate_camera_calibration(rig)
    with args.output.open("x") as output:
        json.dump(rig, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
