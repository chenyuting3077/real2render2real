"""Import the simbench Pringles image-validated wrist rig and its evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from camera_calibration import IMAGE_SIZE, IMAGE_VALIDATED, WRIST_PARENTS, validate_camera_calibration


def import_rig(research, inventory):
    wrist = research / "sfagen/results/wrist"
    source = research / "sfagen/configs/_openarm_wrist_cameras_refined.yaml"
    fitted = wrist / "calib/refined_spec.yaml"
    initial = wrist / "heldout_t1_initial/summary.json"
    refined = wrist / "heldout_t1_refined/summary.json"
    silhouette = research / "v3_2/outputs/calibration/wrist_calibration.json"
    protocol = wrist / "PROTOCOL.md"
    decision = wrist / "calib/DECISION.md"
    specs = yaml.safe_load(source.read_text())
    if specs != yaml.safe_load(fitted.read_text()):
        raise ValueError("Refined configuration differs from the published fit")
    serials = yaml.safe_load(inventory.read_text())["cameras"]
    before, after = [json.loads(path.read_text())["cameras"] for path in (initial, refined)]
    iou = json.loads(silhouette.read_text())
    rig = {
        "status": IMAGE_VALIDATED,
        "metrically_calibrated": False,
        "convention": "ros_optical",
        "resolution": list(IMAGE_SIZE),
        "source_dataset": "ethanCSL/openarm_pringles_lerobot_real_10_v00@cebdee98",
        "sources": [{"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}
                    for path in (source, fitted, initial, refined, silhouette, protocol, decision, inventory)],
        "validation_method": {
            "refined_psnr": "T1 same-episode novel-view rendering with RAFT, fit on episodes 0–4, held out on 5–9",
            "can_iou": "v3.2 initial-mount can-silhouette fit, measured on held-out images before T1 refinement",
        },
        "limitations": [
            "Image agreement depends on FK, timing, and scene or object reconstruction.",
            "No held-out metric landmark reprojection or independent method agreement was established.",
            "Recorded real-video lag is for offline comparison. Simulation samples all cameras on the state tick.",
            "Isaac RTX ignores aperture offsets. Source principal points are retained for provenance.",
        ],
        "wrists": {},
    }
    for role, parent in WRIST_PARENTS.items():
        key = f"observation.images.{role}"
        spec = specs[key]
        intrinsics = spec["intrinsics"]
        if spec["parent_frame"] != parent or (intrinsics["width"], intrinsics["height"]) != IMAGE_SIZE:
            raise ValueError(f"Inconsistent camera frame or resolution for {role}")
        rotation = np.asarray(spec["R"], dtype=float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-6)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-6)):
            raise ValueError(f"Invalid optical rotation for {role}")
        quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        silhouette_report = iou[spec["arm"]]
        constrained = silhouette_report["mount"]["R_source"] == "constrained can-silhouette fit"
        fit_iou = (silhouette_report["can_silhouette_fit_constrained"]["iou_val"] if constrained
                   else silhouette_report["can_silhouette_fit"]["iou_val_fitted"])
        rig["wrists"][role] = {
            "parent": parent,
            "serial": str(serials[role]["serial"]),
            "position_m": spec["pos"],
            "orientation_wxyz": quat.tolist(),
            "intrinsics": [intrinsics[name] for name in ("fx", "fy", "cx", "cy")],
            "source_video_to_state_lag_frames": spec["lag"],
            "image_validation": {
                "held_out_initial_psnr_db": before[key]["T1"]["render_psnr"],
                "held_out_refined_psnr_db": after[key]["T1"]["render_psnr"],
                "v3_2_held_out_can_iou": fit_iou,
            },
        }
    validate_camera_calibration(rig)
    return rig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path, help="simbench research/sim_free_augmentation")
    parser.add_argument("--camera-inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rig = import_rig(args.research, args.camera_inventory)
    with args.output.open("x") as output:
        json.dump(rig, output, indent=2)
        output.write("\n")
