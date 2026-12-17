"""Wrist optical poses and provenance shared by capture, export and LeRobot."""

import hashlib
import json
from math import isfinite, sqrt

WRIST_PARENTS = {"wrist_cam": "openarm_left_link7", "right_wrist_cam": "openarm_right_link7"}
CAMERA_ROLES = ("body_cam", *WRIST_PARENTS)
IMAGE_SIZE = (640, 480)
VALIDATION_LIMITS = {"held_out_rms_px": 2.0, "method_translation_mm": 5.0, "method_rotation_deg": 0.5}
IMAGE_VALIDATED = "image-validated"


def load_camera_calibration(path=None, *, image_validated=False):
    if path is None:
        if image_validated:
            raise ValueError("An image-validated wrist rig file is required")
        wrists = {
            role: {
                "parent": parent, "position_m": [0.05342, 0.001, 0.12199],
                "orientation_wxyz": [0.68057, -0.19188, -0.19188, 0.68057],
                "intrinsics": [fx, fx, 320.0, 240.0],
            }
            for (role, parent), fx in zip(WRIST_PARENTS.items(), (605.43, 607.79), strict=True)
        }
        rig = dict(status="nominal_uncalibrated", convention="ros_optical",
                   resolution=list(IMAGE_SIZE), wrists=wrists)
    else:
        raw = path.read_bytes()
        rig = json.loads(raw)
        expected = IMAGE_VALIDATED if image_validated else "calibrated"
        if rig.get("status") != expected:
            if image_validated:
                raise ValueError("Expected an image-validated wrist rig")
            raise ValueError("The wrist calibration file must contain verified real-camera measurements")
        rig["calibration_sha256"] = hashlib.sha256(raw).hexdigest()
    validate_camera_calibration(rig)
    return rig


def validate_camera_calibration(rig):
    status = rig.get("status")
    if (status not in {"calibrated", "nominal_uncalibrated", IMAGE_VALIDATED}
            or rig.get("convention") != "ros_optical" or rig.get("resolution") != list(IMAGE_SIZE)
            or set(rig.get("wrists", {})) != set(WRIST_PARENTS)):
        raise ValueError("Invalid wrist camera calibration format")
    for role, parent in WRIST_PARENTS.items():
        wrist = rig["wrists"][role]
        if wrist.get("parent") != parent:
            raise ValueError(f"{role} must be calibrated relative to {parent}")
        for key, size in (("position_m", 3), ("orientation_wxyz", 4), ("intrinsics", 4)):
            values = wrist.get(key, [])
            if (not isinstance(values, list) or len(values) != size
                    or not all(type(x) in (int, float) and isfinite(x) for x in values)):
                raise ValueError(f"Invalid {key} for {role}")
        if abs(sqrt(sum(x*x for x in wrist["orientation_wxyz"])) - 1) > 1e-3:
            raise ValueError(f"{role} orientation must be a unit wxyz quaternion")
        fx, fy, cx, cy = wrist["intrinsics"]
        if min(fx, fy) <= 0 or not (0 <= cx < IMAGE_SIZE[0] and 0 <= cy < IMAGE_SIZE[1]):
            raise ValueError(f"Invalid optical intrinsics for {role}")
        if status == IMAGE_VALIDATED:
            evidence = wrist.get("image_validation", {})
            scores = ("held_out_initial_psnr_db", "held_out_refined_psnr_db", "v3_2_held_out_can_iou")
            if (not wrist.get("serial") or not all(rig.get(key) for key in (
                    "source_dataset", "sources", "validation_method", "limitations"))
                    or rig.get("metrically_calibrated") is not False
                    or any(type(evidence.get(key)) not in (int, float) or not isfinite(evidence[key])
                           for key in scores)
                    or not 0 <= evidence["v3_2_held_out_can_iou"] <= 1
                    or "validation" in wrist):
                raise ValueError(f"{role} lacks image-validation provenance")
        if status == "calibrated":
            metrics = wrist.get("validation", {})
            if not wrist.get("serial") or not rig.get("source_dataset") or any(
                    type(metrics.get(k)) not in (int, float) or not 0 <= metrics[k] <= limit
                    for k, limit in VALIDATION_LIMITS.items()):
                raise ValueError(f"{role} lacks a passing real-camera calibration report")
