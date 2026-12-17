"""Generate and independently accept OpenArm Pringles episodes, one Isaac scene at a time."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

from camera_calibration import IMAGE_VALIDATED, load_camera_calibration

SCRIPTS = Path(__file__).resolve().parent
SUPPORT = SCRIPTS / "support_velocity"


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def generate_episode(candidate, accepted, config, mode, seed, args):
    started = perf_counter()
    candidate.mkdir()
    repaired = candidate / "support-velocity"
    repaired.mkdir()
    rng = random.Random(seed)
    xy = [rng.uniform(-args.xy_m, args.xy_m) for _ in range(2)] if mode == "xy" else [0.0, 0.0]
    yaw_deg = rng.uniform(-args.yaw_deg, args.yaw_deg) if mode == "yaw" else 0.0
    config = config | {
        "seed": seed, "can_xy": [p + d for p, d in zip(config["can_xy"], xy, strict=True)],
        "yaw_offset_rad": math.radians(yaw_deg),
    }
    result = dict(mode=mode, seed=seed, can_xy_m=config["can_xy"], offset_xy_m=xy,
                  offset_yaw_deg=yaw_deg, stage_seconds={}, accepted=False)
    env = os.environ | {"R2R2R_LOCAL_REPAIR_DIR": str(candidate), "PYTHONNOUSERSITE": "1",
                        "OMNI_KIT_ACCEPT_EULA": "YES", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    stage = "prepare"

    def run(name, python, script, *params):
        nonlocal stage
        stage = name
        before = perf_counter()
        with (candidate / f"{name}.log").open("w") as log:
            completed = subprocess.run([python, script, *map(str, params)], env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
        result["stage_seconds"][name] = round(perf_counter() - before, 3)
        if completed.returncode:
            raise RuntimeError(f"{name} exited {completed.returncode}; see {name}.log")

    sim, coal = args.sim_python, args.coal_python
    baseline = candidate / "no-render/0"
    planned = repaired / "retimed"
    capture = repaired / "capture"
    try:
        if mode == "appearance":
            # Appearance-only rerenders use the identical accepted native replay.
            planned.symlink_to(accepted / "retimed", target_is_directory=True)
            (repaired / "no-render").mkdir()
            write(repaired / "no-render/config.json", read(accepted / "no-render/config.json"))
        else:
            baseline.mkdir(parents=True)
            write(baseline.parent / "config.json", config)
            (baseline / "handoff.json").write_bytes((accepted / "retimed/handoff.json").read_bytes())
            run("baseline_native", sim, SUPPORT / "replay_support.py", "--baseline")
            native = read(baseline / "replay.json")
            result["baseline_native_replay_pass"] = native["replay_pass"]
            result["initial_object_xyz_wxyz"] = native["initial_object_xyz_wxyz"]
            intervals = candidate / "baseline-intervals.json"
            run("geometry", coal, SUPPORT / "geometry.py", baseline, intervals)
            run("support_correction", coal, SUPPORT / "support_and_grasp.py")
            support = read(repaired / "support-and-grasp.json")
            result["support"] = support["support"]
            result["right_grasp_shift_mm"] = support["right_axial_grasp_shift_mm"]
            run("waypoint_repair", coal, SUPPORT / "plan.py", "--recording", baseline,
                "--intervals", intervals, "--output-dir", candidate)
            result["waypoints"] = read(candidate / "waypoints.json")["segments"]
            run("repaired_native", sim, SUPPORT / "replay_support.py")
            result["repaired_native_replay_pass"] = read(repaired / "no-render/0/replay.json")["replay_pass"]
            run("retiming", coal, SUPPORT / "retime.py")
            result["retiming"] = read(planned / "retiming.json")
            run("planned_validation", coal, SCRIPTS / "mvp_validate.py", planned, planned,
                planned / "validation.json")
        if mode == "appearance":
            result["retiming"] = read(planned / "retiming.json")
        capture_args = ["capture"]
        if mode == "appearance":
            capture_args += ["--appearance-seed", seed]
        if args.wrist_calibration:
            capture_args += ["--wrist-calibration", args.wrist_calibration]
        if args.image_validated_wrist_calibration:
            capture_args += ["--image-validated-wrist-calibration", args.image_validated_wrist_calibration]
        if args.nominal_wrist_cameras:
            capture_args.append("--nominal-wrist-cameras")
        run("capture", sim, SUPPORT / "capture_retimed.py", *capture_args)
        appearance = read(capture / "replay.json").get("appearance")
        if appearance:
            result["appearance"] = appearance
        run("measured_validation", coal, SCRIPTS / "mvp_validate.py", capture, planned,
            capture / "validation.json", "--measured-isaac")
        episode_name = "camera-smoke-episode-000000" if args.nominal_wrist_cameras else "training-episode-000000"
        if args.image_validated_wrist_calibration:
            episode_name = "image-validated-episode-000000"
        episode = candidate / episode_name
        run("export", sim, SCRIPTS / "mvp_export_diagnostic.py", capture, episode,
            "--validation", capture / "validation.json")
        manifest = read(episode / "manifest.json")
        result["accepted"] = manifest["training_eligible"] is True
        if args.image_validated_wrist_calibration:
            result["accepted"] = manifest["classification"] == IMAGE_VALIDATED
            result["camera_calibration_status"] = manifest["camera_rig"]["status"]
        if manifest["classification"] == "camera-smoke":
            result["camera_smoke_exported"] = True
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        result.update(failure_stage=stage, failure_reason=str(error))
        for report in (capture / "validation.json", planned / "validation.json"):
            if report.is_file():
                result["validation_failures"] = read(report)["failures"]
                break
    finally:
        result["generation_seconds"] = round(perf_counter() - started, 3)
        write(candidate / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replay-config", type=Path, help="Uncorrected grasp and placement configuration")
    parser.add_argument("--sim-python", required=True, type=Path)
    parser.add_argument("--coal-python", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, choices=(1,), default=1)
    parser.add_argument("--max-episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment-placement", action="store_true")
    parser.add_argument("--xy-m", type=float, default=0.005, help="XY half-range per axis in metres")
    parser.add_argument("--yaw-deg", type=float, default=3.0, help="yaw half-range in degrees")
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--wrist-calibration", type=Path)
    cameras.add_argument("--image-validated-wrist-calibration", type=Path)
    cameras.add_argument("--nominal-wrist-cameras", action="store_true")
    args = parser.parse_args()
    if args.wrist_calibration:
        args.wrist_calibration = args.wrist_calibration.resolve()
        load_camera_calibration(args.wrist_calibration)
    if args.image_validated_wrist_calibration:
        args.image_validated_wrist_calibration = args.image_validated_wrist_calibration.resolve()
        load_camera_calibration(args.image_validated_wrist_calibration, image_validated=True)
    if (args.max_episodes < 1 or args.seed < 0 or args.seed + args.max_episodes > 2**32
            or not math.isfinite(args.xy_m) or args.xy_m <= 0
            or not math.isfinite(args.yaw_deg) or args.yaw_deg <= 0):
        parser.error("Require positive episode count and finite positive ranges, with uint32 seeds")
    accepted = args.accepted.resolve()
    if read(accepted / "training-episode-000000/manifest.json").get("training_eligible") is not True:
        parser.error("The appearance reference must be a measured training export")
    config = read(args.replay_config or accepted.parent / "no-render/config.json")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    modes = ("appearance", "xy", "yaw") if args.augment_placement else ("appearance",)
    counts = {mode: {"attempted": 0, "accepted": 0} for mode in modes}
    for i in range(args.max_episodes):
        mode = modes[i % len(modes)]
        directory = args.output_dir / f"candidate-{i:06d}"
        result = generate_episode(directory, accepted, config, mode, args.seed + i, args)
        counts[mode]["attempted"] += 1
        counts[mode]["accepted"] += int(result["accepted"])
        status = "camera smoke exported" if result.get("camera_smoke_exported") else "accepted"
        print(directory.name, mode, result.get("failure_reason", status), flush=True)
        for count in counts.values():
            count["acceptance_rate"] = count["accepted"] / count["attempted"] if count["attempted"] else None
        write(args.output_dir / "summary.json", counts)


if __name__ == "__main__":
    main()
