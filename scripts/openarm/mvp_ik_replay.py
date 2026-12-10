"""Re-solve a complete recorded TCP sequence with the native JaxMP controller."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from real2render2real.isaaclab_viser.controllers.jaxmp_diff_ik_controller import (
    JaxMPBatchedController,
    load_urdf,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy-unbounded", action="store_true")
    parser.add_argument("--smooth", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    urdf = Path(__file__).resolve().parents[2] / "data/openarm_description/openarm_bimanual.urdf"
    names = list(load_urdf(None, urdf).actuated_joint_names)
    home = [0.044 if "finger" in n else 1.570796 if n.endswith("joint4") else 0 for n in names]
    controller = JaxMPBatchedController(
        urdf, 1, 2, [f"openarm_{s}_hand_tcp_joint" for s in ("left", "right")],
        home_pose=home, device="cpu", bound_warm_start=not args.legacy_unbounded,
    )
    controller.smooth = args.smooth
    controller.reset()
    meta = json.loads((args.recording / "replay.json").read_text())
    recorded = np.load(args.recording / "trajectory.npz")
    arrays = dict(recorded)
    indices = [names.index(n) for n in meta["names"] if "finger" not in n]
    arm = ["finger" not in n for n in meta["names"]]
    low, high = np.asarray(controller.kin.limits_lower), np.asarray(controller.kin.limits_upper)
    start = perf_counter()
    solutions = np.stack([np.asarray(controller.compute_ik(t[None]))[0] for t in arrays["targets"]])
    elapsed = perf_counter() - start
    arrays["joints"][:, arm] = np.clip(solutions, low, high)[:, indices]
    np.savez_compressed(args.output / "trajectory.npz", **arrays)
    (args.output / "replay.json").write_text(json.dumps(dict(
        names=meta["names"], dt=meta.get("dt", 1 / 60), classification="diagnostic-only",
        joint_source="offline_ik", ik_seconds=elapsed, smooth=args.smooth,
        bounded_seed=not args.legacy_unbounded,
        raw_out_of_bounds_frames=int(np.any((solutions < low) | (solutions > high), axis=1).sum()),
    ), indent=2))


if __name__ == "__main__":
    main()
