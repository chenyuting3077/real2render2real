"""Check repair invariants and compare against the accepted experiment baseline."""
import json

import numpy as np

from workspace import local_repair_dir

directory = local_repair_dir()
baseline = directory.parent / "index0-rz180/no-render/0"
trial = directory / "no-render/0"


def read(folder, name):
    return json.loads((folder / name).read_text())


def measured(folder):
    validation = read(folder, "validation.json")
    depths = read(folder, "contact-depth.json")["measurements"]
    return dict(validation=validation, depths_mm=depths)


old, new = [np.load(p / "trajectory.npz") for p in (baseline, trial)]
q = np.load(directory / "waypoint-offsets.npz")
closed = old["closed"]
checks = {key: bool(np.array_equal(old[key], new[key])) for key in ("count", "objects", "closed")}
checks.update(
    all_target_orientations=bool(np.array_equal(old["targets"][:, :, 3:], new["targets"][:, :, 3:])),
    fixed_holding_targets=bool(np.array_equal(old["targets"][closed], new["targets"][closed])),
    exact_requested_position_changes=bool(np.allclose(old["targets"][:, :, :3]+q["translation"],
                                                     new["targets"][:, :, :3], atol=1e-9, rtol=0)),
    selected_grasps_unchanged=all(
        read(baseline, "replay.json")["selected_grasps"][s][k] == read(trial, "replay.json")["selected_grasps"][s][k]
        for s in ("left", "right") for k in ("width", "position", "orientation")
    ),
)
if not all(checks.values()):
    raise RuntimeError(checks)

support = read(directory, "baseline-intervals.json")["support"]
points = support["selected_step_bottom_gap_mm"]
adjustments = {
    "align_initial_support": -points["14"],
    "align_final_support": -points["699"],
    "eliminate_largest_penetration": -support["min_gap_mm"],
}
independent = {name: dict(test_lift_mm=dz, initial_gap_mm=points["14"] + dz,
                          final_gap_mm=points["699"] + dz,
                          worst_gap_mm=support["min_gap_mm"] + dz)
               for name, dz in adjustments.items()}
comparison = dict(
    preserved=checks,
    original=measured(baseline), repaired=measured(trial),
    support_height_counterfactual=dict(preserved_world_trajectory=True, applied=False, scenarios=independent),
)
(directory / "comparison.json").write_text(json.dumps(comparison, indent=2))
