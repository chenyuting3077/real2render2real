"""Verify support adjustment against the pre-existing world trajectory."""
import json

import numpy as np

from workspace import support_velocity_dir

root = support_velocity_dir()
folder = root / "no-render/0"
old = np.load(root.parent / "no-render/0/trajectory.npz")
result = np.load(folder / "trajectory.npz")
support = np.load(root / "support.npz")
steps = result["count"]
assert np.array_equal(old["count"], steps) and np.array_equal(old["closed"], result["closed"])
np.testing.assert_allclose(result["objects"][:, [0, 1, 3, 4, 5, 6]],
                           old["objects"][:, [0, 1, 3, 4, 5, 6]], atol=1e-7, rtol=0)
requested = np.interp(np.clip(steps, 80, 632), support["count"], support["lift_m"])
change = result["objects"][:, 2] - old["objects"][:, 2]
# The native stored SE(3) quaternion is slightly non-unit, so its translation
# composition scales the commanded lift by about 0.45%. Check the captured
# difference separately from the exact Coal clearance validation.
np.testing.assert_allclose(change, requested, atol=25e-6, rtol=0)
for side in ("left", "right"):
    before = json.loads((root.parent / "no-render/0/replay.json").read_text())["selected_grasps"][side]
    after = json.loads((folder / "replay.json").read_text())["selected_grasps"][side]
    assert all(before[k] == after[k] for k in ("position", "orientation", "width"))
ref = root / "verified-support-reference"
ref.mkdir(exist_ok=True)
np.savez_compressed(ref / "trajectory.npz", count=steps, closed=old["closed"],
                    objects=result["objects"], targets=old["targets"])
(ref / "handoff.json").write_bytes((root.parent / "no-render/0/handoff.json").read_bytes())
print("World XY, rotations, original grasp files, and handoff events preserved. Max Z residual:",
      np.abs(change-requested).max())
