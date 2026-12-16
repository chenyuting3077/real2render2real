"""Measure pad-relative geometry and derive contact-only corrections."""

import json

import coal
import numpy as np
import pinocchio as pin
from scipy.ndimage import maximum_filter1d, gaussian_filter1d

from workspace import support_velocity_dir

root = support_velocity_dir()
from geometry import HandAudit, coal_pose, dense_poses, pose

a = HandAudit(root.parent / "no-render/0")
counts = a.trace["count"]
steps = np.linspace(counts[0], counts[-1], (len(counts)-1)*4+1)
objs = dense_poses(a.trace["objects"], counts, steps)
targets = dense_poses(a.trace["targets"][:, 1], counts, steps)
q = np.stack([np.interp(steps, counts, col) for col in a.joints.T], axis=-1)
verts = a.system.models["can"].points()
top = .28
guard = 5e-5  # 50 μm numerical clearance for touching-triangle geometry
gap = np.array([(verts @ (p := pose(v)).rotation.T + p.translation)[:, 2].min()-top for v in objs])
# Max over each interpolation neighbourhood, then blend only across the
# support envelope. The blend is a majorant, with exact zeros in clear air.
required = np.maximum(guard-gap, 0)
knot_lower = maximum_filter1d(required, size=9, mode="nearest")[::4]
envelope = maximum_filter1d(knot_lower, size=7, mode="nearest")
lift = gaussian_filter1d(envelope, sigma=1.0, truncate=2, mode="nearest")
assert np.min(np.interp(steps, counts, lift) + gap) >= guard-1e-8
np.savez_compressed(root / "support.npz", count=counts, lift_m=lift,
                   dense_step=steps, original_gap_m=gap)

right = a.trace["closed"][:, 1][np.searchsorted(counts, steps, side="right")-1]
source = a.meta["selected_grasps"]["right"]
side = 1
finger_bounds = {}
measure = []
cached = []
for j in np.flatnonzero(right):
    obj, target = pose(objs[j]), pose(targets[j])
    frames = a.frames(side, q[j], target)
    reach = np.array([0, 0, np.interp(steps[j], counts, lift)])
    for n, t in frames.items():
        dist, hit = a.signed(n, t, "pad", a.pad)
        finger_world_zmin = float((a.system.vertices[n] @ t.rotation.T+t.translation)[:, 2].min())
        finger_bounds[n] = min(finger_bounds.get(n, np.inf), finger_world_zmin)
        if hit:
            c = coal.CollisionResult()
            coal.collide(a.system.models[n], coal_pose(t), a.system.models["pad"], a.pad, a.contact, c)
            contacts = c.getContacts()
            if contacts:
                deepest = max(contacts, key=lambda x: abs(x.penetration_depth))
                measure.append(dict(step=float(steps[j]), link=n, gap_mm=1000*dist,
                                    contact_normal=deepest.normal.tolist(),
                                    finger_bottom_mm=finger_world_zmin*1000,
                                    support_lift_mm=float(reach[2]*1000)))
        cached.append((n, t, obj.rotation[:, 2], reach))


def worst_after(shift):
    return min(a.signed(n, pin.SE3(t.rotation, t.translation+lift_world+axis*shift),
                        "pad", a.pad)[0] for n, t, axis, lift_world in cached)


baseline_gap = worst_after(0)
lo, hi = 0, 0
if baseline_gap < guard:
    hi = guard
    while hi < source["width"] and worst_after(hi) < guard:
        hi = min(2 * hi, source["width"])
    if worst_after(hi) < guard:
        raise ValueError("No axial correction within one finger's span")
    for _ in range(18):
        mid = (hi+lo)/2
        if worst_after(mid) >= guard:
            hi = mid
        else:
            lo = mid
adjusted = {k:v for k,v in source.items() if k in ("position", "orientation", "width")}
adjusted["position"] = adjusted["position"].copy()
adjusted["position"][2] += hi
(root / "right-support-grasp.json").write_text(json.dumps([adjusted], indent=2))
report = dict(
    pad_top_mm=top*1000, can_local_bottom_mm=float(verts[:,2].min()*1000),
    finger_lowest_target_mm={n: h*1000 for n,h in finger_bounds.items()},
    support=dict(max_lift_mm=float(lift.max()*1000), initial_lift_mm=float(lift[0]*1000),
                 final_lift_mm=float(lift[-1]*1000), unchanged_air_steps=int(np.sum(lift==0)),
                 original_worst_gap_mm=float(gap.min()*1000),
                 corrected_worst_gap_mm=float((gap+np.interp(steps,counts,lift)).min()*1000)),
    worst_held_pad_before_mm=min((row["gap_mm"] for row in measure), default=None),
    worst_held_pad_after_support_only_mm=baseline_gap*1000,
    right_axial_grasp_shift_mm=hi*1000, worst_held_pad_after_shift_mm=worst_after(hi)*1000,
    original_pad_contact_samples=measure,
)
(root / "support-and-grasp.json").write_text(json.dumps(report, indent=2))
print({k:v for k,v in report.items() if k != "original_pad_contact_samples"})
