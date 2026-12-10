"""Pick one distance-checked local translation waypoint per editable collision segment."""
import argparse
from pathlib import Path
import json

import numpy as np
import pinocchio as pin

from geometry import HandAudit, ROOT, SIDES, coal_pose, dense_poses, pose

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recording", type=Path, default=ROOT.parent / "index0-rz180/no-render/0")
parser.add_argument("--intervals", type=Path, default=ROOT / "baseline-intervals.json")
parser.add_argument("--output-dir", type=Path, default=ROOT)
args = parser.parse_args()
baseline = args.recording
audit = HandAudit(baseline)
trace = audit.trace
count, closed = trace["count"], trace["closed"]
events = json.loads(args.intervals.read_text())["intervals"]
candidate = np.zeros((len(count), 2, 3))
rows = []
finger_open = .044


def unit(v):
    n = np.linalg.norm(v)
    return v/n if n > 1e-10 else v


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3 - 2*x)


for i, side in enumerate(SIDES):
    pairs = [spans for name, spans in events.items()
             if name.startswith(f"target/open/openarm_{side}_")]
    intervals = sorted((s["start"], s["end"]) for spans in pairs for s in spans)
    combined = []
    for lo, hi in intervals:
        if combined and lo <= combined[-1][1] + 2:
            combined[-1][1] = max(combined[-1][1], hi)
        else:
            combined.append([lo, hi])
    for start, end in combined:
        mid = np.searchsorted(count, (start+end)/2)
        next_closed = np.flatnonzero(closed[mid:, i])
        prev_closed = np.flatnonzero(closed[:mid, i])
        lo_bound = count[prev_closed[-1]+1] if prev_closed.size else count[0]
        hi_bound = count[mid+next_closed[0]] if next_closed.size else count[-1]
        # A smoothly blended waypoint reaches full displacement at the event
        # midpoint. Its support is clipped at the untouched contact boundary.
        lead = max(4, int(np.ceil((end-start)/2)))
        left = max(lo_bound, int(np.floor(start)) - lead)
        right = min(hi_bound, int(np.ceil(end)) + lead)
        if right-left < 2:
            continue
        k = (count >= left) & (count <= right)
        ticks = count[k]
        peak = np.clip((start+end)/2, left+1, right-1)
        weights = np.where(ticks <= peak, smooth((ticks-left)/(peak-left)),
                           smooth((right-ticks)/(right-peak)))
        dense = np.linspace(left, right, 4*(right-left)+1)
        dense = dense[~closed[np.searchsorted(count, dense, side="right")-1, i]]
        weight = np.interp(dense, ticks, weights)
        objects = dense_poses(trace["objects"], count, dense)
        targets = dense_poses(trace["targets"][:, i], count, dense)
        refs = []
        q = audit.joints[mid].copy()
        q[audit.fingers[side]] = finger_open
        for t, o in zip(targets, objects, strict=True):
            refs.append((audit.frames(i, q, pose(t)), coal_pose(pose(o))))

        def evaluate(shift):
            hits = 0
            depth = 0.0
            minimum = np.inf
            for (frames, obj), scale in zip(refs, weight, strict=True):
                shifted = {n: pin.SE3(t.rotation, t.translation + scale*shift) for n, t in frames.items()}
                for _, _, distance, hit in audit.distances(shifted, obj, False):
                    hits += int(hit)
                    depth = max(depth, max(0.0, -distance))
                    minimum = min(minimum, distance)
            return hits, depth, float(np.linalg.norm(shift)), minimum

        initial = evaluate(np.zeros(3))
        if not initial[0]:
            rows.append(dict(side=side, original_event=[start, end], support=[int(left), int(right)],
                             command_open_geometry_already_clear=True))
            continue
        # Test a bounded family of displacement directions from the current
        # contact geometry: outward from object, TCP axes, and pad normal.
        t, o = trace["targets"][mid, i], trace["objects"][mid]
        radial = unit(t[:3] - o[:3])
        up = np.array([0., 0., 1.])
        axes = pose(t).rotation.T
        directions = [radial, up, unit(radial + up), unit(radial - up)]
        directions += [sign * axis for axis in axes for sign in (-1, 1)]
        # Scale trials from measured penetration, capped at one jaw span.
        span = 2*finger_open
        scale = min(span, max(initial[1], span/16))
        magnitudes = sorted(set(min(span, f*scale) for f in (.5, 1, 1.5, 2, 3, 4)))
        best = (initial, np.zeros(3))
        for direction in directions:
            if not np.any(direction):
                continue
            for magnitude in magnitudes:
                displacement = magnitude * direction
                score = evaluate(displacement)
                if score[:3] < best[0][:3]:
                    best = (score, displacement)
                if score[0] == 0:
                    break
        score, shift = best
        if score[:3] < initial[:3]:
            candidate[k, i] += weights[:, None] * shift
        rows.append(dict(side=side, original_event=[start, end], support=[int(left), int(right)],
                         max_shift_mm=float(np.linalg.norm(shift)*1000), shift_world_m=shift.tolist(),
                         before=dict(hits=initial[0], peak_depth_mm=initial[1]*1000, min_clearance_mm=initial[3]*1000),
                         after=dict(hits=score[0], peak_depth_mm=score[1]*1000, min_clearance_mm=score[3]*1000)))

assert not np.any(candidate[closed])
args.output_dir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output_dir / "waypoint-offsets.npz", step=count, translation=candidate)
(args.output_dir / "waypoints.json").write_text(json.dumps(
    dict(max_allowed_shift_m=2*finger_open, segments=rows), indent=2))
print(json.dumps(rows, indent=2))
