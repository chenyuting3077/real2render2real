"""Contrast achieved and commanded hand collision geometry on a recorded trajectory."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys

import coal
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvp_validate import System, dense_poses, joint_sequence, pose

from workspace import local_repair_dir

ROOT = local_repair_dir()
SIDES = ("left", "right")


def coal_pose(transform):
    return coal.Transform3s(transform.rotation, transform.translation)


class HandAudit:
    def __init__(self, recording):
        self.trace = dict(np.load(recording / "trajectory.npz"))
        self.meta = json.loads((recording / "replay.json").read_text())
        self.system = System(self.meta["names"])
        self.joints = joint_sequence(self.system, self.trace, np.load(recording / "links.npz"))
        self.hands = {s: [f"openarm_{s}_{n}" for n in ("hand", "left_finger", "right_finger")] for s in SIDES}
        self.fingers = {s: [self.system.names.index(f"openarm_{s}_finger_joint{i}") for i in (1, 2)]
                        for s in SIDES}
        self.pad = coal.Transform3s(np.eye(3), np.array([.27, 0, .14]))
        self.contact = coal.CollisionRequest()
        self.contact.enable_contact = True
        self.contact.num_max_contacts = 16
        self.distance = coal.DistanceRequest()

    def frames(self, index, positions, target=None):
        self.system.update(positions)
        frames = {n: self.system.data.oMf[self.system.frames[n]] * self.system.offsets[n]
                  for n in self.hands[SIDES[index]]}
        if target is None:
            return frames
        inverse = self.system.data.oMf[self.system.tcp[index]].inverse()
        return {n: target * inverse * t for n, t in frames.items()}

    def signed(self, link, t, obstacle, world):
        models = self.system.models
        a = (models[link], coal_pose(t), models[obstacle], world)
        res = coal.CollisionResult()
        if coal.collide(*a, self.contact, res):
            return -max((abs(c.penetration_depth) for c in res.getContacts()), default=0.0), True
        return float(coal.distance(*a, self.distance, coal.DistanceResult())), False

    def distances(self, frames, obj, closed):
        for n, t in frames.items():
            for obstacle, tf in (("can", obj), ("pad", self.pad)):
                expected = bool(closed and "finger" in n and obstacle == "can")
                dist, hit = self.signed(n, t, obstacle, tf)
                yield f"{n}/{obstacle}", expected, dist, hit


def segments(events):
    result = {}
    for key, rows in events.items():
        spans = []
        for step, distance in rows:
            if not spans or step - spans[-1]["end"] > .251:
                spans.append(dict(start=step, end=step, samples=0, peak_depth_mm=0.0))
            span = spans[-1]
            span["end"] = step
            span["samples"] += 1
            span["peak_depth_mm"] = max(span["peak_depth_mm"], 1000 * max(0, -distance))
        result[key] = spans
    return result


def run(recording, output):
    a = HandAudit(recording)
    counts, closed = a.trace["count"], a.trace["closed"]
    samples = np.linspace(counts[0], counts[-1], (len(counts) - 1)*4 + 1)
    objects = dense_poses(a.trace["objects"], counts, samples)
    targets = [dense_poses(a.trace["targets"][:, i], counts, samples) for i in range(2)]
    q = np.stack([np.interp(samples, counts, col) for col in a.joints.T], axis=-1)
    rows = defaultdict(list)
    discrepancy = defaultdict(int)
    can_vertices = a.system.models["can"].points()
    support = []
    for k, (step, object_pose, joints) in enumerate(zip(samples, objects, q, strict=True)):
        obj_pin = pose(object_pose)
        obj = coal_pose(obj_pin)
        state = closed[k // 4]
        bottom = (can_vertices @ obj_pin.rotation.T + obj_pin.translation)[:, 2].min()
        support.append([float(step), float((bottom - .28)*1000)])
        support_distance, support_hit = a.signed("can", obj_pin, "pad", a.pad)
        if support_hit and support_distance < -1e-6:
            rows["actual/support/can/pad"].append([float(step), support_distance])
        for i, side in enumerate(SIDES):
            actual = dict((n, (expected, dist, hit)) for n, expected, dist, hit in
                          a.distances(a.frames(i, joints), obj, state[i]))
            target = dict((n, (expected, dist, hit)) for n, expected, dist, hit in
                          a.distances(a.frames(i, joints, pose(targets[i][k])), obj, state[i]))
            for n, (expected, dist, hit) in actual.items():
                target_hit = target[n][2]
                status = "scheduled" if expected else ("closed" if state[i] else "open")
                if hit:
                    rows[f"actual/{status}/{n}"].append([float(step), dist])
                    discrepancy[f"{status}/{n}/{'also_target' if target_hit else 'actual_only'}"] += 1
                if target_hit:
                    rows[f"target/{status}/{n}"].append([float(step), target[n][1]])
    support = np.asarray(support)
    interesting = [14, 79, 176, 422, 470, 494, 632, int(counts[-1])]
    measured = dict(
        convention="positive clearance above pad top; original track unchanged",
        selected_step_bottom_gap_mm={i: float(support[support[:, 0] == i, 1][0]) for i in interesting if counts[0] <= i <= counts[-1]},
        min_gap_mm=float(support[:, 1].min()), min_gap_step=float(support[support[:, 1].argmin(), 0]),
    )
    output.write_text(json.dumps(dict(samples=len(samples), geometry_comparison=dict(discrepancy),
                                      intervals=segments(rows), support=measured), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.recording, args.output)
