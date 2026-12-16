"""Offline paired TCP IK and Coal audit on a preserved replay recording (SI units)."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import coal
import numpy as np
import pinocchio as pin
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from grasp_link_audit import REPO, link_models

URDF = REPO / "data/openarm_description/openarm_bimanual.urdf"
DT = 1 / 60
SIDES = ("left", "right")


def pose(v):
    return pin.SE3(Rotation.from_quat(v[[4, 5, 6, 3]]).as_matrix(), v[:3])


class System:
    def __init__(self, names):
        self.model = m = pin.buildModelFromUrdf(str(URDF))
        self.data = m.createData()
        self.names = list(m.names)[1:]
        self.record = [
            names.index(n.replace("finger_joint2", "finger_joint1")) for n in self.names
        ]
        self.arm = np.array([i for i, n in enumerate(self.names) if "finger" not in n])
        self.vel = np.minimum(
            m.velocityLimit,
            [
                2 if "finger" in n else 2.175 if int(n[-1]) <= 4 else 2.61
                for n in self.names
            ],
        )
        self.models, offsets, self.pairs = link_models(URDF)
        self.names_geo = list(self.models)
        self.frames = {n: m.getFrameId(n) for n in offsets}
        self.offsets = {n: pin.SE3(x[:3, :3], x[:3, 3]) for n, x in offsets.items()}
        self.ab = np.array(
            [
                (self.names_geo.index(a), self.names_geo.index(b))
                for a, b, _ in self.pairs
            ]
        )
        self.centers, self.halves = [], []
        for n, shape in self.models.items():
            if n == "ground":
                self.centers.append(np.zeros(3))
                self.halves.append(np.zeros(3))
                continue
            shape.computeLocalAABB()
            box = shape.aabb_local
            self.centers.append((box.min_ + box.max_) / 2)
            self.halves.append((box.max_ - box.min_) / 2)
        self.vertices = {
            n: s.vertices() for n, s in self.models.items() if n in offsets
        }
        self.distance = coal.DistanceRequest()
        self.contact = coal.CollisionRequest()
        self.contact.enable_contact = True
        self.ground = self.ab[:, 1] == self.names_geo.index("ground")
        self.fingers = np.array([k == "finger_can" for a, b, k in self.pairs])
        self.tcp = [m.getFrameId("openarm_" + s + "_hand_tcp") for s in SIDES]

    def update(self, q):
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

    def jac(self, frame):
        return pin.getFrameJacobian(
            self.model, self.data, frame, pin.LOCAL_WORLD_ALIGNED
        )[:, self.arm]

    def point(self, n, p):
        if n not in self.frames:
            return np.zeros((3, 14))
        f = self.frames[n]
        jac = self.jac(f)
        return jac[:3] - pin.skew(p - self.data.oMf[f].translation) @ jac[3:]

    def geometry(self, obj, closed, margin, linearize=False):
        frames = {n: self.data.oMf[f] * self.offsets[n] for n, f in self.frames.items()}
        frames.update(
            can=obj,
            pad=pin.SE3(np.eye(3), np.array([0.27, 0, 0.14])),
            ground=pin.SE3.Identity(),
        )
        rot = np.array([p.rotation for p in frames.values()])
        xyz = np.array([p.translation for p in frames.values()])
        # Reuse the model ordering, including the three scene objects.
        assert list(frames) == self.names_geo
        centers = np.einsum("ijk,ik->ij", rot, self.centers) + xyz
        half = np.einsum("ijk,ik->ij", abs(rot), self.halves)
        a, b = self.ab.T
        lower = np.linalg.norm(
            np.maximum(abs(centers[a] - centers[b]) - half[a] - half[b], 0), axis=1
        )
        lower[self.ground] = np.maximum((centers - half)[a[self.ground], 2], 0)
        transforms = {
            n: coal.Transform3s(p.rotation, p.translation) for n, p in frames.items()
        }
        minimum = np.inf
        rows, bounds, hits, unexpected, held, violations = [], [], [], [], [], []
        depth = 0.0
        for i in np.argsort(lower):
            if lower[i] > max(minimum, margin + 0.012) + 1e-10 and not self.fingers[i]:
                continue
            A, B, k = self.pairs[i]
            allowed = k == "finger_can" and closed[int(A.startswith("openarm_right"))]
            if B == "ground":
                points = self.vertices[A] @ frames[A].rotation.T + frames[A].translation
                pa = points[np.argmin(points[:, 2])]
                dist = pa[2]
                normal = np.array([0.0, 0.0, 1.0])
                pb = pa - normal * dist
                hit = dist <= 0
            else:
                args = (self.models[A], transforms[A], self.models[B], transforms[B])
                res = coal.DistanceResult()
                dist = coal.distance(*args, self.distance, res)
                pa, pb = res.getNearestPoint1(), res.getNearestPoint2()
                normal = (pa - pb) / max(np.linalg.norm(pa - pb), 1e-12)
                hit = False
                if dist <= 1e-8:
                    contacts = coal.CollisionResult()
                    hit = bool(coal.collide(*args, self.contact, contacts))
                    if hit:
                        c = contacts.getContact(0)
                        dist = -abs(c.penetration_depth)
                        normal = -c.normal
                        pa = pb = c.pos
            name = A + "/" + B
            if k != "finger_can":
                minimum = min(minimum, max(0.0, dist))
            if hit:
                if k == "finger_can":
                    (held if allowed else unexpected).append(name)
                    if not allowed:
                        depth = max(depth, -dist)
                else:
                    hits.append(name)
            if allowed:
                continue
            # Unscheduled finger/object contact must separate. Primary pairs use the study margin.
            required = 0.0 if k == "finger_can" else margin
            if hit or dist < required - 1e-9:
                violations.append(name)
            if linearize and dist < required + 0.012:
                rows.append(normal @ (self.point(A, pa) - self.point(B, pb)))
                bounds.append(required - dist)
        return minimum, hits, unexpected, held, depth, violations, rows, bounds


def solve_step(sys, q, target, obj, closed, margin, last_step):
    if (
        not np.isfinite(q).all()
        or np.any(q < sys.model.lowerPositionLimit - 1e-9)
        or np.any(q > sys.model.upperPositionLimit + 1e-9)
    ):
        return None, "invalid seed"
    sys.update(q)
    J = np.vstack([sys.jac(f) for f in sys.tcp])
    err = np.concatenate(
        [
            np.r_[g.translation - p.translation, pin.log3(g.rotation @ p.rotation.T)]
            for g, p in zip(target, [sys.data.oMf[f] for f in sys.tcp])
        ]
    )
    weights = np.tile([1, 1, 1, 0.15, 0.15, 0.15], 2)
    M = weights[:, None] * J
    # Damped least squares plus temporal regularization on increments.
    H = M.T @ M + np.eye(14) * 0.0005
    drive = M.T @ (weights * err) + 0.0001 * last_step
    ix = sys.arm
    lo = np.maximum(sys.model.lowerPositionLimit[ix] - q[ix], -sys.vel[ix] * DT)
    hi = np.minimum(sys.model.upperPositionLimit[ix] - q[ix], sys.vel[ix] * DT)
    constraints = []
    if margin is not None:
        *_, rows, bounds = sys.geometry(obj, closed, margin, True)
        if rows:
            G = np.array(rows)
            h = np.array(bounds)
            constraints = [dict(type="ineq", fun=lambda x: G @ x - h, jac=lambda x: G)]
    res = minimize(
        lambda x: 0.5 * x @ H @ x - drive @ x,
        np.zeros(14),
        jac=lambda x: H @ x - drive,
        method="SLSQP",
        bounds=list(zip(lo, hi)),
        constraints=constraints,
        options=dict(ftol=1e-10, maxiter=60),
    )
    if not res.success:
        return None, res.message
    trial = q.copy()
    trial[ix] += res.x
    if np.any(res.x < lo - 1e-9) or np.any(res.x > hi + 1e-9):
        return None, "joint bound violation"
    sys.update(trial)
    if margin is not None:
        failed = sys.geometry(obj, closed, margin)[5]
        if failed:
            return None, "nonlinear distance: " + ",".join(failed)
    return trial, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode", choices=["original", "bounded", "collision"], required=True
    )
    parser.add_argument("--mm", type=float, default=0.0)
    parser.add_argument(
        "--verified-velocity-limits",
        type=Path,
        help="Optional JSON of verified physical joint-name limits, rad/s or m/s",
    )
    args = parser.parse_args()
    if not np.isfinite(args.mm) or args.mm < 0:
        parser.error("margin must be finite and nonnegative")
    d = args.recording
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    z = np.load(d / "trajectory.npz")
    names = json.loads((d / "replay.json").read_text())["names"]
    sys = System(names)
    ref = z["joints"][:, sys.record].astype(float)
    q = ref[0].copy()
    if args.verified_velocity_limits:
        for name, limit in json.loads(
            args.verified_velocity_limits.read_text()
        ).items():
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError(f"Invalid speed limit for {name}")
            i = sys.names.index(name)
            sys.vel[i] = min(sys.vel[i], limit)
    # Recover the independently driven second finger from the recorded hand-relative translation.
    links = np.load(d / "links.npz")
    ln = list(links["names"])
    lp = links["poses"]
    for side in SIDES:
        h = lp[:, ln.index("openarm_" + side + "_hand")]
        f = lp[:, ln.index("openarm_" + side + "_left_finger")]
        rot = Rotation.from_quat(h[:, [4, 5, 6, 3]])
        local = rot.inv().apply(f[:, :3] - h[:, :3])
        import xml.etree.ElementTree as ET

        j = ET.parse(URDF).find(f".//joint[@name='openarm_{side}_finger_joint2']")
        origin = np.fromstring(j.find("origin").get("xyz"), sep=" ")
        axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        # Axis is in the joint frame.
        axis = Rotation.from_euler(
            "xyz", np.fromstring(j.find("origin").get("rpy"), sep=" ")
        ).apply(axis)
        ref[:, sys.names.index("openarm_" + side + "_finger_joint2")] = (
            local - origin
        ) @ axis
    q = ref[0].copy()
    if (
        not np.isfinite(q).all()
        or np.any(q < sys.model.lowerPositionLimit)
        or np.any(q > sys.model.upperPositionLimit)
    ):
        raise ValueError(f"Invalid measured initial seed {q}")
    margin = args.mm / 1000 if args.mode == "collision" else None
    rows = []
    path = []
    prev = np.zeros(14)
    solve_s = 0.0
    fk_max = 0.0
    fk_angle = 0.0
    objects = list(map(pose, z["objects"]))
    finger = np.setdiff1d(np.arange(len(q)), sys.arm)
    audit_start = perf_counter()
    for i, t in enumerate(z["count"]):
        obj = objects[i]
        closed = z["closed"][i]
        target = list(map(pose, z["targets"][i]))
        before = q.copy()
        reason = ""
        start = perf_counter()
        if args.mode == "original":
            q = ref[i].copy()
        elif i:
            # Commanded jaw width is preserved. Integrate under the prismatic velocity/position bounds.
            jaw = np.minimum(
                np.maximum(ref[i, finger], sys.model.lowerPositionLimit[finger]),
                sys.model.upperPositionLimit[finger],
            )
            q[finger] += np.minimum(
                np.maximum(jaw - q[finger], -DT * sys.vel[finger]), DT * sys.vel[finger]
            )
            trial, reason = solve_step(sys, q, target, obj, closed, margin, prev)
            if trial is not None:
                q = trial
            else:
                q = before.copy()
        solve_s += perf_counter() - start
        prev = (q - before)[sys.arm]
        sys.update(q)
        if args.mode == "original":
            for n, fid in sys.frames.items():
                actual = pose(lp[i, ln.index(n)])
                p = sys.data.oMf[fid]
                fk_max = max(fk_max, np.linalg.norm(actual.translation - p.translation))
                fk_angle = max(
                    fk_angle, np.linalg.norm(pin.log3(actual.rotation @ p.rotation.T))
                )
        err = [
            (
                np.linalg.norm(sys.data.oMf[f].translation - g.translation),
                np.linalg.norm(pin.log3(g.rotation @ sys.data.oMf[f].rotation.T)),
            )
            for f, g in zip(sys.tcp, target)
        ]
        for fraction in ((1.0,) if i == 0 else (0.25, 0.5, 0.75, 1.0)):
            at_end = fraction == 1
            if at_end:
                o = obj
            else:
                sys.update(before + fraction * (q - before))
                old = objects[i - 1]
                o = pin.SE3(
                    old.rotation
                    @ pin.exp3(fraction * pin.log3(old.rotation.T @ obj.rotation)),
                    old.translation + fraction * (obj.translation - old.translation),
                )
            if at_end:
                sys.update(q)
            clearance, hits, unexpected, held, depth, viol, *_ = sys.geometry(
                o, closed if at_end else z["closed"][i - 1], margin or 0.0
            )
            rows.append(
                dict(
                    step=float(t) - 1 + fraction,
                    min_m=clearance,
                    primary="|".join(hits),
                    unexpected="|".join(unexpected),
                    holding="|".join(held),
                    unexpected_depth_m=depth,
                    violations="|".join(viol),
                    solver_failure=reason if at_end else "",
                    tcp_m=max(e[0] for e in err) if at_end else "",
                    tcp_rad=max(e[1] for e in err) if at_end else "",
                )
            )
        path.append(q.copy())
    ends = [r for r in rows if r["tcp_m"] != ""]
    rates = abs(np.diff(path, axis=0)) / DT
    valid = bool(
        all(not r["violations"] for r in rows)
        and all(
            not r["solver_failure"] and r["tcp_m"] <= 0.02 and r["tcp_rad"] <= 0.45
            for r in ends
        )
        and np.all(rates <= sys.vel + 1e-7)
        and np.all(np.asarray(path) >= sys.model.lowerPositionLimit - 1e-9)
        and np.all(np.asarray(path) <= sys.model.upperPositionLimit + 1e-9)
    )
    (out / "status.json").write_text(
        json.dumps(
            dict(
                accepted=valid,
                scope="sampled kinematic checks only",
                physical_grasp_verified=False,
            )
        )
    )
    with (out / "samples.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez(out / "trajectory.npz", joints=path, names=sys.names, step=z["count"])
    (out / "times.json").write_text(
        json.dumps(
            dict(
                total=perf_counter() - audit_start,
                solve=solve_s,
                fk_link_position_error=fk_max,
                fk_link_angle_error=fk_angle,
            )
        )
    )


if __name__ == "__main__":
    main()
