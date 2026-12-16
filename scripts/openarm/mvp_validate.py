"""Reject invalid handoff trajectories using URDF FK and the preserved Coal audit."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import coal
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from coupled_ik_study import DT, SIDES, URDF, System, pose


def joint_sequence(system, arrays, links):
    """Restore independently driven second fingers from the measured link trace."""
    q = arrays["joints"][:, system.record].astype(float)
    names, data = links["names"].tolist(), links["poses"]
    urdf = ElementTree.parse(URDF)
    for side in SIDES:
        prefix = f"openarm_{side}_"
        name = prefix + "finger_joint2"
        hand, finger = (data[:, names.index(prefix + n)] for n in ("hand", "left_finger"))
        local = Rotation.from_quat(hand[:, [4, 5, 6, 3]]).inv().apply(finger[:, :3] - hand[:, :3])
        joint = urdf.find(f".//joint[@name='{name}']")
        origin = joint.find("origin")
        axis = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(
            np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        )
        q[:, system.names.index(name)] = (local - np.fromstring(origin.get("xyz"), sep=" ")) @ axis
    return q


def dense_poses(frames, knots, samples):
    xyz = np.stack([np.interp(samples, knots, axis) for axis in frames[:, :3].T], axis=-1)
    quat = Slerp(knots, Rotation.from_quat(frames[:, [4, 5, 6, 3]]))(samples).as_quat()
    return np.c_[xyz, quat[:, [3, 0, 1, 2]]]


def audit(folder, reference, factor, allow_grasp_change=False, measured_isaac=False):
    started = perf_counter()
    meta = json.loads((folder / "replay.json").read_text())
    arrays = dict(np.load(folder / "trajectory.npz"))
    baseline = np.load(reference / "trajectory.npz")
    links_path = folder / "links.npz"
    links = np.load(links_path if links_path.is_file() else reference / "links.npz")
    counts, closed = arrays["count"], arrays["closed"]
    if len(counts) < 2 or not np.all(np.diff(counts) == 1):
        raise ValueError("Expected a contiguous trajectory")
    expected_shapes = dict(joints=(len(counts), len(meta["names"])), objects=(len(counts), 7),
                           targets=(len(counts), 2, 7), closed=(len(counts), 2))
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Invalid {name} array")
    if not np.isfinite(links["poses"]).all() or len(links["poses"]) != len(counts):
        raise ValueError("Invalid link recording")
    if not np.isin(closed, [0, 1]).all():
        raise ValueError("Invalid binary gripper schedule")
    system = System(meta["names"])
    q = joint_sequence(system, arrays, links)
    dt = float(meta.get("dt", DT))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid dt")
    low, high = system.model.lowerPositionLimit, system.model.upperPositionLimit
    position = np.maximum(low - q, q - high)
    speed = np.abs(np.diff(q, axis=0)) / dt
    ratio = speed / system.vel
    failures = Counter()
    first = {}

    def fail(reason, step):
        failures[reason] += 1
        first.setdefault(reason, float(step))

    for i in np.flatnonzero(np.any(position > 1e-6, axis=1)):
        fail("joint_position", counts[i])
    for i in np.flatnonzero(np.any(ratio > 1, axis=1)):
        fail("joint_velocity", counts[i + 1])
    phase_order = closed[np.r_[True, np.any(closed[1:] != closed[:-1], axis=1)]].tolist()
    if phase_order != [[False, False], [False, True], [True, True], [True, False], [False, False]]:
        fail("handoff_order", counts[0])
    reference_keys = ("count", "closed", "objects")
    if not allow_grasp_change:
        reference_keys += ("targets",)
    for key in reference_keys:
        if measured_isaac and key == "objects":
            # Isaac stores poses in float32 and normalizes their quaternions.
            actual_q = Rotation.from_quat(arrays[key][:, [4, 5, 6, 3]])
            reference_q = Rotation.from_quat(baseline[key][:, [4, 5, 6, 3]])
            equal = np.allclose(arrays[key][:, :3], baseline[key][:, :3], atol=1e-6, rtol=0)
            equal = equal and np.all((reference_q.inv() * actual_q).magnitude() <= 1e-6)
        else:
            equal = np.array_equal(arrays[key], baseline[key])
        if not equal:
            fail(f"reference_{key}_changed", counts[0])
    metadata = folder / "handoff.json"
    if metadata.is_file() and json.loads(metadata.read_text()) != json.loads(
        (reference / "handoff.json").read_text()
    ):
        fail("reference_grasp_or_events_changed", counts[0])
    if meta.get("replay_pass") is False:
        fail("native_tcp_gate", counts[0])

    samples = np.linspace(counts[0], counts[-1], (len(counts) - 1) * factor + 1)
    objects = dense_poses(arrays["objects"], counts, samples)
    targets = [dense_poses(arrays["targets"][:, i], counts, samples) for i in range(2)]
    dense_q = np.stack([np.interp(samples, counts, col) for col in q.T], axis=-1)
    tcp_max = np.zeros((2, 2))
    pair_hits = Counter()
    held_hits = Counter()
    request = coal.CollisionRequest()
    request.enable_contact = True
    pad = coal.Transform3s(np.eye(3), np.array([0.27, 0, 0.14]))
    for i, (step, joints, obj) in enumerate(zip(samples, dense_q, objects, strict=True)):
        state = closed[i // factor]
        system.update(joints)
        obj = pose(obj)
        _, hits, unexpected, held, _, _, _, _ = system.geometry(obj, state, 0)
        held_hits.update(held)
        for pair in hits + unexpected:
            pair_hits[pair] += 1
            a, b = pair.split("/")
            if b == "can":
                reason = "unexpected_object_contact"
            elif b in ("pad", "ground"):
                reason = "robot_environment_collision"
            elif a.startswith("openarm_body") or b.startswith("openarm_body"):
                reason = "arm_body_collision"
            elif a.startswith("openarm_left") != b.startswith("openarm_left"):
                reason = "inter_arm_collision"
            else:
                reason = "self_collision"
            fail(reason, step)
        transform = coal.Transform3s(obj.rotation, obj.translation)
        for support, transform_support in (("pad", pad), ("ground", coal.Transform3s())):
            result = coal.CollisionResult()
            if coal.collide(system.models["can"], transform, system.models[support],
                            transform_support, request, result):
                if abs(result.getContact(0).penetration_depth) > 1e-6:
                    fail(f"object_{support}_penetration", step)
        for side, frame in enumerate(system.tcp):
            actual = system.data.oMf[frame]
            target = pose(targets[side][i])
            ep = np.linalg.norm(actual.translation - target.translation)
            er = Rotation.from_matrix(actual.rotation.T @ target.rotation).magnitude()
            tcp_max[side] = np.maximum(tcp_max[side], [ep, er])
            if ep > .02 or er > .45:
                fail(f"tcp_{SIDES[side]}_{'closed' if state[side] else 'open'}", step)
            if actual.translation[2] < .285:
                fail(f"tcp_{SIDES[side]}_pad_height", step)
    edge = np.flatnonzero(counts[:-1] == 276)
    axes = [n for n in system.names if n.endswith(("joint3", "joint5"))]
    return dict(
        status="rejected" if failures else "kinematic_checks_passed",
        classification=meta.get("classification", "diagnostic-only"),
        measured_isaac=measured_isaac,
        trajectory_sha256=sha256((folder / "trajectory.npz").read_bytes()).hexdigest(),
        links_sha256=sha256(links_path.read_bytes()).hexdigest() if links_path.is_file() else None,
        compared_reference_fields=list(reference_keys),
        samples=len(samples), dt=dt, seconds=perf_counter() - started,
        failures=dict(failures), first_failure_step=first, collision_pairs=dict(pair_hits),
        scheduled_finger_contacts=dict(held_hits), maximum_tcp_error_m_rad=tcp_max.tolist(),
        maximum_velocity_ratio=float(ratio.max()), uniform_time_scale=max(1., float(ratio.max())),
        max_speed=dict(zip(system.names, speed.max(axis=0).tolist())),
        step_276_to_277_rad={n: float(np.diff(q[:, system.names.index(n)])[edge[0]]) for n in axes} if edge.size else {},
        handoff_command_order=phase_order, physical_handoff_verified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--subdivisions", type=int, default=4)
    parser.add_argument("--allow-grasp-change", action="store_true",
                        help="Audit against this run's TCP targets, preserving the reference object path and events")
    parser.add_argument("--measured-isaac", action="store_true",
                        help="Allow float32 serialization differences when comparing object poses")
    args = parser.parse_args()
    if args.subdivisions < 4:
        parser.error("use at least four subdivisions")
    report = audit(args.recording, args.reference, args.subdivisions, args.allow_grasp_change,
                   args.measured_isaac)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(report["status"], report["failures"])
    if report["status"] == "rejected":
        raise SystemExit(2)
