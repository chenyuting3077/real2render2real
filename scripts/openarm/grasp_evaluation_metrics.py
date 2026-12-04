"""Raw gate, trajectory, contact and timing metrics for a completed fixed-pair sweep."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            )


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def gate_metrics(gate):
    samples = gate["samples"]
    failed = Counter()
    passed = 0
    for sample in samples:
        p, r = sample["position_m"], sample["rotation_rad"]
        if p > 0.02:
            failed[sample["side"] + "_position"] += 1
        if r > 0.45:
            failed[sample["side"] + "_orientation"] += 1
        passed += p <= 0.02 and r <= 0.45
    rate = passed / len(samples)
    accepted = gate["normalized_error"] <= 1
    if accepted != (passed == len(samples)):
        raise ValueError("Gate observations inconsistent with the native decision")
    return dict(
        gate_pass=accepted,
        gate_error=gate["normalized_error"],
        gate_failures=dict(failed),
        ik_sample_success_rate=rate,
        ik_samples=len(samples),
        ik_samples_passed=passed,
        gate_max_position_mm=max(s["position_m"] for s in samples) * 1000,
        gate_max_rotation_deg=float(np.rad2deg(max(s["rotation_rad"] for s in samples))),
        gate_evaluation_s=gate["seconds"],
    )


def trajectory_metrics(folder, baseline):
    replay = read(folder / "replay.json")
    with np.load(folder / "trajectory.npz") as a:
        for k in ("objects", "count", "closed"):
            np.testing.assert_array_equal(a[k], baseline[k])
        np.testing.assert_array_equal(a["targets"][:, 1], baseline["targets"][:, 1])
        count, closed = a["count"], a["closed"]
        targets, actual = a["targets"], a["ee"]
        xyz = np.linalg.norm(actual[:, :, :3] - targets[:, :, :3], axis=-1) * 1000
        angle = np.rad2deg(
            (rot(actual[:, :, 3:].reshape(-1, 4)).inv() * rot(targets[:, :, 3:].reshape(-1, 4))).magnitude()
        ).reshape(closed.shape)
        maxima = np.abs(np.diff(a["joints"], axis=0)).max(axis=0)
    joint_deg, finger_mm = {}, {}
    for name, step in zip(replay["names"], maxima):
        if "finger" in name:
            finger_mm[name] = float(step * 1000)
        else:
            joint_deg[name] = float(np.rad2deg(step))
    status = (xyz <= 20) & (angle <= np.rad2deg(0.45))
    result = dict(
        replay_pass=replay["replay_pass"],
        steps=len(count),
        replay_and_record_s=replay["seconds"],
        full_tcp_pass_rate=float(status.all(axis=1).mean()),
        tcp_position_max_mm=float(xyz.max()),
        tcp_rotation_max_deg=float(angle.max()),
        tcp_position_mean_mm=float(xyz.mean()),
        tcp_rotation_mean_deg=float(angle.mean()),
        max_joint_step_deg=max(joint_deg.values()),
        joint_step_deg=joint_deg,
        finger_step_mm=finger_mm,
    )
    for side_i, side in enumerate(("left", "right")):
        mask = closed[:, side_i]
        result.update(
            {
                f"{side}_tcp_max_mm": float(xyz[:, side_i].max()),
                f"{side}_tcp_max_deg": float(angle[:, side_i].max()),
                f"{side}_holding_tcp_max_mm": float(xyz[mask, side_i].max()),
                f"{side}_holding_tcp_max_deg": float(angle[mask, side_i].max()),
                f"{side}_holding_tcp_pass_rate": float(status[mask, side_i].mean()),
            }
        )

    with (folder / "collision_pairs.csv").open() as f:
        hits = list(csv.DictReader(f))
    by_type = defaultdict(set)
    category_contacts = Counter()
    pair_counts = Counter()
    bad = set()
    finger = defaultdict(set)
    for hit in hits:
        t, a, b, kind = int(hit["count"]), hit["link_a"], hit["link_b"], hit["category"]
        if kind == "robot":
            if "body_link0" in (a + b):
                kind = "torso_arm"
            elif a.split("_")[1] == b.split("_")[1]:
                kind = "same_arm"
            else:
                kind = "inter_arm"
        by_type[kind].add(t)
        category_contacts[kind] += 1
        pair_counts[a + " / " + b] += 1
        if kind == "finger_can":
            finger[a].add(t)
        else:
            bad.add(t)
    result.update(
        collision_steps=len(bad),
        collision_fraction=len(bad) / len(count),
        pair_hit_counts=dict(pair_counts),
    )
    for kind in ("same_arm", "inter_arm", "torso_arm", "arm_can", "finger_can", "pad", "ground"):
        result[kind + "_steps"] = len(by_type[kind])
        result[kind + "_pair_hits"] = category_contacts[kind]
    fingers = {}
    counts = set(map(int, count))
    for i, side in enumerate(("left", "right")):
        held = set(map(int, count[closed[:, i]]))
        f1, f2 = (finger[f"openarm_{side}_{j}_finger"] for j in ("left", "right"))
        for mode, period in (("holding", held), ("nonholding", counts - held)):
            prefix = side + "_" + mode
            fingers[prefix + "_steps"] = len(period)
            fingers[prefix + "_any_finger_steps"] = len(period & (f1 | f2))
            fingers[prefix + "_both_finger_steps"] = len(period & f1 & f2)
            fingers[prefix + "_finger_pair_hits"] = len(period & f1) + len(period & f2)
    result.update(fingers)
    from itertools import accumulate

    past = list(accumulate(closed.any(axis=1), lambda x, y: x or y))
    phase_counts = defaultdict(list)
    for t, (left, right), seen in zip(count, closed, past):
        if left and right:
            phase = "handover"
        elif left:
            phase = "left_transport_right_retreat"
        elif right:
            phase = "right_transport"
        else:
            phase = "retreat" if seen else "approach"
        phase_counts[phase].append(int(t))
    result["phases"] = {
        phase: dict(
            steps=len(ts),
            collision_steps=len(bad.intersection(ts)),
            collision_fraction=len(bad.intersection(ts)) / len(ts),
        )
        for phase, ts in phase_counts.items()
    }
    return result


def frontier(rows, axes):
    feasible = [r for r in rows if r.get("replay_pass")]

    def dominates(a, b):
        return all(a[k] <= b[k] for k in axes) and any(a[k] < b[k] for k in axes)

    return [r["source_id"] for r in feasible if not any(dominates(s, r) for s in feasible)]


def summarize(root, ids, screen_worker_s, elapsed):
    root = Path(root)
    base = read(root / "0" / "handoff.json")["hands"]["left"]["grasp_candidates"][0]
    rows = []
    phases = []
    joint_rows = []
    pair_rows = []
    gate_rows = []
    with np.load(root / "0" / "trajectory.npz") as baseline:
        for cid in ids:
            folder = root / str(cid)
            hands = read(folder / "handoff.json")["hands"]
            left, right = [hands[s]["grasp_candidates"][0] for s in ("left", "right")]
            row = dict(
                source_id=cid,
                generation_type=left["family"],
                group="resampled" if left["family"] == "resampled_contact" else "fixed_center",
                left_grasp=left,
                right_grasp=right,
                handoff=f"{cid}/handoff.json",
                translation_deviation_mm=float(
                    np.linalg.norm(np.subtract(left["position"], base["position"])) * 1000
                ),
                rotation_deviation_deg=float(
                    np.rad2deg((rot(base["orientation"]).inv() * rot(left["orientation"])).magnitude())
                ),
            )
            gate = read(folder / "gate.json")
            row.update(gate_metrics(gate))
            for sample in gate["samples"]:
                gate_rows.append(dict(source_id=cid, **sample))
            row["trajectory_evaluated"] = row["gate_pass"]
            if row["gate_pass"]:
                row.update(trajectory_metrics(folder, baseline))
                row.update(read(folder / "cost.json"))
                for joint, angle in row["joint_step_deg"].items():
                    joint_rows.append(dict(source_id=cid, joint=joint, max_step=angle, unit="deg"))
                for joint, length in row["finger_step_mm"].items():
                    joint_rows.append(dict(source_id=cid, joint=joint, max_step=length, unit="mm"))
                for pair, hits in row["pair_hit_counts"].items():
                    pair_rows.append(dict(source_id=cid, pair=pair, intersecting_steps=hits))
                for phase, data in row["phases"].items():
                    phases.append(dict(source_id=cid, phase=phase, **data))
            cost = row["gate_evaluation_s"] if cid not in (0, 52) else 0.0
            row["attributed_seconds"] = (
                cost + row.get("replay_worker_s", 0.0) + row.get("audit_worker_s", 0.0)
            )
            rows.append(row)
    objectives = {
        "collision_and_left_joint5": ["collision_fraction", "left_joint5_step_deg"],
        "collision_and_nonholding_left_finger": ["collision_fraction", "left_nonholding_any_finger_steps"],
        "collision_posture_and_pose_change": [
            "collision_fraction",
            "max_joint_step_deg",
            "translation_deviation_mm",
            "rotation_deviation_deg",
        ],
    }
    for row in rows:
        if row["trajectory_evaluated"]:
            row["left_joint5_step_deg"] = row["joint_step_deg"]["openarm_left_joint5"]
    pareto = {name: dict(minimize=axes, ids=frontier(rows, axes)) for name, axes in objectives.items()}
    groups = {}
    for name in ("fixed_center", "resampled", "all"):
        subset = [r for r in rows if name == "all" or r["group"] == name]
        full = [r for r in subset if r["trajectory_evaluated"]]
        groups[name] = dict(
            candidates=len(subset),
            gate_pass=len(full),
            replay_pass=sum(r["replay_pass"] for r in full),
            collision=sum(r["collision_steps"] > 0 for r in full),
            zero_collision=sum(r["collision_steps"] == 0 for r in full),
        )
    summary = dict(
        groups=groups,
        pareto=pareto,
        wall_seconds=elapsed,
        gate_sweep_worker_seconds=screen_worker_s,
        attributed_seconds=sum(r["attributed_seconds"] for r in rows),
        coverage="686 discrete 60 Hz steps; 291 tested pairs; no swept test. Finger-can recorded separately at all steps. Adjacent mesh links, link0 vs environment, environment-environment, meshless frames and unmodeled surfaces excluded.",
    )
    for name, obj in [("results", rows), ("summary", summary)]:
        (root / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    write_csv(root / "results.csv", rows)
    write_csv(root / "phases.csv", phases)
    write_csv(root / "joint_steps.csv", joint_rows)
    write_csv(root / "pair_hits.csv", pair_rows)
    write_csv(root / "gate_samples.csv", gate_rows)
