"""Common-clock, velocity-limited replay of the native JaxMP waypoint result."""
import json
from pathlib import Path
import sys

import numpy as np

from workspace import support_velocity_dir

root = support_velocity_dir()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvp_validate import System, dense_poses, joint_sequence, pose


def run():
    source = root / "no-render/0"
    validation = json.loads((source / "validation.json").read_text())
    if not validation["failures"].get("joint_velocity"):
        raise RuntimeError("Fixed-time waypoint did not require retiming")
    output = root / "retimed"
    output.mkdir(exist_ok=False)
    reference = root / "verified-retimed-reference"
    reference.mkdir(exist_ok=False)
    meta = json.loads((source / "replay.json").read_text())
    with np.load(source / "trajectory.npz") as bundle:
        trace = dict(bundle)
    with np.load(source / "links.npz") as links:
        sys_robot = System(meta["names"])
        joints = joint_sequence(sys_robot, trace, links)
        links_names = links["names"].tolist()
    counts = trace["count"]
    closed = trace["closed"]
    dt = meta["dt"]
    old_joints = joints.copy()
    # Native capture writes the closed finger setpoint at the contact frame.
    # Keep the physical finger open at that command edge; close over the
    # following interval, without moving the command edge or changing labels.
    command_edges = {}
    for i, side in enumerate(("left", "right")):
        closes = np.flatnonzero((~closed[:-1,i]) & closed[1:,i]) + 1
        fingers = [sys_robot.names.index(f"openarm_{side}_finger_joint{n}") for n in (1,2)]
        for edge in closes:
            joints[edge, fingers] = joints[edge-1, fingers]
        command_edges[side] = closes.tolist()
    ratio = np.max(np.abs(np.diff(joints, axis=0))/dt/sys_robot.vel, axis=1)
    ticks = np.maximum(1, np.ceil(ratio)).astype(int)
    new_knots = np.r_[0, np.cumsum(ticks)]
    replay_steps = np.arange(new_knots[-1]+1)
    source_stage = np.interp(replay_steps, new_knots, counts)
    source_idx = np.searchsorted(new_knots, replay_steps, side="right")-1
    state = closed[source_idx]
    assert np.array_equal(state[new_knots], closed)
    assert np.array_equal(replay_steps[1:][np.any(state[1:] != state[:-1], axis=1)],
                          new_knots[1:][np.any(closed[1:] != closed[:-1], axis=1)])
    q = np.stack([np.interp(replay_steps, new_knots, col) for col in joints.T], axis=-1)
    objects = dense_poses(trace["objects"], counts, source_stage)
    targets = np.stack([dense_poses(trace["targets"][:, i], counts, source_stage) for i in range(2)], axis=1)
    body_ids = [sys_robot.model.getFrameId(n) for n in links_names]
    if any(i >= len(sys_robot.model.frames) for i in body_ids):
        raise RuntimeError("FK model is missing a recorded body frame")

    def xyz_wxyz(transform):
        import pinocchio as pin
        quaternion = pin.Quaternion(transform.rotation).coeffs()
        return np.r_[transform.translation, quaternion[[3,0,1,2]]]

    # Recover the actual native grasp target in object coordinates (including
    # the original local offset). Recompose it against the retimed world object.
    for i in range(2):
        first = np.flatnonzero(closed[:,i])[0]
        local = pose(trace["objects"][first]).inverse() * pose(trace["targets"][first,i])
        for j in np.flatnonzero(state[:,i]):
            targets[j,i] = xyz_wxyz(pose(objects[j]) * local)
    frames, tcp = [], []
    for config in q:
        sys_robot.update(config)
        frames.append([xyz_wxyz(sys_robot.data.oMf[k]) for k in body_ids])
        tcp.append([xyz_wxyz(sys_robot.data.oMf[k]) for k in sys_robot.tcp])
    lookup = [sys_robot.names.index(x) for x in meta["names"]]
    recorded = dict(count=replay_steps+counts[0], closed=state, objects=objects, targets=targets,
                    joints=q[:,lookup], ee=tcp)
    np.savez_compressed(output/"trajectory.npz", **recorded)
    np.savez_compressed(output/"links.npz", names=links_names, poses=frames)
    np.savez_compressed(output/"native-replay-input.npz", source_step=source_stage, joints=q, names=sys_robot.names)
    meta.update(classification="retimed-kinematic-candidate", replay_pass=None)
    (output/"replay.json").write_text(json.dumps(meta, indent=2))
    for folder in (output, reference):
        (folder/"handoff.json").write_bytes((source/"handoff.json").read_bytes())
    np.savez_compressed(reference/"trajectory.npz", count=recorded["count"], closed=state, objects=objects)
    result = dict(source_frames=len(counts), retimed_frames=len(replay_steps), stretched_intervals=int(sum(ticks>1)),
                  maximum_velocity_ratio=float(np.max(np.abs(np.diff(q, axis=0))/dt/sys_robot.vel)),
                  closing_events={s:[dict(source_step=int(counts[e]), retimed_step=int(new_knots[e]+counts[0]),
                                           widths_before_m=old_joints[e-1, [sys_robot.names.index(f"openarm_{s}_finger_joint{j}") for j in (1,2)]].tolist())
                                     for e in source_events] for s,source_events in command_edges.items()},
                  object_source_knots_preserved=bool(np.array_equal(source_stage[new_knots], counts)))
    (output/"retiming.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run()
