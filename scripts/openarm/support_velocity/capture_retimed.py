"""Capture an independently validated joint trajectory in the native Isaac scene."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from workspace import support_velocity_dir

root = support_velocity_dir()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_openarm_pringles import _run_simulation


def main():
    source = root / "retimed"
    validation = json.loads((source / "validation.json").read_text())
    if validation["status"] != "kinematic_checks_passed" or validation["failures"]:
        raise ValueError("The input trajectory did not pass full validation")
    config = json.loads((root / "no-render/config.json").read_text())
    output = root / sys.argv[1]
    output.mkdir(exist_ok=False)
    (output / "handoff.json").write_bytes((source / "handoff.json").read_bytes())
    meta = json.loads((source / "replay.json").read_text())
    with np.load(source / "trajectory.npz") as file:
        planned = dict(file)
    with np.load(source / "native-replay-input.npz") as file:
        full = dict(file)
    sys.argv = [
        sys.argv[0], "--task", "bimanual-track", "--grasp-source", "saved",
        "--bimanual-data", str(output / "handoff.json"), "--dig-config", config["dig_config"],
        "--output-dir", str(output), "--num-envs", "1", "--seed", str(config["seed"]),
        "--can-xy", *map(str, config["can_xy"]), "--auto-start", "--headless",
        "--_failure-status-file", str(output / "simulation_failed"),
    ]
    for side, (path, index) in config["saved_grasps"].items():
        sys.argv += [f"--{side}-grasp", path, str(index)]

    def adapt(base):
        class Capture(base):
            def run_simulator(self):
                import torch

                self._setup_joint_maps()
                dt = self.sim.get_physics_dt()
                if dt != meta["dt"] or self.data_logger is None:
                    raise ValueError("Recording clock or logger is unavailable")
                if int(planned["count"][0]) != self.state_machine.config.setup_phase_steps + 1:
                    raise ValueError("First observation would have a nonzero logger index")
                if set(full["names"]) != set(self.robot.joint_names):
                    raise ValueError("The recorded joint layout differs from the Isaac robot")
                if meta["names"] != [self.robot.joint_names[j] for j in self.log_joint_ids]:
                    raise ValueError("The observation layout changed")
                obj = self.scene.rigid_objects["pringles"]
                q = self.robot.data.default_joint_pos.clone()
                obj_state = torch.zeros_like(obj.data.root_state_w)
                origin = self.scene.env_origins[0]
                ids = [self.robot.joint_names.index(name) for name in full["names"]]
                replay_q = torch.as_tensor(full["joints"], dtype=q.dtype, device=q.device)
                replay_obj = torch.as_tensor(planned["objects"], dtype=q.dtype, device=q.device)
                measured = {name: [] for name in ("joints", "ee", "objects")}
                links = []
                capture_seconds = 0.0
                self.render_wrapped_impl()  # Set the native capture camera extrinsics.
                self.sim.render()
                for i, count in enumerate(planned["count"]):
                    if not self.simulation_app.is_running():
                        raise RuntimeError("Isaac closed before the end of the recording")
                    q[0, ids] = replay_q[i]
                    obj_state[0, :3] = replay_obj[i, :3] + origin
                    obj_state[0, 3:7] = torch.nn.functional.normalize(replay_obj[i, 3:7], dim=0)
                    self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
                    obj.write_root_state_to_sim(obj_state)
                    self.sim.forward()
                    self.robot.update(dt)
                    obj.update(dt)
                    self.state_machine.l_gripper_closed, self.state_machine.r_gripper_closed = map(
                        bool, planned["closed"][i]
                    )
                    started = perf_counter()
                    self.sim.render()
                    self.isaac_viewport_camera.update(0, force_recompute=True)
                    self.render_wrapped_impl()
                    capture_seconds += perf_counter() - started
                    self._log_data(int(count))
                    lp, lq = self._get_ee_poses("left")
                    rp, rq = self._get_ee_poses("right")
                    measured["ee"].append(torch.stack((torch.cat((lp, lq), dim=1),
                                                        torch.cat((rp, rq), dim=1)), dim=1)[0].cpu().numpy())
                    actual_q = self.robot.data.joint_pos[0]
                    if not torch.allclose(actual_q[ids], replay_q[i], atol=1e-6, rtol=0):
                        raise RuntimeError(f"Measured joint state differs at step {count}")
                    measured["joints"].append(actual_q[self.log_joint_ids].cpu().numpy())
                    actual_obj = obj.data.root_state_w[0, :7].clone()
                    actual_obj[:3] -= origin
                    measured["objects"].append(actual_obj.cpu().numpy())
                    body = self.robot.data.body_state_w[0, :, :7].clone()
                    body[:, :3] -= origin
                    links.append(body.cpu().numpy())
                    if i % 120 == 0:
                        print(f"Capture {i}/{len(planned['count'])}", flush=True)
                started = perf_counter()
                self.data_logger.flush()
                flush_seconds = perf_counter() - started
                recorded = planned | {key: np.asarray(value) for key, value in measured.items()}
                np.savez_compressed(output / "trajectory.npz", **recorded)
                np.savez_compressed(output / "links.npz", poses=links, names=self.robot.body_names)
                meta.update(classification="pending-training-validation", rendered=True,
                            capture_seconds=capture_seconds, flush_seconds=flush_seconds)
                (output / "replay.json").write_text(json.dumps(meta, indent=2))

        return Capture

    _run_simulation(adapt)


if __name__ == "__main__":
    main()
