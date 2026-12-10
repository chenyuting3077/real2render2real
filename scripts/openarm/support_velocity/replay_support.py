"""Replay only the proposed open-jaw TCP translations with the stock grasp and solver."""

import json
from pathlib import Path
import sys
from time import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grasp_evaluation_worker as worker

from workspace import support_velocity_dir

root = support_velocity_dir()
native_run = worker._run_simulation


def main():
    candidate = "support-aware-local-repair"
    render = False
    directory = root / "no-render"
    folder = directory / "0"
    data = np.load(root.parent / "waypoint-offsets.npz")
    offsets = dict(zip(data["step"].tolist(), data["translation"], strict=True))
    support = np.load(root / "support.npz")
    lifts = dict(zip(support["count"].tolist(), support["lift_m"].tolist(), strict=True))
    geometry = json.loads((root / "support-and-grasp.json").read_text())
    folder.mkdir(parents=True, exist_ok=False)
    reference = root.parent / "no-render"
    config = json.loads((reference / "config.json").read_text())
    if geometry["right_axial_grasp_shift_mm"] != 0:
        config["saved_grasps"]["right"] = [str(root / "right-support-grasp.json"), 0]
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "handoff.json").write_bytes((reference / "0/handoff.json").read_bytes())

    def run_trial(adapt):
        if not render:
            sys.argv[sys.argv.index("--grasp-source") + 1] = "saved"
            for side, (path, index) in config["saved_grasps"].items():
                sys.argv += [f"--{side}-grasp", path, str(index)]
            sys.argv += ["--_failure-status-file", str(folder / "simulation_failed")]

        def instrument(base):
            measured = adapt(base)

            class SymmetryTrial(measured):
                def _load_grasp_data(self):
                    super()._load_grasp_data()
                    self.grasp_data[0] = [self.grasp_data[0][0]]

                def _screen_video_grasps(self):
                    from scipy.spatial.transform import Rotation
                    import torch

                    if not getattr(self, "support_lift_installed", False):
                        # Transform world +Z into the immutable initial object
                        # frame. Native object and grasp paths both use these deltas.
                        initial = self.parts_init_state["pringles"][0].cpu().numpy()
                        direction = Rotation.from_quat(initial[[4, 5, 6, 3]]).inv().apply([0., 0., 1.])
                        start = self.state_machine.config.grasp_phase_steps
                        dz = np.asarray([lifts[start+i] for i in range(len(self.part_deltas))])
                        self.part_deltas = self.part_deltas.clone()
                        self.part_deltas[:, 0, 4:] += torch.as_tensor(
                            dz[:, None] * direction * self._scale,
                            dtype=self.part_deltas.dtype, device=self.part_deltas.device,
                        )
                        self.support_lift_installed = True
                    return super()._screen_video_grasps()

                def _create_controller(self):
                    controller = super()._create_controller()
                    controller.bound_warm_start = True
                    return controller

                def _calculate_target_poses(self, count, rigid_object):
                    targets = super()._calculate_target_poses(count, rigid_object)
                    delta = offsets[count]
                    closed = (self.state_machine.l_gripper_closed, self.state_machine.r_gripper_closed)
                    if any(closed[i] and np.any(delta[i]) for i in (0, 1)):
                        raise RuntimeError("An experimental offset tried to change a fixed grasp endpoint")
                    targets[0, :, :3] += delta
                    return targets

                def _update_rendering(self, sim_start_time):
                    if render:
                        super()._update_rendering(sim_start_time)

                def _update_sim_stats(self, sim_start_time, sim_dt):
                    if render:
                        return super()._update_sim_stats(sim_start_time, sim_dt)
                    if self.init_viser:
                        self.robot.update(sim_dt)
                    self.sim_step_time_ms.value = (time() - sim_start_time) * 1e3

                def _finish_episode(self):
                    super()._finish_episode()
                    path = folder / "replay.json"
                    if path.is_file():
                        result = json.loads(path.read_text())
                        result.update(dt=self.sim.get_physics_dt(), classification="diagnostic-only",
                                      candidate=candidate, rendered=render,
                                      selected_grasps=self.selected_grasps[0])
                        path.write_text(json.dumps(result, indent=2))

            return SymmetryTrial

        return native_run(instrument)

    worker._run_simulation = run_trial
    sys.argv = [sys.argv[0], "diagnostic-only" if render else "replay", str(directory), "0"]
    worker.main()


if __name__ == "__main__":
    main()
