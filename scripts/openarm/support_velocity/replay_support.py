"""Replay only the proposed open-jaw TCP translations with the stock grasp and solver."""

import argparse
import json
from math import cos, sin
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Record the placement before corrections")
    args = parser.parse_args()
    reference = root.parent / "no-render"
    directory = reference if args.baseline else root / "no-render"
    folder = directory / "0"
    config = json.loads((reference / "config.json").read_text())
    yaw_offset = config.get("yaw_offset_rad", 0.0)
    offsets, lifts = {}, {}
    if not args.baseline:
        with np.load(root.parent / "waypoint-offsets.npz") as data:
            offsets = dict(zip(data["step"].tolist(), data["translation"], strict=True))
        with np.load(root / "support.npz") as support:
            lifts = dict(zip(support["count"].tolist(), support["lift_m"].tolist(), strict=True))
        geometry = json.loads((root / "support-and-grasp.json").read_text())
        if geometry["right_axial_grasp_shift_mm"] != 0:
            config["saved_grasps"]["right"] = [str(root / "right-support-grasp.json"), 0]
        folder.mkdir(parents=True, exist_ok=False)
        (directory / "config.json").write_text(json.dumps(config, indent=2))
        (folder / "handoff.json").write_bytes((reference / "0/handoff.json").read_bytes())

    def run_trial(adapt):
        sys.argv[sys.argv.index("--grasp-source") + 1] = "saved"
        for side, (path, index) in config["saved_grasps"].items():
            sys.argv += [f"--{side}-grasp", path, str(index)]
        sys.argv += ["--_failure-status-file", str(folder / "simulation_failed")]

        def instrument(base):
            measured = adapt(base)

            class SymmetryTrial(measured):
                def _load_grasp_data(self):
                    super()._load_grasp_data()
                    self.grasp_data[0] = [self.grasp_data[0][config.get("yaw_reference_index", 0)]]

                def _approach_yaw(self, part_rot_wxyz):
                    return super()._approach_yaw(part_rot_wxyz) + yaw_offset

                def _reset_object_state(self):
                    super()._reset_object_state()
                    if yaw_offset:
                        # The native placement rotates the registration about the spawn.
                        # Shift it back so the recorded first pose is the yaw pivot.
                        self._update_object_states(0)
                        can = self.scene.rigid_objects["pringles"]
                        initial = self.parts_init_state["pringles"]
                        spawn_xy = can.data.default_root_state[:, :2] + self.scene.env_origins[:, :2]
                        displacement = can.data.root_state_w[:, :2] - spawn_xy
                        c, s = cos(yaw_offset) - 1, sin(yaw_offset)
                        correction = displacement.new_tensor([[c, -s], [s, c]])
                        initial[:, :2] += displacement @ correction

                def _screen_video_grasps(self):
                    from scipy.spatial.transform import Rotation
                    import torch

                    if lifts and not getattr(self, "support_lift_installed", False):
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
                    if not offsets:
                        return targets
                    delta = offsets[count]
                    closed = (self.state_machine.l_gripper_closed, self.state_machine.r_gripper_closed)
                    if any(closed[i] and np.any(delta[i]) for i in (0, 1)):
                        raise RuntimeError("An experimental offset tried to change a fixed grasp endpoint")
                    targets[0, :, :3] += delta
                    return targets

                def _update_rendering(self, sim_start_time):
                    pass

                def _update_sim_stats(self, sim_start_time, sim_dt):
                    if self.init_viser:
                        self.robot.update(sim_dt)
                    self.sim_step_time_ms.value = (time() - sim_start_time) * 1e3

                def _finish_episode(self):
                    super()._finish_episode()
                    path = folder / "replay.json"
                    if path.is_file():
                        result = json.loads(path.read_text())
                        result.update(dt=self.sim.get_physics_dt(), classification="diagnostic-only",
                                      candidate="baseline" if args.baseline else "support-aware-local-repair",
                                      rendered=False, initial_object_xyz_wxyz=self.audit["objects"][0][0].tolist(),
                                      selected_grasps=self.selected_grasps[0])
                        path.write_text(json.dumps(result, indent=2))

            return SymmetryTrial

        return native_run(instrument)

    worker._run_simulation = run_trial
    sys.argv = [sys.argv[0], "replay", str(directory), "0"]
    worker.main()


if __name__ == "__main__":
    main()
