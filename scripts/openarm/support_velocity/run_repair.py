"""Replay only the proposed open-jaw TCP translations with the stock grasp and solver."""

import json
from pathlib import Path
import sys
from time import time

import numpy as np

from workspace import local_repair_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grasp_evaluation_worker as worker

root = local_repair_dir()
native_run = worker._run_simulation


def main():
    candidate = "index0-rz180-local-repair"
    render = False
    directory = root / "no-render"
    folder = directory / "0"
    data = np.load(root / "waypoint-offsets.npz")
    offsets = dict(zip(data["step"].tolist(), data["translation"], strict=True))
    folder.mkdir(parents=True, exist_ok=False)
    reference = root.parent / "index0-rz180/no-render"
    config = json.loads((reference / "config.json").read_text())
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
