"""Capture an independently validated joint trajectory in the native Isaac scene."""

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from workspace import support_velocity_dir

root = support_velocity_dir()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_calibration import CAMERA_ROLES, IMAGE_SIZE, load_camera_calibration
from run_openarm_pringles import _run_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--appearance-seed", type=int)
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--wrist-calibration", type=Path)
    cameras.add_argument("--image-validated-wrist-calibration", type=Path)
    cameras.add_argument("--nominal-wrist-cameras", action="store_true")
    args = parser.parse_args()
    rig = (load_camera_calibration(args.wrist_calibration)
           if args.wrist_calibration or args.nominal_wrist_cameras else None)
    if args.image_validated_wrist_calibration:
        rig = load_camera_calibration(args.image_validated_wrist_calibration, image_validated=True)
    source = root / "retimed"
    validation = json.loads((source / "validation.json").read_text())
    if validation["status"] != "kinematic_checks_passed" or validation["failures"]:
        raise ValueError("The input trajectory did not pass full validation")
    for filename, key in (("trajectory.npz", "trajectory_sha256"), ("links.npz", "links_sha256")):
        if key in validation and sha256((source / filename).read_bytes()).hexdigest() != validation[key]:
            raise ValueError(f"{filename} does not match the planned validation")
    config = json.loads((root / "no-render/config.json").read_text())
    output = root / args.output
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
        "--can-xy", *map(str, config["can_xy"]), "--auto-start", "--headless", "--max-episodes", "1",
        "--_failure-status-file", str(output / "simulation_failed"),
    ]
    for side, (path, index) in config["saved_grasps"].items():
        sys.argv += [f"--{side}-grasp", path, str(index)]

    def adapt(base):
        class Capture(base):
            def __init__(self, simulation_app, scene_config, **kwargs):
                if rig:
                    from isaaclab.sim import PinholeCameraCfg
                    from isaaclab.sensors import TiledCameraCfg

                    width, height = IMAGE_SIZE
                    for role, wrist in rig["wrists"].items():
                        fx, fy, cx, cy = wrist["intrinsics"]
                        spawn = PinholeCameraCfg.from_intrinsic_matrix(
                            [fx, 0, cx, 0, fy, cy, 0, 0, 1], width, height,
                            clipping_range=(0.01, 20.0),
                        )
                        setattr(scene_config, role, TiledCameraCfg(
                            prim_path=f"{{ENV_REGEX_NS}}/{role}", width=width, height=height,
                            update_period=0.0, data_types=["rgb"], spawn=spawn,
                        ))
                super().__init__(simulation_app, scene_config, **kwargs)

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
                if args.appearance_seed is not None:
                    np.random.seed(args.appearance_seed)
                    self.randomize_lighting()
                    self.randomize_skybox()
                    self.randomize_skybox_rotation()
                    dome = self.scene._extras["dome_light"]._prims[0]
                    rotation = dome.GetAttribute("xformOp:orient").Get()
                    meta["appearance"] = dict(
                        seed=args.appearance_seed,
                        skybox=dome.GetAttribute("inputs:texture:file").Get().path,
                        skybox_wxyz=[rotation.GetReal(), *rotation.GetImaginary()],
                        lights=[{
                            "position": list(light.GetAttribute("xformOp:translate").Get()),
                            "scale": list(light.GetAttribute("xformOp:scale").Get()),
                            "intensity": light.GetAttribute("inputs:intensity").Get(),
                            "temperature_k": light.GetAttribute("inputs:colorTemperature").Get(),
                            "color": list(light.GetAttribute("inputs:color").Get()),
                        } for light in self.lights],
                    )
                self.render_wrapped_impl()  # Initialize the legacy body pose from the saved frustum.
                self.sim.render()
                if rig:
                    from isaaclab.utils.math import combine_frame_transforms

                    sensors = {"body_cam": self.isaac_viewport_camera}
                    mounts = {}
                    for role, wrist in rig["wrists"].items():
                        sensors[role] = self.scene.sensors[role]
                        mounts[role] = (
                            self.robot.body_names.index(wrist["parent"]),
                            q.new_tensor([wrist["position_m"]]),
                            q.new_tensor([wrist["orientation_wxyz"]]),
                        )
                    self.camera_manager.buffers.clear()
                    self.camera_manager.buffers.update({role: deque(maxlen=1) for role in CAMERA_ROLES})
                    camera_frames = []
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
                    if rig:
                        body_poses = self.robot.data.body_state_w
                        for role, (index, position, quaternion) in mounts.items():
                            parent = body_poses[:, index]
                            xyz, wxyz = combine_frame_transforms(
                                parent[:, :3], parent[:, 3:7], position, quaternion,
                            )
                            sensors[role].set_world_poses(xyz, wxyz, convention="ros")
                        self.sim.render()
                        frames = []
                        for role in CAMERA_ROLES:
                            sensor = sensors[role]
                            sensor.update(dt, force_recompute=True)
                            rgb = sensor.data.output["rgb"]
                            if tuple(rgb.shape) != (1, IMAGE_SIZE[1], IMAGE_SIZE[0], 3):
                                raise RuntimeError(f"Unexpected RGB shape at step {count} for {role}: {rgb.shape}")
                            self.camera_manager.buffers[role].append({"rgb": rgb})
                            frames.append(int(sensor.frame[0]))
                        if camera_frames and any(
                            new != old + 1 for new, old in zip(frames, camera_frames[-1], strict=True)
                        ):
                            raise RuntimeError(f"Camera frame counters lost alignment at step {count}")
                        camera_frames.append(frames)
                    else:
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
                if rig:
                    np.savez_compressed(output / "camera_ticks.npz", sim_step=recorded["count"],
                                        roles=CAMERA_ROLES, sensor_frame=camera_frames)
                    meta["camera_rig"] = rig
                meta.update(classification="pending-training-validation", rendered=True,
                            capture_seconds=capture_seconds, flush_seconds=flush_seconds)
                (output / "replay.json").write_text(json.dumps(meta, indent=2))

        return Capture

    _run_simulation(adapt)


if __name__ == "__main__":
    main()
