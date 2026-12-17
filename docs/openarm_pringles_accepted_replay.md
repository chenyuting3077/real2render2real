# First Accepted Pringles Bimanual Handover Simulation Episode

Native JaxMP generated the joint trajectory for replay. Isaac captured images and both arms' states on the validated timeline. The replay retained left-hand grasp index 0 × local Rz(π), right-hand grasp index 3, initial yaw 171.18°, object XY, rotation, and handoff order. One trajectory passed validation.

## Use the accepted trajectory

On the original workstation, `output_data/accepted_pringles_handoff/` points to the accepted experiment directory. The results below are relative to that directory. `retimed/native-replay-input.npz` holds the full joint trajectory, including the independent finger joints on both sides, and the original step mapping. `retimed/trajectory.npz` holds per-frame object and TCP data and gripper events. The production episode is in `training-episode-000000/`. The data, reconstructed models, raw camera images, and videos are stored locally. Git contains the code and acceptance record.

If you have the experiment data, replay the same joint trajectory from the repository root with the existing camera and Isaac scene. Set `SIM_PYTHON` and `COAL_PYTHON` to the corresponding Python environments. The execution environment supplies the shared libraries required by Coal. On another workstation, update `support-velocity/no-render/config.json` to point to the local DiG reconstruction and left and right grasp files.

```bash
accepted="$(realpath output_data/accepted_pringles_handoff)"
export R2R2R_LOCAL_REPAIR_DIR="$(dirname "$accepted")"
scripts=scripts/openarm
capture="$accepted/recapture"

env -u PYTHONPATH PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 \
  "$SIM_PYTHON" "$scripts/support_velocity/capture_retimed.py" recapture
"$COAL_PYTHON" "$scripts/mvp_validate.py" \
  "$capture" "$accepted/retimed" "$capture/validation.json" --measured-isaac
"$SIM_PYTHON" "$scripts/mvp_export_diagnostic.py" \
  "$capture" "$accepted/reexport" --validation "$capture/validation.json"
```

The accepted `retimed/native-replay-input.npz` has SHA-256 `a9ac9d22f312fec83fabee5bf1de4f6d45549eaf316fd2b7e04fdcddfb8104ae`. See the other recomputation steps in [support_velocity](../scripts/openarm/support_velocity).

## Support geometry and right-hand grasp

The top of the table pad is at world Z = 280.000 mm. The can bottom in the collision mesh is at local Z = −115.999 mm. During the original fixed right-hand hold, the lowest point of the palm was 297.624 mm, and the lowest points of the fingers were 278.530 and 280.646 mm. The right hand's left finger had 192 collision samples over steps 207.25–255, with a maximum penetration of about 1.470 mm at step 242. The Coal contact normal was approximately world −Z, so clearance required motion along +Z. The geometric model predicted a minimum right-finger clearance of +0.762 mm after correcting support height alone. Measured replay also cleared the finger–pad collisions. The axial offset of the right grasp center therefore remained 0 mm, with the original pose and width. Geometry measurements are in `support-and-grasp.json`.

The correction estimated can-bottom height from the object pose at each frame and the collision mesh. A densely sampled contact envelope provided the Z correction and a smooth transition to airborne segments. The spatial poses of the original 205 airborne frames were preserved. The first and last corrections were +1.275 and +2.805 mm, with a peak of +4.316 mm. Both arms' grasp targets were recomputed from the corrected object poses. After retiming, the minimum densely sampled can-bottom clearance was +0.030 mm. Support and collision results are in `retimed-intervals.json`.

## Local collision avoidance, speeds, and handoff events

The run reused the existing local collision-avoidance waypoints. After support correction, the original timing still had 16 over-speed intervals. Right J4 returned toward the grasp endpoint from original step 173 to 174, with a 25.53 mm TCP displacement and a 0.151 rad J4 change in one frame, reaching 4.17 times the speed limit. Two fingers penetrated at each of original steps 175.75 and 421.75, with maximum depths of 1.558 mm and 0.374 mm, respectively.

Retiming assigned each interval the minimum required integer number of 60 Hz ticks. Both arms, the object, and the events shared one mapping. Retiming lengthened 16 intervals by 23 ticks in total, from 686 to 709 frames. The original J4 over-speed transition was spread over steps 186→191, reducing the local peak to 83.38% of that joint's limit. Close commands moved to steps 197 and 445. At command boundaries, fingers retained the previous frame's open width and moved during subsequent intervals. The scheduled grasp-contact classification was preserved, and all four penetrations before the two closures were cleared. See `retimed/retiming.json` for the timing map and `no-render/0/validation.json` for the original-timing result.

## Replay validation and production export

The validator checked 2,833 samples from Isaac's captured joint states using URDF and Coal. Joint limits, velocity limits, TCP tracking, handoff order, and collision rules for the arms, object, and table pad all passed. The peak joint speed was 96.97% of its limit. Peak left TCP errors were 2.11 mm and 0.31°, and peak right TCP errors were 2.85 mm and 0.43°. The capture is kinematic and follows the tracked object trajectory. Contact forces and handoff dynamics with a free object remain unverified. The measured replay audit is in `capture/validation.json`.

The production data contains 709 raw observations. The 708 with a subsequent action were exported as 60 Hz Parquet transitions and a matching 640×480 RGB MP4. Readback confirmed timestamps, episode boundaries, arm joint positions, gripper states, TCPs, and actions against the original records. Native replay took about 34.50 s, measured collision and kinematic validation 29.46 s, per-step camera capture 6.86 s, and export plus video checks 9.87 s. Manual work consisted of setting up the existing grasps and scene and starting GPU capture. The production manifest is `training-episode-000000/manifest.json`.

## LeRobot and the lab VR dataset

The reference is `ethanCSL/openarm_pringles_lerobot_real_v00`, as specified by the lab's Quest recording command. The local OpenArm deployment checkout was `e592c30`. It used LeRobot 0.6.2 with the dependency pinned at `3f2c29ef7e44b1ddccbcda3b6a63939e53639e9e` and dataset format v3.0. The reference data contains 50 episodes and 12,115 frames. Quest's `get_action` converts IK positions to motor angles and passes them to the recorder.

| Field | Reference dataset and deployment contract |
| --- | --- |
| `observation.state` | 16 float32 values ordered `RJ1.pos, LJ1.pos, …, RJ7.pos, LJ7.pos, RJ8.pos, LJ8.pos`. The first 14 are measured arm joint positions in radians. The last two are measured gripper motor angles in radians, using each motor's direction. |
| `action` | The same 16-dimensional ordering. The first 14 values are absolute motor position targets in radians. The last two are absolute gripper motor angle targets. |
| Grippers | The lab calibration and Quest Parquet use −1.298 rad for right open, +1.2121 rad for left open, and 0 rad for closed on both sides. Isaac's measured single-finger range of 0–0.044 m maps linearly to the state endpoints for each side. Boolean events select the action endpoints. |
| Clock | The VR dataset and training run at 30 FPS. The corresponding README `lerobot-rollout` and SmolVLA async commands use 30 Hz. The older `deploy_smolvla_async.py` defaults to 20 Hz for a different 20 FPS dataset and simulated gripper contract. |
| Cameras | `body_cam`, `wrist_cam` (left wrist), and `right_wrist_cam` (right wrist) are all 640×480 RGB. The SmolVLA recipe maps them to `camera3`, `camera2`, and `camera1`, respectively. |

Extrinsics are absent from the VR metadata. The IsaacLab body camera fit uses the base as its parent frame. The ROS optical translation in meters is `(0.05621, -0.00305, 0.83062)` and the `wxyz` quaternion is `(0.18720, -0.68244, 0.69543, -0.12490)`. The same pose is stored in R2R2R's [openarm_head_cam.h5](../data/camera_poses/openarm_head_cam.h5) and corresponds to `camera_0` in this production episode. Each nominal wrist camera pose in IsaacLab uses that side's `ee_tcp` parent, with translation `(0.05342, 0.001, 0.12199)` and `wxyz` quaternion `(0.68057, -0.19188, -0.19188, 0.68057)`. The lab's `WRIST_CALIBRATION_M2A.md` records that silhouette fitting missed its target. Both physical wrist hand-eye transforms still require validation.

### Single-episode conversion and verification

[convert_to_lerobot.py](../scripts/openarm/convert_to_lerobot.py) requires three distinct captured streams by default. This original episode has only a body view, so it uses `--single-camera-smoke`. The R2R2R directory preserves the original 60 Hz transitions and images. The 30 Hz converter takes the first observation from each two-tick interval, reconstructs absolute actions at interval endpoints, and records the action frame of each of the four gripper events. It drops an incomplete final interval and rejects episodes if 30 Hz conversion would merge or lose events. The official LeRobot API creates metadata, the language task, episode indexing, and normalization statistics. Conversion writes to a separate directory and publishes it after readback checks pass.

```bash
lab="$HOME/Stanley_ws/lerobot_openarm"
reference="$HOME/.cache/huggingface/lerobot/ethanCSL/openarm_pringles_lerobot_real_v00"
export HF_DATASETS_CACHE=/tmp/r2r2r-lerobot-datasets
"$lab/.venv/bin/python" scripts/openarm/convert_to_lerobot.py \
  output_data/accepted_pringles_handoff/training-episode-000000 \
  --output output_data/openarm_pringles_lerobot_smoke \
  --repo-id local/openarm_pringles_r2r2r_smoke --reference "$reference" \
  --calibration "$lab/calibration.json" --camera-map camera_0=body_cam --single-camera-smoke
```

The 30 Hz output passed row-by-row checks for all 354 frames and was exported to a Rerun recording with `lerobot-dataset-viz`. A separate `--fps 60` check verified all 708 frames at 60 Hz. The CPU SmolVLA smoke test loaded the local `lerobot/smolvla_base` checkpoint and ran one optimizer step with batch size 1. The loss was 1.403, and the checkpoint was saved at `output_data/openarm_pringles_smolvla_smoke/checkpoints/000001`. In the temporary base config, `input_features` was set to an empty object so the trainer could infer the 16-dimensional state and single-camera schema. `--policy.load_vlm_weights=false` used the weights already saved in the base checkpoint. Checkpoint readback verified the state, action, camera, and processor schema.

To reproduce the test, copy or link the downloaded base checkpoint into a temporary directory, set `input_features` to `{}` only in that directory's `config.json`, and point `SMOLVLA_BASE` to the directory. The Hub cache needs the tokenizer, processor, and model configuration for `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`.

```bash
"$lab/.venv/bin/lerobot-train" --policy.path="$SMOLVLA_BASE" \
  --policy.load_vlm_weights=false \
  --policy.device=cpu --policy.push_to_hub=false \
  --dataset.repo_id=local/openarm_pringles_r2r2r_smoke \
  --dataset.root=output_data/openarm_pringles_lerobot_smoke --dataset.video_backend=pyav \
  --rename_map='{"observation.images.body_cam":"observation.images.camera3"}' \
  --batch_size=1 --num_workers=0 --steps=1 --log_freq=1 --save_freq=1 \
  --output_dir=output_data/openarm_pringles_smolvla_smoke --wandb.enable=false
```

### Single-environment batch generation

[generate_pringles_batch.py](../scripts/openarm/generate_pringles_batch.py) uses `--num-envs 1`, `--max-episodes`, `--seed`, and `--augment-placement` to generate candidates. The native worker uses the existing `run_openarm_pringles.py` entry point to replay one candidate at a time with fixed grasps and JaxMP. The batch entry point limits `--augment-placement` to explicit XY and yaw sampling to keep the existing random placement search from replacing the candidate. The initial experiment used seeds 42–53, ±5 mm per XY axis, and ±3° yaw, with four candidates in each of three modes. Appearance runs retained the accepted trajectory and resampled lighting and the dome environment map. XY and yaw runs remeasured collision and support geometry for each placement, then recomputed local waypoints, replayed, and retimed the trajectory. Native replay status and full acceptance are logged separately. Each output needs a fresh measured Isaac capture and must pass dense kinematic and collision validation.

```bash
# The COAL_PYTHON environment must be able to load Coal and Pinocchio dependencies.
python scripts/openarm/generate_pringles_batch.py \
  --accepted output_data/accepted_pringles_handoff \
  --output-dir output_data/openarm_pringles_initial_randomization \
  --sim-python "$SIM_PYTHON" --coal-python "$COAL_PYTHON" \
  --num-envs 1 --seed 42 --max-episodes 12 --augment-placement
```

Each candidate's `result.json` records its seed, placement, stage timings, correction magnitudes, retiming, validation result, and failure reason. A candidate gets `training-episode-000000/manifest.json` only after it passes full measured validation and exports successfully. The LeRobot converter reads these episode directories and rechecks measured validation.

### Initial measured results

| Mode | Accepted | Median time per candidate |
| --- | ---: | ---: |
| Fixed trajectory, lighting and background | 4/4 | 68.0 s |
| Object XY, ±5 mm per axis | 4/4 | 247.8 s |
| Object yaw，±3° | 4/4 | 245.2 s |
| Overall | 12/12 | 241.5 s |

All four appearance variants matched the original episode's measured trajectory frame by frame. They covered three dome maps and their lighting and rotation settings. The first yaw candidate (seed 44) used the native spawn origin as the rotation center and shifted the measured initial XY by 0.059 mm. The next three used the first-frame can center and kept the measured XY difference within 0.0001 mm. Seed 42 first hit a compatibility issue before Isaac capture because the older acceptance report lacked a hash. It passed after the issue was fixed and the run retried. Each seed counts once in the acceptance rate.

`output_data/openarm_pringles_initial_randomization/summary-final.json` records the statistics, measured placements, frame counts, and candidate record paths. Each mode used four candidates. The next round was planned with the same placement ranges and `num_envs=1`.

See the [README end-to-end runbook](../README.md#openarm-pringles-end-to-end-runbook) for three-camera calibration, generation of 120 candidates, LeRobot conversion, training, and deployment commands.
