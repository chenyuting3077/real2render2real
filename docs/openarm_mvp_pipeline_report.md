# Minimum Viable OpenArm Data Generation Pipeline

On 2026-12-09, the evaluation used left-hand candidate 18 and fixed right-hand grasp ID 5. It retained the preserved grasp transform, six-degree-of-freedom object sequence, and handoff events. The run used XY `(0.31, 0.01)` m, seed 0, and one environment. It compared three new CPU IK sequences, one new Isaac trajectory, and one archived replay. The run produced **1 diagnostic-only episode and 0 new accepted trajectories**. The 10–20-placement batch was conditional on one placement passing the required validation. This round evaluated one placement, which failed validation.

## Full Candidate 18 trajectory

Each trajectory contains 686 manipulation samples (steps 14–699 at 60 Hz). The GPU runs use the existing Isaac replay. The CPU runs solve the frozen per-step TCP targets with native JaxMP and retain the recorded finger positions. CPU data consists of solver outputs and GPU data consists of joints measured during replay, so compare values within each group. Steps, object poses, TCP targets, and closure sequences are identical across runs. The GPU runs use the same handoff JSON.

| Trajectory | Right J3 / J5 at 276→277 (rad) | Peak speed / limit | Over-speed intervals | Maximum right TCP position error | IK (s) | Validation (s) |
|---|---:|---:|---:|---:|---:|---:|
| Historical Isaac reference | −0.7691 / +0.7693 | 21.22× | 60 | 4.18 mm | No separate timing | 18.73 |
| Current Isaac run, seed clamping | −0.7393 / +0.7395 | 20.39× | 55 | 4.18 mm | No separate timing | 14.62 |
| CPU JaxMP reference | −0.7653 / +0.7655 | 21.11× | 58 | 28.07 mm | 9.96 | 18.48 |
| CPU JaxMP, seed clamping | 0 / 0 | 12.99× | 53 | 52.31 mm | 11.51 | 18.20 |
| CPU JaxMP, seed clamping + existing smoothing | 0 / 0 | 4.81× | 76 | 68.65 mm | 13.40 | 18.65 |

The solver clamps the seed before every solve, including the initial home seed. The existing JaxMP soft limits can still produce raw solutions outside joint bounds. The three CPU trajectories had 398, 319, and 340 frames, respectively, with at least one joint outside its bounds in the raw solution. Clamping affects the input to the next solve. The full CUDA replay still has a single-step change of about 42°. The corresponding CPU step had zero change alongside a right-hand grasp tracking failure. Smoothing reduced the peak speed while increasing the number of over-speed intervals and degrading tracking. The GPU startup logs reported an XLA autotuning numerical mismatch. Both GPU replays still produced identical numerical traces.

Based on speed alone, the lower bounds for uniform time scaling are 20.39 for the current Isaac run and 4.81 for the smoothed run. These bounds use finite differences along the same spatial path and event sequence. Scaling time leaves pose-dependent intersections and TCP errors in place. This round retained the original timeline and native observations.

## Validation and rejection reasons

The validator uses the URDF and the existing Coal model. It checks position against URDF bounds and uses the stricter of the URDF and configured actuator velocity limits. It reconstructs the two second-finger values missing from HDF5 using the link trace. It adds samples at 1/4, 1/2, and 3/4 of each interval, interpolating joints linearly and recomputing FK, with rigid-body interpolation for the object and TCP targets. This yields 2,741 poses. It checks the previously audited robot pairs as well as can–pad and can–ground pairs. A closed-gripper interval exempts only scheduled contact between that hand's fingers and the can. It checks both TCPs throughout against the 20 mm and 0.45 rad tolerances and the 285 mm pad height. It also compares the full event sequence against the frozen reference. The output records the first violating step, counts by category, and the pairs involved.

The Isaac run passed the native TCP gate. Full validation rejected it for the following findings.

- One joint-limit violation at step 661 and 55 over-speed intervals, the first ending at step 160.
- 76 finger–can pair hits outside grasp intervals, starting at step 169.25. The three CPU runs had 76, 76, and 86 hits, respectively.
- 1,824 can–pad penetration samples starting at step 14. All trajectories share the same object poses. For the original integer steps, Coal estimated depths of 1.23 mm at the first frame and 2.76 mm at the last, peaking at 4.27 mm at step 470. These estimates use the current can convex hull and pad box. The collision geometry and physical support height still need verification.
- The checked samples had no other self, inter-arm, arm–body, or robot–environment pair hits. The validation JSON also lists CPU tracking failures, mainly while the right gripper was closed.

On rejection, the validator writes JSON and exits with code 2. Validation covers the replay's kinematic task conditions at the sampled poses. Physical questions requiring separate verification include allowable fingertip penetration during grasps, support contact, and mechanical stability after handoff. The script drives the object from the recorded sequence and logs closure flags as commands. Verifying a stable grasp requires physical evidence. CPU outputs and all diagnostic captures are labeled `diagnostic-only`.

## Pipeline audit

| Stage | Upstream / fork implementation | Results from this run |
|---|---|---|
| Trajectory generation | The README's Data Generation section runs `scripts/run.py` and the task simulator. OpenArm uses `scripts/openarm/run_openarm_pringles.py --task bimanual-track` to load video metadata, the DiG trajectory, and the original JaxMP solver. | The full replay ran. `replay_checks_passed` indicates the native TCP gate passed. Production data requires full validation. |
| Observations | Isaac `CameraManager` and shared `BatchDataLogger`, with per-environment JPEG and HDF5 output. | This run rendered after each manipulation step, refreshed the camera buffers, and enqueued images and state on the same tick. It captured 686 head RGB images with contiguous step indices. Depth and additional cameras remain unverified. The existing CLI renders before advancing state and has a nine-step numbering offset. Verify image and state tick alignment directly before production export. |
| Joints and grippers | HDF5 `joint_angles`, `ee_poses`, and `gripper_binary_cmd`, plus a sidecar with joint names. | There are 16 joint entries (14 arm joints and one finger per side), 14 TCP entries across both arms, and two closure commands. HDF5 was checked row by row against the replay trace. |
| Actions | The upstream YuMi converter computes position deltas using the next measured row, puts the next absolute gripper positions in the last two dimensions, and fills the timestamp column with a constant. | This run reused the transition semantics and identified the two fingers by joint name. Actions are derived. Recording raw control commands requires a production schema. |
| Time and episodes | The upstream logger has environment directories and image indices. Its HDF5 lacks per-frame timestamps. The upstream `to_zarr_dataset.py` is a fixed-path HDF5-to-Zarr array conversion script. | This run assigned 60 Hz episode times using measured physics `dt` and retained the simulation step. The raw capture includes the terminal state, with 686 rows total. The export contains 685 valid adjacent transitions and matching Parquet row and MP4 frame counts for a single episode. |
| Dataset | The existing Franka and YuMi converters use task-specific camera keys, metadata, and action conventions. | The export includes readable single-episode Parquet, H.264 MP4, and a manifest. `ffprobe` confirmed 685 frames at 60 fps. Full LeRobot and OpenPI consumer compatibility remained unverified for this run. |

## Runtime and priorities

The delivered GPU capture took 32.31 s for replay and logging, including 5.33 s for per-step rendering and camera buffer readback. The final logger flush took less than 1 ms because images and HDF5 were written in the background during replay. Exporting Parquet and video and checking the video frame count took 10.12 s. CPU IK timings are wall times including JIT compilation, with all three trajectories running in parallel on the same host. Offline validation took about 15–19 s per trajectory. Manual work included choosing the existing candidate 18 fixture, configuring Isaac and Coal Python and GPU access, preparing isolated paths, and retrying after finding an issue initializing the first frame's camera extrinsics. For the delivered capture, the saved extrinsics were set before the first sample. Both captures had identical numerical traces and required no per-frame edits.

The next stage was to verify the initial can–pad support geometry and fingertip intersections before and after closure, then trace the native GPU's raw seed, clamped seed, solution, and TCP residual around step 276 to locate the branch switch near the singularity. Dataset work prioritized adding the rejection gate, same-tick capture, and time and action schema to the production episode entry point and testing at least one dataset consumer. Once those checks passed, the plan was to screen 10–20 placements with the same gate and render only accepted trajectories.

All 30 existing regression tests passed, covering handoff, video timing, logging, and worker cleanup. The forced termination test emitted a semaphore cleanup warning.

## Reproduction

Local artifacts are under `output_data/openarm_mvp_20261209/`. The delivered run is in its `camera-warmup/` subdirectory, which contains `native-validation.json`, the Isaac log, the raw capture in `diagnostic-only/18`, and the MP4, Parquet, and manifest in `diagnostic-only/export`. The parent directory retains the CPU comparisons and first capture for inspection. Run the following from the repository root. Isaac uses a visible RTX GPU and the configured local assets and models. Coal uses a separate environment.

```bash
base=visualization_output/trajectory_selection_68_verified
ref="$base/18"
run_dir="$(mktemp -d /tmp/openarm-mvp.XXXXXX)"
diag="$run_dir/diagnostic-only"
mkdir -p "$diag/18"
cp "$base/config.json" "$diag/"
cp "$ref/handoff.json" "$diag/18/"
: "${sim:?Set sim to the Isaac Python executable}"
: "${coal_env:?Set coal_env to the Coal virtual environment}"

env -u PYTHONPATH PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 \
  "$sim" scripts/openarm/grasp_evaluation_worker.py diagnostic-only "$diag" 18
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 "$sim" scripts/openarm/mvp_export_diagnostic.py \
  "$diag/18" "$diag/export"
PYTHONPATH=. PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 "$sim" scripts/openarm/mvp_ik_replay.py \
  "$ref" "$run_dir/legacy" --legacy-unbounded
PYTHONPATH=. PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 "$sim" scripts/openarm/mvp_ik_replay.py \
  "$ref" "$run_dir/bounded-seed"
PYTHONPATH=. PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 "$sim" scripts/openarm/mvp_ik_replay.py \
  "$ref" "$run_dir/smooth" --smooth
for name in historical native legacy bounded-seed smooth; do
  case "$name" in
    historical) source="$ref" ;;
    native) source="$diag/18" ;;
    *) source="$run_dir/$name" ;;
  esac
  status=0
  env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 \
    LD_LIBRARY_PATH="$coal_env/lib/python3.12/site-packages/cmeel.prefix/lib" \
    "$coal_env/bin/python" scripts/openarm/mvp_validate.py \
    "$source" "$ref" "$run_dir/$name-validation.json" || status=$?
  if [ "$status" -ne 0 ] && [ "$status" -ne 2 ]; then
    break
  fi
done
```
