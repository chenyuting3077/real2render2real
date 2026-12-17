# Full-Trajectory Evaluation of Bimanual Grasps

## Reproduction

Run from the root of this fork with Isaac/JaxMP and Coal installed. The frozen candidate pool, baseline, and candidate 52 fixtures are in the earlier `retargeting_audit_20261203` study. `config.json` records the interpreters and asset locations. Use a new output directory each time.

~~~bash
cd /home/csl/real2render2real
conda activate r2r2r
python scripts/openarm/evaluate_bimanual_grasps.py \
  --pool visualization_output/retargeting_audit_20261203/search/input.json \
  --fixtures visualization_output/retargeting_audit_20261203 \
  --dig-config outputs/pringles/track_handover_10fps/replay_comparison/no_twist/dig/2026-10-30_181519/config.yml \
  --coal-python /home/csl/Stanley_ws/lerobot_openarm/.venv/bin/python \
  --output visualization_output/trajectory_selection_repeat
~~~

Each numbered directory contains a `handoff.json` with one left-hand entry and one right-hand entry (original ID 5), for direct use with `--task bimanual-track --grasp-source preserved --bimanual-data` in the original entry point. The in-file replay indices are `[0,0]`. The original IDs are identified by `source_candidate` in the file, the directory name, and `source_id` in the tables. Candidates 0 and 52 were each fully evaluated once, with the smoke results included in the 68 candidates.

## Experiment conditions

The experiment fixed the 93-frame, 10 fps no-twist object trajectory, initial XY `(0.31, 0.01)` m, seed 0, and one environment. Each full replay started in a fresh Isaac process. The right-hand transform and width were fixed. Source contact intervals were 57–68 for the left hand and 16–57 for the right. For every full replay, `count`, `closed`, `object`, and all right-hand TCP targets were checked for exact equality against the baseline. All runs used the same yaw correction, IK, rest pose, joint limits, and trajectory generation.

In stage one, each candidate was tested in the same initial scene as a single fixed pair using `_screen_video_grasps()`. The study recorded per-hand position and orientation residuals from the joint recheck of the selected pair. The controller was reset for each test according to native behavior. The standard entry point retains its first-feasible selection. Stage two rechecked the gate samples for the fixed pair and then recorded the measured TCPs, targets, joints, and Isaac link poses from the standard preserved replay. Trajectory metrics are blank for candidates that failed the gate.

## Metrics and coverage

- **IK success rate** is the fraction of tested hand samples in the native screening that met both the ≤ 0.02 m position and ≤ 0.45 rad rotation thresholds. Each hand contributes seven samples for 14 total. `gate_error` is the worst normalized error and `gate_failures` lists the failing hands, conditions, and sample counts. `full_tcp_pass_rate` measures the fraction of steps where both hands meet those thresholds over the full trajectory. Per-hand holding rates and the standard `replay_pass` are also reported. The original solver exposes no independent Boolean convergence flag.
- **TCP and grasp pose errors** use Euclidean distance and the shortest relative quaternion rotation angle. For full replays, the report lists the overall maximum and mean across both sides, per-side maxima, and contact-period values in millimeters and degrees. `gate_samples.csv` retains the original meters and radians. Grasp deviation uses object-relative centers and the shortest SO(3) angle, keeping the gripper's 180° symmetry poses distinct.
- **Joint step changes** are absolute differences between adjacent recorded steps, with no smoothing or division by elapsed time. `joint_steps.csv` includes the maximum angular change in degrees for each of the 14 revolute joints and the maximum displacement in millimeters for the two recorded first fingers. The overall angular peak uses revolute joints only.
- **Collisions** use the archived pair rules, URDF collision meshes, can convex hull, pad box, ground half-space, and Coal checks. Each step checks 291 pairs (90 nonadjacent on the same arm, 121 inter-arm, 20 torso–arm, 16 can–non-finger, 4 finger–can, 20 arm–pad, and 20 arm–ground). The primary metric counts the union of hit steps after excluding finger–can pairs. `steps` counts unique time steps per category and `pair_hits` counts hits for each pair. Categories can overlap. Each replayed candidate directory includes the per-step, per-pair results.
- **Finger contact** uses each hand's `closed` flag to distinguish holding and nonholding. For each case, the study records total steps, steps with either finger intersecting, steps with both fingers intersecting, and finger pair hits. These geometric counts neither establish grasp success nor classify prohibited collisions. The study did not measure contact depth, grip force, or load-bearing capacity.
- **Phases** follow the recorded `closed` timeline and include approach, right-hand-only hold, dual hold, left-hand hold with right-hand retreat, and final retreat and idle. `phases.csv` gives the denominator, collision step count, and collision rate for each phase. Coverage is limited to 686 discrete samples at 60 Hz (steps 14–699). It excludes swept collisions, setup steps 0–13, direct parent–child pairs, frames without meshes, link0–environment pairs, can–pad and can–ground pairs, and unmodeled scene geometry. A zero on the primary metric applies only to this coverage.
- **Timing** uses `gate_evaluation_s` for candidate screening. `replay_worker_s` includes Isaac startup, loading, JIT compilation, single-pair rechecking, replay, saving, and shutdown. Within that interval, `replay_and_record_s` measures replay through saving the numerical trajectory. `audit_worker_s` is elapsed time in the offline audit subprocess. For regular candidates, `attributed_seconds` adds the gate cost to any replay and audit costs incurred. The smoke test gate is included in `replay_worker_s` and counted once. In `summary.json`, `wall_seconds` runs from configuration of the study through the last audit, including shared gate worker startup and shutdown and verification. It excludes reporting, development, and the initial smoke attempt with the wrong path. The difference from the sum of per-candidate costs is shared overhead.
- **Pareto sets** minimize each stated group of objectives over completed replays that passed the standard replay gate. Dominance means no objective is worse and at least one is strictly better, using stored floating-point values. Nonholding fingertip intersection counts are an objective only where explicitly listed. The study applies no weighting or automatic selection of a default candidate.
