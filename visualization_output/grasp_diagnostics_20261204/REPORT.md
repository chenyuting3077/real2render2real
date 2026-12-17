# Geometry and Motion Diagnostics for Four Preserved Replays

## Collision events

The analysis uses recorded steps 14–699 and divides them into mutually exclusive phases. Approach precedes the first closure. Grasp includes single-hand holding and transport. Handoff is the dual hold at steps 422–427. Release marks the first step each hand changes from closed to open (428 and 494). Retreat includes steps still executing the withdrawal after the final opening. Idle begins once the left hand completes its retreat. During a single-hand hold, the other hand may still approach or retreat. Release marks a command event. It gives no measurement of physical opening duration.

| Global phase | Steps checked | Baseline collision steps | Contiguous events within the phase | Unique pairs |
|---|---:|---:|---:|---:|
|approach|162|0|0|0|
|grasp|311|25|2|2|
|handoff|6|0|0|0|
|release|2|0|0|0|
|retreat|66|36|1|3|
|idle|139|139|1|3|

Candidates 16, 18, and 52 had zero primary collision steps in every phase. The baseline had three contiguous primary collision events, 200 collision steps, and five distinct pairs. The first event was left palm–can contact at steps 395–398. The right hand was holding and the left was still approaching. The palm-to-can origin distance dropped from 73.08 mm at step 394 to 71.86 mm at step 395, when the palm mesh entered the can hull. Counting unexpected finger contact, the first hit was the right hand's right finger against the can at step 170. At steps 443–463, the right fingers of both hands intersected after the right hand released. Left link5 hit the body at steps 525–699, with link6 joining from step 528 and link7 from step 537. Of these, 36 steps were still in retreat and 139 (79.4%) repeatedly hit at the fixed target. The largest peak-to-peak change across left-arm joints during idle was just 1.67e−6 rad. A contiguous event spanning phases is counted once in each applicable row. See `events.csv`, `phases.csv`, and `collision_timeline.png`.

## Left grasp orientation

`axes.csv` lists all unit axes for both hands in all four runs in object-local coordinates and in world coordinates at step 422. The axes are columns of the quaternion rotation matrix. World axes are obtained by left-multiplying by the object rotation at that step. For both arms, the fixed `hand_tcp` joint has zero additional rotation and an 80 mm offset along palm +Z. The two fingers translate along opposite Y directions. Z is the approach axis, Y is the signed closing axis, and X = Y × Z. The approach axis specifies palm orientation. An observed approach path can also move in other directions.

| Left grasp | Vertical component of world-frame grasp X | World-frame approach direction Z (x, y, z) | Relative to baseline |
|---|---:|---|---|
| 0 | −0.998 | (0.999,−0.008,0.047) | Side grasp along the front–back direction |
| 16 | −0.047 | (0.047,−0.041,−0.998) | Fixed center, 90° about local Y, downward approach |
| 18 | +0.458 | (−0.459,−0.032,−0.888) | Fixed center, 120° about local Y, diagonally downward approach |
| 52 | +0.999 | (0.062,−0.998,0.000) | Resampled contacts, approach from the left, palm X pointing up |

World-frame grasp Y is about `(0.010, 0.999, −0.041)` for the first three candidates and `(−0.997, −0.061, −0.053)` for 52. For an ideal parallel gripper, local Rz(180°) swaps the fingers and preserves the approach direction. Z differs among the four grasps, so 52's nearly 180° orientation difference includes a change in approach direction. Ideal contact symmetry leaves wrist reachability and arm collisions dependent on pose. Candidate 52's palm orientation was already present in the input transform. The maximum adjacent-step change over all left-arm joints was 5.68°, 7.50°, 7.03°, and 3.05° across the four runs. None showed a jump like right J5. A single trajectory cannot establish all IK branches.

## Right J5

In all four runs, right J5 moved from −49.97789° to −5.90196° at steps 276→277 during right-hand-only transport. The measured adjacent-step change was +44.07592° in both raw and unwrapped positions. Right J3 simultaneously moved from −43.79° to −87.85°. The TCP target moved by 2.025 mm and rotated by 0.00988°. Measured TCP XYZ went from `(0.300224, 0.004981, 0.370671)` to `(0.299833, 0.004926, 0.372524)` m. The archived baseline solver probe shows that the solver seeded with the previous raw solution and wrote the raw J5 result. At step 276 the smallest geometric Jacobian singular value was about 0.000229. Clamping the seed's small J7 limit violation and solving again reduced the J5 step change to 0.096°. This points to seed sensitivity near a singularity. The other three runs provide measured joint positions for direct comparison. The solver's internal buffers were probed only for the baseline.

At 60 Hz, the position sequence demands an average 46.16 rad/s, 2.20 times the URDF limit of 20.943946 rad/s and 17.7 times the simulated J5 actuator limit of 2.61 rad/s in `openarm_cfg.py:57`. This segment directly writes joint states, so the figure describes the speed required between adjacent commanded positions. See `joints.csv` and `joint_timeseries.png` for raw and unwrapped series and `retargeting_audit_20261203/j5_event.json` and `baseline/solver_probe.json` for full-precision TCP quaternions and raw and seed values.

## Between-frame clearance and finger intersections

For each replay, the study adds samples at 1/4, 1/2, and 3/4 of each of 685 intervals. The 2,055 interior samples and original endpoints give 2,741 poses. Relative transforms are recovered from recorded poses along the URDF parent–child chain. Linear translation and shortest-arc rotation interpolation reconstruct the chain, and object poses are interpolated as rigid transforms. This calculation interpolates recorded link transforms without solving IK again. Coal computes geometric clearance, with ground distance taken from the lowest point of the mesh. A conservative bounding-box lower bound prunes pairs that cannot produce the minimum. Original integer-step finger–can hits exactly matched the archived CSV. Coverage is limited to discrete samples of the existing 291 pairs. The true continuous-time minimum may be lower, since the study did not use continuous collision detection.

| ID | Interior samples with primary collisions | Minimum primary clearance (mm) | Step | Left nonholding / holding interior intersections | Right nonholding / holding interior intersections |
|---|---:|---:|---:|---|---|
|16|0|3.0382|435.50|55／215|18／755|
|18|0|3.0396|402.75|38／214|18／755|
|52|0|3.0382|541.75|61／214|18／755|

The closest pair in every run was left link5–link7. Each interval uses its starting closed state, including at boundaries. During a hold, only that hand's finger–can pairs are treated as permitted contacts, and geometric overlap is still measured. Intersections outside a hold are unexpected and can include approach and opening transitions. At each original integer step, each finger records the largest absolute depth among up to 128 Coal triangle contacts. Candidates 0, 16, 18, and 52 had nonholding peaks of 37.31, 15.14, 7.69, and 22.37 mm and holding peaks of 10.85, 10.54, 10.54, and 10.54 mm, respectively. These values are local contact estimates for the selected meshes and hulls. Physical deformation and global minimum separation would require separate measurements. Without contact force and compression limits, physical acceptability of penetration during a hold remains unknown. The `dense_*.csv` files list the closest pair, per-finger clearance, and hit names for each sample. `finger_penetration.csv` contains integer-step contact depths.

## TCP gate for candidate 44

`_screen_video_grasps` takes seven equally spaced source frames including both endpoints of each hand's closure interval (57–68 for the left and 16–57 for the right). The sample shared by both holding hands uses the same instant. Replay step equals `track_step + 80`. The right samples are 176, 218, 260, 296, 338, 380, and 422. The left samples are 422, 434, 446, 452, 464, 476, and 488. The gate uses FK TCP Euclidean position error and shortest-arc rotation error `2 acos(|q·q_target|)` for the holding hand. The maximum `max(ep/0.02, er/0.45)` across samples must be ≤ 1. Candidate 44 scored 0.96758. In the standard replay, `_target_state_error` checks holding-hand TCP error at every step and requires both TCP heights to reach `PAD_HEIGHT+0.005`. Candidate 44 passed. The post-replay metric `full_tcp_pass_rate` requires both hands to meet position and rotation thresholds at every counted step. After release, the left hand exceeded the orientation threshold for 194 consecutive steps (506–699), peaking at 39.96°. The right hand met the thresholds throughout. The resulting full TCP pass rate was 492/686 = 71.72%. The three metrics cover different time samples and hands.
