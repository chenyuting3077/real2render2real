# OpenArm Bimanual Handover Experiments

All studies use the fixed right-hand grasp, object trajectory, and handover timing from the preserved replay. Read them in experiment order.

1. [Full-trajectory evaluation of 68 left-hand grasps](../visualization_output/trajectory_selection_68_verified/REPORT.md). Of those, 22 passed the TCP gate and 9 had zero collisions on the primary integer-step metric. Each ID directory contains a replayable `handoff.json`.
2. [Diagnostics for the baseline and candidates 16, 18, and 52](../visualization_output/grasp_diagnostics_20261204/REPORT.md). The study compares measured collision events, between-frame distances, finger intersections, and right J5 jumps.
3. [Collision-aware IK model audit and ablation](../visualization_output/coupled_ik_study/REPORT.md). The coupled 14-joint solve eliminated the over-speed jumps seen in the original replay. All 11 tested trajectories failed at least one kinematic or collision condition. The trajectories and failure reasons are available for diagnosis.

[Full comparison table](../visualization_output/coupled_ik_study/comparison.csv) · [J3/J5 time-series plot](../visualization_output/coupled_ik_study/joints.png) · [Coverage of 291 collision geometry pairs](../visualization_output/retargeting_audit_20261203/pair_coverage.csv)

Run the offline A–E experiments again from the repository root.

~~~bash
visualization_output/coupled_ik_study/reproduce.sh visualization_output/coupled_ik_repeat
~~~

The Python and cmeel paths in the script refer to the original workstation. On other hosts, supply a local environment with Pinocchio, Coal, and SciPy, as well as a Python interpreter for plotting. Offline IK uses the joint model, collision meshes, can mesh, and replay traces saved on this branch. Reproducing the Isaac video workflow from scratch also requires the original dataset, visual assets, and Isaac environment. See the [screening methods](../visualization_output/trajectory_selection_68_verified/METHODS.md).
