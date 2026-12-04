OpenArm bimanual description for R2R2R.

- openarm_bimanual.urdf: copied from Stanley_ws/lerobot_openarm/model/openarm_description.urdf
  (commit 6201d1f); only change is mesh filenames -> meshes/<name>.stl.
- meshes/: STL meshes in millimetres (URDF applies scale 0.001).
- openarm_hand.urdf: gripper only (hand, two fingers, TCP 0.08 m in front of the hand), extracted
  from the right hand of openarm_bimanual.urdf; root link = openarm_hand. Used by rsrd dev_grasp.
