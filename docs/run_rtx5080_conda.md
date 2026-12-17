# Running the pipeline (RTX 5080 + conda)

> ⚠️ The workflow has been run to completion. The correctness of individual results still needs verification, including segmentation, tracking, grasps, the `part_deltas` segment, and generated data.

See the [installation guide](install_rtx5080_conda.md). Each step uses most of the GPU memory, so run one step at a time.

```bash
conda activate r2r2r
export PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES
```

## Full workflow (`cardboard_box`)

```bash
S=data/corl_data/jy_scans/cardboard_box
W=scripts/rtx5080/run_tracker_safe_globals.py

ns-train garfield --data $S --max-num-iterations 30000
python $W $CONDA_PREFIX/bin/ns-train dig --data $S --pipeline.garfield-ckpt outputs/cardboard_box/garfield/<ts>/config.yml

TORCH_COMPILE_DISABLE=1 PYTHONPATH=$HOME/viser027 \
  python $W $CONDA_PREFIX/bin/ns-viewer --load-config outputs/cardboard_box/dig/<ts>/config.yml

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python $W dependencies/rsrd/scripts/run_tracker.py --is-obj-jointed False \
  --dig-config-path outputs/cardboard_box/dig/<ts>/config.yml \
  --video-path data/corl_data/jy_demonstrations/cardboard_box_lift.MOV \
  --output-dir outputs/cardboard_box/track --save-hand

PYTHONPATH=$PWD/scripts/rtx5080/safe_globals_site PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python dependencies/SuGaR/full_train_pipeline.py -s $PWD/outputs/cardboard_box/state_rigid_<ts>

TORCH_COMPILE_DISABLE=1 python $W dependencies/rsrd/scripts/dev_grasp.py \
  --dig-config outputs/cardboard_box/dig/<ts>/config.yml

python dependencies/IsaacLab/scripts/tools/convert_mesh.py <state_dir>/<mesh>_fixed_normals_centered.obj \
  <state_dir>/usd/<mesh>_fixed_normals_centered.usd \
  --make-instanceable --collision-approximation none --mass 1.0 --headless

python scripts/run.py
```

- In `ns-viewer`, segment the object and save it as `state_rigid_<ts>.pt`.
- Set `PYTHONNOUSERSITE=1`. To persist it, run `conda env config vars set PYTHONNOUSERSITE=1 -n r2r2r`. Otherwise, older packages from `~/.local` can be loaded. For example, CuPy 14 requires NumPy 2, and `import cuml` fails with an incompatible version.
- DiG treats every `state_rigid_*.pt` file in `outputs/<object>/` as a separate rigid body. Saving the same object twice makes the tracker follow two overlapping bodies that can drift apart and produce ghosting. Keep the intended file in place and move the others into a subdirectory.
- Stop `run_tracker.py` after it writes `keyframes.txt`. If you change object segmentation, remove `track_init.json` from the output directory before tracking so it recomputes the initial pose. Close the Nerfstudio viewer (port 7007) to free GPU memory and prevent view changes from triggering `IOChangeException` in the rendering thread.
- In `dev_grasp`, save one grasp on each side of the cardboard box. Grasp 0 is for the left hand and grasp 1 is for the right hand.
- Configure `run.py` to use `YumiCardboardPickupCfg` and `CardboardLift`. Set your DiG path at `yumi_cardboard_lift.py:133` and your `usd_path` in the scene config. The run starts when a browser connects to `http://<host>:8080`.
- For the OpenArm grasp preview, launch with `--gripper openarm`. Select the hand in **Editing hand**, then use the existing gizmo and **Save Grasp**. Saving selects the written JSON index in that hand's **Saved LEFT/RIGHT grasp** menu. Select any existing index in the corresponding menu to preview it, or select `Off` to hide it. The viewer shows only the opposite hand's translucent reference. Blue denotes the left hand and orange denotes the right.
- **Applied object yaw (deg)** is the rotation Isaac applies to the can about the world Z axis. To inspect the 62° sweep placement, enter `62` in the UI or pass `--object-initial-yaw-deg 62` at launch. The shoulder markers default to the handoff's initial object XYZ of `(0.31, 0.01, 0.398)` m. Use `--object-initial-xyz X Y Z` for a different placement. These options affect only the viewer's robot body reference markers.
- To compare left-hand IK poses, append `--ik-reference output_data/openarm_mvp_20261209/manual-handoff/left-tcp-audit/left-ik-reference.json` to the OpenArm viewer command. Blue is the original left-hand grasp and green is the actual IK TCP at the selected frame. Both are displayed in object coordinates for reference. Select a frame in **Left IK reference (track step)** or select `Off` to hide it. **Save Grasp** still saves only the editable gizmo pose.
- To compare TCP poses frame by frame over a full replay, pass the diagnostic `left-target-actual-ghosts.json` to `--ik-reference`. Blue shows the target TCP and green shows the actual TCP for the same step. Select the step in **Left IK reference (sim step)** to update both poses in the same object-local frame.
