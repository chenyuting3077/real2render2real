# 執行（RTX 5080 + conda）

> ⚠️ 警告：以下流程目前只確認「能跑完」，各步驟的結果正確性（切割、追蹤、grasp、`part_deltas` 區段、產生的資料內容）都還沒逐項驗證。

安裝見 [install_rtx5080_conda.md](install_rtx5080_conda.md)。每一步都佔大部分 GPU 記憶體，一次只跑一個。

```bash
conda activate r2r2r
export PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES
```

## 完整流程（cardboard_box）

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

- **`ns-viewer`：** 切出物體後存成 `state_rigid_<ts>.pt`。
- **`PYTHONNOUSERSITE=1`：** 一定要設（可用 `conda env config vars set PYTHONNOUSERSITE=1 -n r2r2r` 永久設定）。沒設的話會用到 `~/.local` 裡的舊套件（例如 cupy 14 需要 numpy 2，`import cuml` 直接失敗）。
- **`state_rigid_*.pt`：** DiG 會把 `outputs/<物體>/` 底下**所有** `state_rigid_*.pt` 都當成獨立剛體載入。同一物體在 viewer 存了兩次，tracker 就會追兩個重疊的物體，各自漂移造成重影。只留要用的那份，其他的移到子資料夾。
- **`run_tracker.py`：** 寫出 `keyframes.txt` 後就可以停掉。改了物體切割後，要先清掉輸出目錄裡的 `track_init.json`，否則會沿用舊的初始位姿。追蹤時不要開 nerfstudio viewer（7007），開著會多佔 GPU 記憶體，轉動視角也會讓渲染執行緒丟出 `IOChangeException`。
- **`dev_grasp`：** 在紙箱兩側各存一筆 grasp，第 0 筆給左手、第 1 筆給右手。
- **`run.py`：** 改用 `YumiCardboardPickupCfg` 和 `CardboardLift`；`yumi_cardboard_lift.py:133` 的 DiG 路徑和 scene cfg 的 `usd_path` 改成自己的。瀏覽器連上 `http://<host>:8080` 才會開始。
- **OpenArm 抓姿預覽：** 用 `--gripper openarm` 啟動。用 **Editing hand** 切換要調整的手，仍用原 gizmo 和 **Save Grasp**。按儲存後，該手的 **Saved LEFT/RIGHT grasp** 會選到寫入的 JSON 索引。要查看已存在的抓姿，可直接在該手的下拉選單選索引；`Off` 可關閉。畫面只顯示對側的半透明參考。左手藍色，右手橘色。
- **OpenArm 方位參考：** **Applied object yaw (deg)** 是模擬施加在罐子上的世界 Z 軸角度。對照 62° sweep 擺位時，可在介面輸入 `62`，或啟動時加 `--object-initial-yaw-deg 62`。肩部標記預設採用這次 handoff 的物體初始 XYZ `(0.31, 0.01, 0.398)` m，也可用 `--object-initial-xyz X Y Z` 指定其他擺位。這些選項只影響 viewer 的機身參考標記。
- **左手 IK 姿態對照：** 在現有 OpenArm viewer 指令加上 `--ik-reference output_data/openarm_mvp_20261209/manual-handoff/left-tcp-audit/left-ik-reference.json`。藍色是原始左手抓姿，綠色是所選影格的 IK actual TCP，兩者均在物體座標下，只供參考。用 **Left IK reference (track step)** 選擇影格，或選 `Off` 關閉。原本的 **Save Grasp** 仍只存可編輯 gizmo 的位姿。
- **完整回放的逐幀 TCP 對照：** 把 `--ik-reference` 指向回放診斷的 `left-target-actual-ghosts.json`。藍色為該步的 target TCP，綠色為同一步的 actual TCP。在 **Left IK reference (sim step)** 選擇模擬步數，兩者會更新到同一物體局部座標。
