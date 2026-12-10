# OpenArm 最小可行資料生成流程

2026-12-09。Candidate 18 左手、固定 ID 5 右手，維持 preserved grasp transform、物體六自由度序列與 handoff 事件。定位在 XY (0.31, 0.01) m，seed 0，單環境。比較三條新的 CPU IK 序列、一條新的 Isaac 軌跡和一條封存回放，交付 **1 筆 diagnostic-only episode、0 筆合格新軌跡**。本輪只測一個物體擺位。10–20 筆擺位批次以首筆通過必要驗證為前提，這次未達前提。

## Candidate 18 完整軌跡

每條有 686 個 manipulation 樣本（step 14–699，60 Hz）。GPU 行使用現有 Isaac replay，CPU 行以原生 JaxMP 重解凍結的逐步 TCP targets 並沿用錄製手指。CPU 資料代表 solver 輸出，GPU 資料代表 replay 中量得的關節，因此兩組數值適合各自比較。各組的 step、物體 pose、TCP targets 和閉合序列逐值相同。GPU 使用相同 handoff JSON。

|路徑|右 J3／J5 在 276→277（rad）|全程峰值／限速|速度超標區間|右 TCP 最大位置誤差|IK s|驗證 s|
|---|---:|---:|---:|---:|---:|---:|
|歷史 Isaac 對照|−0.7691／+0.7693|21.22×|60|4.18 mm|未獨立量測|18.73|
|本次 Isaac，seed 裁切|−0.7393／+0.7395|20.39×|55|4.18 mm|未獨立量測|14.62|
|CPU JaxMP 原始對照|−0.7653／+0.7655|21.11×|58|28.07 mm|9.96|18.48|
|CPU JaxMP，seed 裁切|0／0|12.99×|53|52.31 mm|11.51|18.20|
|CPU JaxMP，seed 裁切 + 原始 smooth|0／0|4.81×|76|68.65 mm|13.40|18.65|

Seed 裁切套用於每次 solve 前，包括初始 home seed。原 JaxMP 的 soft limits 仍可能產生越界 raw 解。三組 CPU 路徑共分別有 398、319、340 幀的 raw 解含至少一軸越界。裁切 seed 只能處理下一次 solve 的輸入。CUDA 完整回放仍有約 42° 的單步變化，CPU 的零變化伴隨右手持握追蹤失敗。Smooth 降低峰值，但增加超速區間並使追蹤變差。GPU 啟動日誌出現 XLA autotuning 數值不符的訊息，兩次 GPU 回放的數值 trace 仍逐值相同。

若只處理速度，統一伸時係數下界分別為 20.39（本次 Isaac）與 4.81（smooth）。這是同一空間與事件序列的有限差分估算。伸時無法消除同一姿態的相交或 TCP 誤差，因此本輪保留原時間軸及原生觀測，沒有產生 retimed episode。

## 驗證與拒絕原因

驗證器以 URDF 及既有 Coal 模型為基礎。位置查 URDF bounds，速度取 URDF 和現有 actuator 限速的較嚴值，另由 link trace 重建未載入 HDF5 的兩個第二指。各段插入 1/4、1/2、3/4 樣本，線性插 joints 後重算 FK，對物體和 TCP target 做剛體插值，共 2,741 個姿態。沿用已審計的 robot pairs，另查 can–pad 和 can–ground。閉爪時只豁免該手指對罐的排程接觸。雙 TCP 全程使用 20 mm、0.45 rad 與 285 mm pad 高度檢查。另比對完整事件順序及凍結 reference。驗證輸出記錄首個超標 step、分類計數與 pair。

本次 Isaac 的原生 TCP gate 通過，完整驗證則因以下項目拒絕。

- 1 個關節限位超標樣本（step 661），55 個超速區間（首個終點 step 160）。
- 76 次非持握期間 finger–can 配對命中（從 step 169.25 起）。三組 CPU 各有 76、76、86 次。
- 1,824 個 can–pad 穿入樣本（從 step 14 起），所有路徑的物體 pose 相同。Coal 對原始整步的穿入深度估計，首幀 1.23 mm、末幀 2.76 mm，峰值 4.27 mm（step 470）。此結果針對現有罐凸包與 pad box，需核對碰撞幾何和實際支撐高度。
- 所查樣本無其他 self、inter-arm、arm-body 或 robot–environment 配對命中。CPU 追蹤失敗另見驗證 JSON，主要在右手閉合區間。

拒絕時先寫入 JSON，再以 exit code 2 結束。此驗證涵蓋 replay 的運動學任務條件。密集取樣無法保證連續時間零碰撞。待確認的實體條件包含持握指尖穿入容許量、支撐接觸以及交接後的力學穩定性。物體由程式依錄製序列寫入，閉爪旗標是命令，兩者均不能證明穩定持握。CPU 及所有 diagnostic capture 輸出均標記 diagnostic-only。

## Pipeline audit

|階段|原始／fork 路徑|本輪驗證結果|
|---|---|---|
|軌跡生成|README Data Generation 的 `scripts/run.py` → task simulator。OpenArm 由 `scripts/openarm/run_openarm_pringles.py --task bimanual-track` 載入 video metadata、DiG 軌跡和原 JaxMP|已跑完整回放。既有 `replay_checks_passed` 僅代表原生 TCP gate，正式資料需先經完整驗證|
|觀測|Isaac `CameraManager`、共用 `BatchDataLogger`，per-env JPEG 和 HDF5|本輪在 manipulation 後 render、更新 camera buffer、再同 tick enqueue。實測頭部 RGB 一路，686 張，逐步 index 無缺。未驗證 depth 或額外相機。既有 CLI 先處理 rendering 再推進狀態，另有 9-step 編號偏移，正式匯出前需直接確認其畫面與狀態同 tick|
|關節與手爪|HDF5 `joint_angles`、`ee_poses`、`gripper_binary_cmd` 及 sidecar joint names|雙臂 14 軸、每側一指共 16 維，左右 TCP 共 14 維，左右閉爪命令共 2 維。HDF5 與回放 trace 逐列核對|
|動作|原 YuMi converter 取下一筆實測位置差，末兩維寫下一筆絕對爪位置，且 timestamp 欄填常數|沿用轉移語義，依 joint names 識別兩個 finger。產出 derived action，原始控制命令仍待正式 schema 定義與記錄|
|時間與 episode|原 logger 有 env 資料夾和影像索引，HDF5 沒有逐幀 timestamp。原 `to_zarr_dataset.py` 是固定路徑的 HDF5→Zarr 陣列腳本|用實測 physics dt 指派 60 Hz episode 時間，保留 sim step。原始 capture 含最後狀態，共 686 筆。匯出 685 筆有效相鄰轉移，Parquet 與 MP4 同樣本數，單一 episode 邊界|
|Dataset|既有 Franka/YuMi converters 有任務專用的 camera keys、metadata 與 action 約定|匯出可讀的單 episode Parquet + H.264 MP4 + manifest，經 ffprobe 確認 685 幀及 60 fps。尚無完整 LeRobot／OpenPI consumer 相容驗證|

## 成本與優先順序

交付版 GPU capture 的 replay＋記錄耗時 32.31 s，其中 5.33 s 用於逐步 render 與讀回 camera buffers，末端 logger flush 小於 1 ms（影像與 HDF5 在 replay 期間背景寫入）。Parquet／影片匯出和影片幀數驗證共 10.12 s。CPU IK 是含 JIT 的 wall time，三條同機平行執行。離線驗證每條約 15–19 s。人工介入為選定既有 Candidate 18 fixture、配置 Isaac／Coal Python 與 GPU 執行權限、準備隔離路徑，以及發現首幀相機外參初始化問題後重跑一次。交付版在首個擷取點前已設定保存的外參。兩次 capture 的數值 trace 相同，沒有逐幀手動處理。

下一階段先核對 can–pad 初始支撐幾何和閉爪前後指尖相交，再追蹤 native GPU 在 276 附近的 raw seed、裁切後 seed、解及 TCP residual，確認近奇異解支切換的位置。資料面優先把 reject gate、同 tick capture、時間與動作 schema 接到正式 episode 入口，確立一個資料集 consumer 的讀取測試。這些條件通過後，再以相同 gate 預檢 10–20 個擺位並只渲染合格軌跡。

既有 30 項回歸測試全部通過，涵蓋 handoff、影片時間表、logger 與 worker 清理。測試中的強制終止案例出現 semaphore 清理警告。

## 重現

本機產物位於 `output_data/openarm_mvp_20261209/`。交付版位於其 `camera-warmup/` 子目錄，含 `native-validation.json`、Isaac log、`diagnostic-only/18` 的原始 capture，以及 `diagnostic-only/export` 的 MP4、Parquet 和 manifest。上層保留 CPU 比較及首輪 capture 供查核。以下從 repo 根目錄執行。Isaac 使用可見的 RTX GPU 與已配置的本機 asset／模型，Coal 使用獨立環境。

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
