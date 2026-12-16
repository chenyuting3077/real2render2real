# Pringles 雙臂交接第一筆正式模擬資料

原生 JaxMP 產生回放關節軌跡，Isaac 依驗證後的時間表擷取影像與雙臂狀態。固定左手 index 0 × local Rz(π)、右手 index 3、初始 yaw 171.18°、物體 XY、旋轉及交接順序。共驗收一條軌跡。

## 使用已驗收的軌跡

本機以 `output_data/accepted_pringles_handoff/` 指向這次驗收的實驗目錄。下文的結果路徑均相對於此目錄。`retimed/native-replay-input.npz` 保存包含雙側獨立手指的完整關節軌跡和原始步數映射，`retimed/trajectory.npz` 保存逐幀物體、TCP 與開閉爪事件。正式 episode 位於 `training-episode-000000/`。資料、重建模型、相機原始影像及影片由本機保管，Git 提供程式和驗收紀錄。

若已有上述實驗資料，可從 repo 根目錄以現有相機和 Isaac 場景重播同一組關節軌跡。以下的 `SIM_PYTHON` 與 `COAL_PYTHON` 指向各自的 Python 環境。Coal 所需動態函式庫由執行環境提供。若將資料移到其他工作站，先在 `support-velocity/no-render/config.json` 指定該機器上現有的 DiG 重建和左右抓姿檔。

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

已驗收的 `retimed/native-replay-input.npz` SHA-256 為 `a9ac9d22f312fec83fabee5bf1de4f6d45549eaf316fd2b7e04fdcddfb8104ae`。其他重算步驟位於 [support_velocity](../scripts/openarm/support_velocity)。

## 支撐與右手

桌墊頂面世界 Z 為 280.000 mm。碰撞網格的罐底局部 Z 為 −115.999 mm。原右手固定持握期間，手掌最低為 297.624 mm，兩指最低分別為 278.530 與 280.646 mm。Step 207.25–255 有 192 個右手左指的碰撞樣本，step 242 最深約 1.470 mm。Coal 接觸法向近似世界 −Z，退出桌墊需沿 +Z。幾何模型預測，只修支撐即可使固定右指最小間隙變為 +0.762 mm，實測回放也清除指墊碰撞，因此右手 grasp center 的軸向位移為 0 mm，抓姿與寬度沿用原值。幾何量測 `support-and-grasp.json`

依逐幀物體姿態與碰撞網格估計罐底高度。以密集取樣的接觸包絡推導 Z 修正並平滑接上空中段，原有 205 個空中影格的空間姿態維持原值。首末修正分別為 +1.275 mm、+2.805 mm，峰值 +4.316 mm。兩臂持握目標隨修正後的物體姿態重算。retiming 後密集樣本的罐底最小間隙為 +0.030 mm。修正後支撐與碰撞結果 `retimed-intervals.json`

## 局部避障、速度及交接事件

沿用既有的局部避障 waypoint。支撐修正後，固定時序仍有 16 個超速區間。右 J4 在原 step 173→174 轉回抓取終點，單幀 TCP 位移 25.53 mm、J4 變化 0.151 rad，速度為上限的 4.17 倍。原 175.75 和 421.75 各有兩指穿入，分別最深 1.558 mm 和 0.374 mm。

同步重排時鐘以涵蓋每段所需的最少整數 60 Hz tick，雙臂、物體與事件使用同一映射。686 幀增為 709 幀，16 個區間延長 23 ticks。原 J4 超速邊分到 186→191，峰值降到該關節上限的 83.38%。關爪命令映射至 step 197 和 445，手指於命令邊界保有上一幀的開爪寬度，在後續區間移動。原本對排定持握接觸的分類沿用，兩處閉爪前的 4 次穿入均清除。時間映射 `retimed/retiming.json` · 固定時序結果 `no-render/0/validation.json`

## 回放驗證與正式匯出

對 Isaac 擷取的關節狀態使用 URDF 和 Coal 重新檢驗 2,833 個樣本。關節限位、速度、TCP、交接順序及手臂、物體、桌墊碰撞規則皆通過。全程關節速度峰值為限值的 96.97%。左手 TCP 峰值誤差為 2.11 mm、0.31°，右手為 2.85 mm、0.43°。這是依物體追蹤軌跡擷取的運動學資料，接觸受力及自由物體動力學交接尚未驗證。實測回放稽核 `capture/validation.json`

正式資料包含 709 筆原始觀測，其中 708 筆有下一步動作，匯出為同長的 60 Hz Parquet 轉移與 640×480 RGB MP4。讀回確認時間戳、episode 邊界、雙臂 joint position、gripper states、TCP 及 action 與原始記錄一致。原始 native replay 約 34.50 s，實測碰撞與運動學驗證 29.46 s，逐步相機擷取 6.86 s，匯出及影片核對 9.87 s。人工介入為部署既有抓姿與場景、啟動 GPU 擷取，無逐幀標註。正式資料 manifest `training-episode-000000/manifest.json`

## LeRobot 與實驗室 VR 資料

以實驗室 Quest 錄製指令指定的 `ethanCSL/openarm_pringles_lerobot_real_v00` 為基準。本機 OpenArm deployment checkout 為 `e592c30`，LeRobot 套件為 0.6.2，依賴鎖定在 `3f2c29ef7e44b1ddccbcda3b6a63939e53639e9e`，資料格式為 v3.0。參考資料有 50 條、12,115 幀。Quest 的 `get_action` 將 IK 位置轉成馬達角後交給 recorder。

| 欄位 | 參考資料與部署契約 |
| --- | --- |
| `observation.state` | 16 維 float32。依序為 `RJ1.pos, LJ1.pos, …, RJ7.pos, LJ7.pos, RJ8.pos, LJ8.pos`。前 14 維是雙臂量測關節位置（rad），最後兩維是沿各側馬達方向量測的夾爪馬達角（rad）。 |
| `action` | 同樣的 16 維順序。前 14 維是絕對馬達位置目標（rad），最後兩維是絕對夾爪馬達角目標。 |
| 夾爪 | 實驗室 calibration 與 Quest Parquet 的開爪目標為右 −1.298 rad、左 +1.2121 rad，關爪皆為 0 rad。Isaac 量測的單指 0–0.044 m 依各側端點線性映射為 state，事件布林值映射到 action 端點。 |
| 時鐘 | VR 資料與訓練為 30 FPS，對應 README 的 `lerobot-rollout` 和 SmolVLA async 命令為 30 Hz。舊 `deploy_smolvla_async.py` 的 20 Hz 預設搭配另一組 20 FPS 資料和 sim-gripper 契約。 |
| 相機 | `body_cam`、`wrist_cam`（左腕）、`right_wrist_cam`（右腕），皆為 RGB 640×480。SmolVLA recipe 依序映射到 `camera3`、`camera2`、`camera1`。 |

VR metadata 未收錄外參。IsaacLab 的 body camera fit 以底座為父框架，ROS optical xyz (m) 為 `(0.05621, -0.00305, 0.83062)`、wxyz 為 `(0.18720, -0.68244, 0.69543, -0.12490)`。同一 pose 保存在 R2R2R 的 [openarm_head_cam.h5](../data/camera_poses/openarm_head_cam.h5)，對應正式 episode 的 `camera_0`。IsaacLab 目前的兩個 wrist camera nominal pose 皆以各側 `ee_tcp` 為父框架，xyz 為 `(0.05342, 0.001, 0.12199)`、wxyz 為 `(0.68057, -0.19188, -0.19188, 0.68057)`。實驗室的 `WRIST_CALIBRATION_M2A.md` 記錄了 silhouette fitting 未達標，兩個實機 wrist hand-eye 外參仍缺驗證。

### 單條轉換與驗證

[convert_to_lerobot.py](../scripts/openarm/convert_to_lerobot.py) 預設要求三個不同的已擷取 camera streams。本次原始 episode 只有 body view，使用 `--single-camera-smoke`。原始 60 Hz 轉移及影像由 R2R2R 資料夾保存。30 Hz 選每組兩個 ticks 的首幀觀測，以區間終點重建絕對 action，並記錄四個夾爪事件對應到的 action frame。尾端不足一個 30 Hz 區間時省去該筆轉移。若 30 Hz 會合併或遺漏事件，轉換會拒絕該條資料。LeRobot 的 metadata、language task、episode indexing 及 normalization statistics 由官方 API 建立。轉換過程在獨立輸出目錄執行，讀回檢查通過後才發布該目錄。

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

30 Hz 輸出通過 354 幀逐列比對並用 `lerobot-dataset-viz` 匯出 Rerun 記錄。另以 `--fps 60` 驗證 708 幀輸出。CPU SmolVLA smoke test 從本機 `lerobot/smolvla_base` checkpoint 載入，以 batch size 1 完成一個 optimizer step，loss 為 1.403，checkpoint 保存於 `output_data/openarm_pringles_smolvla_smoke/checkpoints/000001`。測試在暫存的 base config 將 `input_features` 設為空物件，讓 trainer 從 dataset 建立 16 維 state 與單相機 schema，並用 `--policy.load_vlm_weights=false` 直接使用 base checkpoint 內的已保存權重。已讀回 checkpoint 確認 state、action、camera 與 processor schema。

若要重現測試，將已下載的 base checkpoint 複製或連結到暫存目錄，只在該目錄的 `config.json` 將 `input_features` 改為 `{}`，再令 `SMOLVLA_BASE` 指向此目錄。Hub cache 需包含 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 的 tokenizer、processor 和模型設定。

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

### 單環境批次

[generate_pringles_batch.py](../scripts/openarm/generate_pringles_batch.py) 以 `--num-envs 1`、`--max-episodes`、`--seed` 和 `--augment-placement` 控制候選生成。native worker 透過既有 `run_openarm_pringles.py` 入口跑一次一條，使用固定抓姿的 JaxMP replay；批次入口將 `--augment-placement` 限定為顯式 XY/yaw 取樣，避免既有隨機 placement 搜尋替換候選。初次實驗設定 seed 42–53、每軸 ±5 mm、yaw ±3°，三種模式各四條。外觀組固定已驗收的軌跡，對燈光與 dome 環境貼圖重新取樣。XY 與 yaw 組分別用當前擺位重新量測碰撞幾何與支撐，再重算局部 waypoint、重播與重排時間。native replay 狀態與通過完整驗收各自記錄。每條輸出都需要重新擷取 Isaac 量測，並通過現有密集運動學與碰撞驗證。

```bash
# COAL_PYTHON 的環境需可載入 Coal / Pinocchio 依賴。
python scripts/openarm/generate_pringles_batch.py \
  --accepted output_data/accepted_pringles_handoff \
  --output-dir output_data/openarm_pringles_initial_randomization \
  --sim-python "$SIM_PYTHON" --coal-python "$COAL_PYTHON" \
  --num-envs 1 --seed 42 --max-episodes 12 --augment-placement
```

每條候選的 `result.json` 保存 seed、擺位、階段耗時、修正幅度、retiming、驗收結果及失敗原因。只有完整測量驗收通過且 export 成功的候選有 `training-episode-000000/manifest.json`。LeRobot converter 讀取這些 episode 資料夾，並再次查核 measured validation。

### 首輪實測結果

| 模式 | 驗收 | 每條耗時中位數 |
| --- | ---: | ---: |
| 固定軌跡、lighting / background | 4/4 | 68.0 s |
| Object XY，每軸 ±5 mm | 4/4 | 247.8 s |
| Object yaw，±3° | 4/4 | 245.2 s |
| 合計 | 12/12 | 241.5 s |

四條外觀資料逐幀量測軌跡皆等於原始 episode，實驗涵蓋三張 dome 貼圖及各自的燈光與旋轉參數。首條 yaw（seed 44）使用原生 spawn 作旋轉中心，實測起始 XY 連帶位移 0.059 mm。後續三條改用首幀罐子中心為旋轉中心，實測 XY 差在 0.0001 mm 內。seed 42 首次在 Isaac 擷取前遇到舊版驗收報告缺少 hash 的相容性問題，修正後重跑通過，驗收率對每個 seed 計一次。

`output_data/openarm_pringles_initial_randomization/summary-final.json` 記錄統計、實測擺位、幀數及各候選紀錄路徑。每組樣本數為四條，下一輪沿用本次擺位範圍及 `num_envs=1`。

三相機校準、120 條生成、LeRobot 轉換、訓練與部署指令見 [README 端到端操作手冊](../README.md#openarm-pringles-端到端操作手冊)。
