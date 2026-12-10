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
