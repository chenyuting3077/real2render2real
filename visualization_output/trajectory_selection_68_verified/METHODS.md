# 雙臂抓姿的完整軌跡評估

## 重現

從目前 fork 的根目錄執行，使用已安裝的 Isaac/JaxMP 與 Coal 環境。所需的凍結候選池、baseline 和 52 fixtures 位於前一階段的 retargeting_audit_20261203。config.json 記錄解譯器及資產位置。每次指定新的輸出目錄。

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

每個數字目錄的 handoff.json 保留左手一筆、右手原 ID 5 一筆，直接供原入口的 --task bimanual-track --grasp-source preserved --bimanual-data 使用。正式回放的檔內索引是 [0,0]；歷史 ID 以檔內 source_candidate、目錄名稱與表內 source_id 識別。0、52 各只完整評估一次，smoke 資料直接納入 68 筆結果。

## 實驗條件

固定 93 個來源影格、10 fps no-twist 物體軌跡，初始 XY (0.31, 0.01) m，seed 0，單環境，每個完整回放均在新 Isaac 程序中啟動。右手 transform 與 width 固定；左 contact 57–68、右 16–57。所有完整回放的 count、closed、object 與右手所有 TCP target 均檢查逐值等於 baseline。原有 yaw correction、IK、rest、關節限位和軌跡生成保持一致。

第一階段於相同的初始場景，把每個候選依次限制為固定的單一 pair，呼叫原有 _screen_video_grasps()。記錄選後共同覆驗的 per-hand position／rotation residuals。每次測試皆依原生行為 reset controller。正式入口的 first-feasible 選擇維持預設。第二階段重新驗證單一 pair 的 gate 樣本，然後記錄正式 preserved replay 的實測 TCP、目標、關節與 Isaac link poses。未通過 gate 的軌跡指標留空。

## 指標與覆蓋

- **IK success rate** 是原 screening 中 position ≤ 0.02 m 且 rotation ≤ 0.45 rad 的受測手次數／實際受測手次數。左、右各 7 次，共 14 個 hand samples。gate_error 是最差正規化誤差；gate_failures 列出超出的手、條件與樣本數。full_tcp_pass_rate 另計完整軌跡上雙手同時達上述門檻的步數比例，另有分手持握期間比例與正式 replay_pass。原 solver 沒有回報獨立的布林收斂旗標。
- **TCP 誤差與姿態偏差** 分別量測歐氏距離、相對四元數的最短旋轉角。完整回放列出全程雙側最大、平均、每側最大與接觸期間值（mm／度）。gate_samples.csv 保留原始 m／rad。grasp 偏差比較 object-relative center 與 SO(3) 最短角；不折疊夾爪的 180° 對稱。
- **關節步差** 為實際相鄰記錄步的絕對差，不平滑或除以時間。joint_steps.csv 含 14 個轉動關節最大角差（度）、兩個實際記錄的每側第一指最大移動（mm）。全體角度峰值只取轉動關節。
- **碰撞統計** 沿用封存的 pair 規則、URDF collision mesh、can convex hull、pad box、ground halfspace 與 Coal 測試。每步 291 對，同側非相鄰 90、左右臂 121、軀幹對臂 20、非指對罐 16、指對罐 4、臂對墊 20、臂對地 20。主指標是排除 finger–can 後的命中步聯集；類型的 steps 是唯一時間步，pair_hits 是逐對筆數。類型可以重疊。完整逐步逐對資料保留於每個已回放候選目錄。
- **手指接觸** 各手依自身 closed 劃分 holding／nonholding，分別記錄總步數、任一指相交步、雙指同時相交步與 finger pair-hit 數。這些值獨立保存，沒有當作成功抓取或非法碰撞。未量測接觸深度、握力與承重。
- **階段** 依實際 closed 時序劃分為 approach、僅右手持握、雙持、左手持握／右手撤回、最後撤回與停留。phases.csv 提供各段的分母、碰撞步與比例。覆蓋 60 Hz 步 14–699 的 686 個離散樣本，沒有 swept collision。另未覆蓋開頭 setup 0–13、直接 parent–child、無 mesh frame、link0 對環境、can–pad／ground 等環境配對及未建模場景。主指標的 0 僅適用於此覆蓋。
- **耗時** gate_evaluation_s 是候選篩選的經過時間。replay_worker_s 含 Isaac 啟動、載入、JIT、單一 pair 重驗、回放、保存與關閉；replay_and_record_s 是其中回放至保存數值軌跡的時間。audit_worker_s 是離線稽核子程序時間。attributed_seconds 對一般候選計 gate 加實際發生的 replay／audit；smoke 的 gate 已在 replay_worker_s 內，只計一次。summary.json 的 wall_seconds 是從建立本次條件到最後一次 audit 結束，包括共享 gate worker 啟停與驗證，不含事後製表、開發及首次路徑錯誤的 smoke 嘗試。wall_seconds 與逐候選成本之和的差額是共享成本。
- **Pareto** 只對完成且通過正式 replay gate 的回放，逐組 objectives 最小化。所有目標均不較差且至少一項嚴格較佳構成支配；依保存的浮點值比較。非持握指尖相交只在明列的對照中作為一項偏好。沒有加權或自動選擇預設候選。
