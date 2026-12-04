# OpenArm coupled IK 實驗

11 條 686 步軌跡中，沒有一條同時通過雙 TCP 全程追蹤、關節界限和程式所檢查的離散碰撞條件。B、C、E 消除了原本 276→277 的超速，但這個局部 solver 仍不足以直接產生可接受的交接軌跡。各組 status.json 均標為 rejected，trajectory.npz 保存的是研究用診斷序列。

## 模型與原始求解器

實際來源為 data/openarm_description/openarm_bimanual.urdf，README 記載從 lerobot_openarm commit 6201d1f 複製並改寫 mesh 路徑，檔案 SHA-256 為 b6cc9e98f2346fadc4f4ced6182f47604ebaeb9ac4f0dd23d7c0071493f90c59。雙臂各 7 旋轉軸及 2 平移指軸，共用機身。兩 TCP 均在 hand 的局部 +Z 80 mm，無附加旋轉；兩指沿相反 Y。左右基座安裝與鏡射 mesh 使用各自的 URDF transform。

核對同一批回放時段生成的 /tmp/IsaacLab/usd_20261203_183023_1157/openarm_bimanual.usd。joint_model.csv 列每一 URDF/USD joint 的父子、軸、joint-frame rotation、位置範圍、速度。USD revolute 使用度，表中已換算 rad。兩側 finger_joint2 的 USD 限位從 [0,.044] 擴為 [−.0088,.0528] m，Isaac task 在 articulation 初始化後還原 URDF 限位。14 個手臂位置限位在轉換精度內一致。Isaac 記錄交錯左右同編號關節，Pinocchio 按左臂及指、右臂及指排列。JaxMP 依 kin.joint_names 映射；程式皆按名稱對應，各陣列位置不可直接互換。

23 個 URDF collision mesh 均有對應 USD collision mesh，含機身。在各自 link 座標比較三軸 bounds（包括負 scale 與 origin），最大差 4.45e−8 m；USD 轉換設定使用 convex_hull、self_collision 關閉。Coal 沿用原三角網格、罐凸包，與 PhysX 凸包碰撞表面可能不同。原始軌跡以離線 FK 比對 Isaac 23 個 mesh link，全程最差位置 1.40 mm、旋轉 0.00947 rad。因而小於毫米的差距應與模型差一併解讀。USD mesh 與轉換資料見 mesh_bounds.json、usd_meshes.json、usd_conversion.yaml。

原控制器從相同 URDF 建立 JaxKinTree。solve_ik_batched 只接收 kin、雙 TCP 目標與加權因子。position 與 velocity limits 在 least-squares cost factor 中表示，預設 smooth=False 對應 velocity 權重零，warm start 用上一 raw 解。原 task 在 Isaac 寫入前裁切位置。控制器的 URDF 視覺化與 IK factor graph 是兩條路徑；既有 solve API 沒有硬距離不等式或 Coal collision pair 輸入。可以擴寫底層 optimizer，但僅接新 residual 無法保證硬限制。故選用已安裝的 Pinocchio、Coal、SciPy SLSQP 解小型 constrained QP，保持原 CLI 的呼叫路徑。並未假定 JAX 技術上不能解 constrained IK。

291 對沿用 grasp_link_audit.link_models：90 同臂非相鄰、121 左右臂、20 機身對臂、16 非指對物、4 指對物、20 對 pad、20 對 ground。跳過 22 個直接相鄰有 mesh 的 joint pair、無 mesh 的 world/TCP、3 個 link0 對環境、環境對環境。已檢查既有 D 的 dense clearance，5 mm 以下最常見的最近 pair 為右 link5–7（1174 樣本）與左 link5–7（631）；中間有 link6，這些並非直接相鄰或固定接合。保留在所有門檻，不為避開失敗排除。開頭的最小主間隙為 10.926 mm。

## 每步決策與失敗定義

從各組原始記錄步 14 的實測關節開始，確認有限且在位置範圍內。每步使用上一步狀態與相同 world TCP targets、物體 pose 和持握旗標，不用 Isaac 做求解。14 軸單次聯立最小化兩 TCP 線性化位置和旋轉誤差；位置權重 1，旋轉尺度 0.15 m/rad。二次項含阻尼與對上一增量的連續性正則化（H 的對角增量 .0005，上一增量係數 .0001）。位置與速度界限作用在決策變數上。arm 關節有效速度取 URDF 和 Isaac 兩者較低，J1–4 為 2.175、J5–7 為 2.61 rad/s。指軸跟隨封存的 jaw 序列，按 2 m/s 與行程限制積分，非 14 軸的自由決策變數。無經驗證實機速度表，故僅為模擬限制；如有實測表可用 --verified-velocity-limits 傳入逐軸較低上限。

距離限制在當步物體位置求值。接近 margin + 12 mm 的幾何對，以最近點局部 Jacobian 加入 n·(J_a−J_b)Δq ≥ margin−distance。主指標分別使用 0、3、5、10 mm，非持握指對罐要求不相交，預期持握手的 finger–can 單列。以 Coal 重驗非線性 endpoint。數值 QP 失敗或任一硬距離失敗即記錄原因並保留原關節作診斷；隨時間更新的物體仍可能與停住的姿態碰撞。這些步不得視為已接受的 IK 解。TCP 為追蹤目標，在事後全程驗證 20 mm / 0.45 rad。solver_failure 數表示當步求解／驗證失敗，不是全局不可行證明。每段再做三個等間距關節線性內點 FK、物體平移線性與旋轉短弧插值；內點違規使整條失敗。這是離散驗證，不提供 CCD 保證。

## 結果與成本

comparison.csv 包含所有組的碰撞步、連續事件、內點碰撞、主間隙、非持握穿入、TCP、速度、J3/J5 跳動、失敗類型、全程通過與成本。每組 samples.csv 為 2,741 個姿態，holding、unexpected、primary、violations 欄位列出 pair。穿入深度為 Coal 每對首筆接觸估計，非最大物理形變。速度統計使用相鄰實際／生成旋轉關節位置差除以 1/60 秒。

B 的 J3/J5 單步由 −44.066°/+44.076° 降為 −0.072°/+0.114°，全程手臂零超速，TCP 達標卻降至 61.4%。C0 的整步主碰撞從 200 降為零，內點仍遇到兩次主碰撞；C3 主碰撞內點零但最小間隙僅 2.85 mm。E0 TCP 達標 82.2%，全程仍有 62 步 solver failure。C0 在 396、E0 在 415 首次拒絕左手右指對罐；C5/E5 早在 197 即因右 link5–7 違反實際非線性間隙。未將 hold 步或零主碰撞等同完整成功。每格每配置僅一條輸入；無跨任務成功率或成本降低結論。

原始 A/D 的 generation_s 採封存完整回放與記錄時間，並非純 JaxMP kernel；B/C/E 是離線 solver 經過時間。offline_total_s 包括建立逐步診斷與內點檢查，不含啟動、模型載入及最終寫盤。各組程序並行，耗時受 CPU 共用影響。原始 A/D 缺少逐步 solver infeasible 布林資訊，統計留空。物體軌跡是外定輸入，各組都沒有力閉合、滑移、負重或釋放後物體獨立運動的驗證；所有組物理任務成功率未知。幾何／運動學 episode 條件則全數失敗。

## 重現

從 fork 根目錄執行以下指令，輸出指定為新目錄：

~~~bash
visualization_output/coupled_ik_study/reproduce.sh visualization_output/coupled_ik_repeat
~~~

單次 backend 可用 run 對某一 preserved recording 執行 --mode original、bounded 或 collision，--mm 指定間隙。A/D 使用保存的原始 solver 輸出離線重算幾何，其它組每次獨立求完整軌跡。模型、資產、封存 targets 與原環境須可讀。backend.patch 是本階段新增 solver 的 diff，原始輸入雜湊見 inputs.sha256。plots 直接從保存的 joints 產生。獨立重跑 E0 的 samples.csv 與原次逐值一致。
