# R2R2R 雙臂抓姿重定向｜架構、診斷與重現

審查範圍為目前 fork 的 experiment/openarm-preserve-grasp-frames，commit 4a8827d31a12fdc35a5ea20bc6703ff30187e4f6。兩組皆使用正式 preserved 入口。實驗資料與本報告獨立保存，正式程式、IK、URDF、預設 grasp 和既有實驗輸出都維持原狀。下文模組名若未註明目錄，OpenArm 模組位於 real2render2real/isaaclab_viser/openarm_simulators/。

## 1. 從影片到關節的呼叫鏈

定義 T_AB 為將 B 座標表示轉到 A 的齊次矩陣。E 是相對單一環境原點的機器人基座座標，O 是重建物體局部座標，G 是物體上的 OpenArm TCP 抓姿，D 是該步的目標 TCP。世界 +X 向工作台前方，+Y 向機器人左側。幾何長度以 m 表示。metadata 的 position 和 orientation 分開保存，orientation 是 wxyz；track、JaxMP FK 的七元組是 wxyz_xyz，Isaac state 與雙 TCP target 是 xyz_wxyz。SciPy Rotation 收 xyzw，程式在邊界重排。

| 次序 | 檔案、函式與行號 | 資料與座標 |
|---|---|---|
| 1 | scripts/openarm/prepare_bimanual_track.py:8 main → video_bimanual.py:143 prepare_bimanual_data、:58 hand_observations、:38 infer_contact | 由 tracker 的手部 keypoints、part_deltas、T_world_objinit、T_objreg_objinit 反算物體局部手部位置，除 dataset scale 得 m。依拇指、食指對網格表面的距離推定兩側 contact、intervals；這份輸入沒有直接量到機器人 TCP。 |
| 2 | video_bimanual.py:89 grasp_candidates → dependencies/rsrd/dependencies/jaxmp/src/jaxmp/extras/grasp_antipodal.py:59 from_sample_mesh、:166 to_se3 | 樣本與對向射線交點形成兩接觸點，檢查法線與寬度，以中點為 center、接觸連線為 closing axis。依手指中點距離排名。OpenArm 以 TCP Y 夾合、Z 接近，保存 position、wxyz 及每指半寬。舊檔的 orientation 取自 wrist，新產生的檔案分開保存 sampler 與 wrist 方向。 |
| 3 | scripts/openarm/run_openarm_pringles.py:17 _run_simulation、:121 建立 OpenArmPringlesBimanual → openarm_pringles_bimanual.py:52 load_track_data → openarm_pringles_pick.py:296 load_track_data、:145 upsample_part_deltas | 10 fps 原片 93 幀，當前從 frame 0 開始；60 Hz 回放、相鄰原幀相隔 6 步，共 553 個重採樣物體姿態。讀取 track hash、scale 與對應 DiG config。 |
| 4 | openarm_pringles_bimanual.py:68 _load_grasp_data → video_bimanual.py:210 load_bimanual_data、:170 replay_grasps → cardboard_handoff.py:73 compatible_grasp_indices | 核對 track 與 scale；preserved 直接讀完整 T_OG；每手候選要通過凸包弦長與可用夾幅檢查。另讀同一物體的 grasps.txt 作為初始擺位參考。它與兩手實際選中的候選有不同作用。 |
| 5 | openarm_pringles_pick.py:253 run_simulator、:236 _setup_joint_maps → openarm_pringles_bimanual.py:111 _create_controller、:214 _handle_reset → openarm_pringles_pick.py:404 _handle_reset、:438 _reset_object_state、:429 _approach_yaw | 以名稱對齊 JaxMP 與 Isaac joint order，rest 來自 Isaac default。單手參考抓姿的局部 +Z 經 part rotation 後取 yaw；物體擺位 yaw = nominal − atan2(a_y,a_x) + noise。雙手版 :117 委派父類，本實驗 nominal −0.70 rad、noise 0、XY=(0.31,0.01)。得到 T_EO(0)。該 yaw 作用於物體一次。 |
| 6 | openarm_pringles_bimanual.py:125 _screen_video_grasps | 對各手首末 contact 之間最多 7 個來源幀等距取樣，合併採樣時刻。持握手由初始物體姿態、縮放後 delta 與 T_OG 合成 target，未持握手在 screening 取 home。呼叫現有雙 TCP solver；按每手最差位置和旋轉誤差與 0.02 m／0.45 rad 門檻比較。先取各側第一個通過的候選，再用同一 solver 共同重驗 pair。這裡沒有檢查碰撞，也沒有跑完整 approach 或 retreat。 |
| 7 | openarm_pringles_pick.py:470 _update_object_states → video_bimanual.py:241 VideoContactTimeline.update、:248 phase → openarm_pringles_bimanual.py:325 _calculate_target_poses → cardboard_handoff.py:41 hand_approach_offset、:62 cardboard_target | 每步更新時序與 tracked object。物體依 T_EO(0) · ΔO(t) 寫入 simulation，delta 平移除 scale。對每手 D，T_ED = T_EO(t 或 anchor) · T_OG · Trans_Z(d(t))。持握 −0.005 m，接近／釋放等段用既有設定。觀測到 reach 時，video_bimanual.py:302 ObservedApproach.target 由實測 home、手部中點與接觸目標內插平移及 SLERP 旋轉。retreat/park 使用最後持握 anchor。TCP 軸方向與瞬時平移速度可不同。 |
| 8 | openarm_pringles_bimanual.py:369 _ik_wrapped → controllers/jaxmp_diff_ik_controller.py:292 compute_ik → JaxMP solve_ik_batched → openarm_pringles_pick.py:535 _update_robot_manipulation、:519 _handle_manipulation、:602 _handle_grasp_phase | 雙手 target 按 [left,right] 一起求解，以上一步 raw IK 解 warm start，按名稱映射至 Isaac，外層依 Isaac limits 裁切。夾爪另依 contact 設定。setup 完成後的 pre-grasp 與 post-release 使用 articulation position target，追蹤主段步 80–632 直接寫入 joint state。URDF 中 hand→hand_tcp 固定 0.08 m，IK 和實際量測都指向 hand_tcp，合成時不再補這段。 |
| 9 | openarm_pringles_bimanual.py:256 _handle_manipulation、:389 _target_state_error、_finish_episode；實驗的 visualization_output/openarm_orientation_phase2/collisions.py:46 起 | 保存實際 joint、TCP、targets、objects、closed 等。正式成功旗標是運動學 gate。實驗另讀整段 link 位姿，做離線幾何 intersection；原本正式選擇器不消費這個結果。 |

原始右手最佳化的 90 組搜尋只針對右臂。Git d40ace2 加入 yaw 與單手 loader 的 X-up 翻轉；412d6a7 首版雙手使用隨機物體 yaw；23c8762 恢復父類 yaw；4a8827d 提供 preserved。左右 URDF 限位與軸定義各自使用，搜尋不需要鏡射右手角度。

## 2. Candidate 52 的 transform

實驗來源為 visualization_output/openarm_left_search/prepare.py:15–50。原生 sampler 與實驗再定向須區分：52 繼承有效 antipodal 幾何，最終 quaternion 是實驗重建的側向方向。metadata 的 grasp_frame 標記沿用 sampler，單靠該字串不足以還原方向生成方法。

- 固定影片推定 contact、全段物體運動和右手原 ID 5 的 T_OG 與寬度。以 2,500 個 surface samples 產出 400 筆帶符號 proposal，388 筆通過兼容性檢查。
- 第一族 24 個含原始 pose。中心固定為 c0，旋轉為 R0 · Ry(α) · Rz(φ)，α 從 −150° 到 180°、間隔 30°，φ 為 0° 或 180°。右乘表示相對局部軸的組合；夾指翻轉沿該候選局部 approach Z，兩種轉動均以 TCP 原點為中心，沒有繞罐中心移動 TCP。
- 第二族在左手首次接觸（count 422）的世界 XY，將合格 closing-axis 方位角 mod 180° 分成 15° bins；按影片距離排名在每個非空 bin 取首筆，共 11 條接觸幾何。每條測試兩種接近方向及兩個指爪翻轉，共 44 個。設 y 為該 proposal 的 object-local signed closing axis，u = R_EO(422)^T [0,0,1]。定義 z = sign · normalize(u × y)，x = y × z，再構成 R_OG = [x y z] · Rz(φ)。候選 52 是第二族、第八個被取用的 bin 幾何（0-based 7）、sampler_index 803、sign=+1、φ=0°，世界 closing-axis 方位 mod 180° 約 3.528°。ID 是保存池的索引，bin 順序是首次出現順序。
- T_OG = Trans(c) · Rot(R_OG)。52 的 object-local c 為 (1.275165, −3.084529, 25.363399) mm、wxyz 為 (−0.56409230, 0.41771201, 0.58596585, 0.40492046)，單指寬 32.7674 mm。baseline c0 為 (−6.377714, −5.934444, 10.261707) mm，單指寬 30.7629 mm。**同一接觸幾何的方向枚舉沒有額外平移；從 baseline 換成 52 含有 17.1683 mm 的中心變化**。實際 TCP 另受局部 Z offset 影響，因此首次接觸 target 改變 16.169 mm。沒有變更物體擺位或右手 grasp。
- 68 組中 22 組通過既有雙臂 screening，6 組做全程試驗，31、52、56 在已檢查的幾何上各得 0 碰撞步。52 是這三組中左手持握位置誤差最低者，並非全空間最優解。正式縮小檔索引 [0,0] 對應左實驗 ID 52、右原 ID 5。單獨重抽 sampler 不保證重建同一 ID；應從封存的完整池或固定 handoff.json 重播。

## 3. 實際碰撞覆蓋

pair_coverage.csv 是本次按 URDF 與實驗迴圈列舉的完整表，涵蓋 26 個 URDF link 名稱（23 個有 collision mesh）與 can／pad／ground 三個形體。每個存檔步使用 Isaac link 位姿乘 URDF collision origin，對三角網格、罐子凸包、桌墊 box、地面 half-space 呼叫 coal.collide。幾何相交不提供抓力或負載。正式 OpenArm articulation 的 self_collision 與 enabled_self_collisions 均為 False，contact sensors 關閉；以下為離線檢查。

| 實際配對 | 每步數量 | 規則 |
|---|---:|---|
| 同側臂內／左右臂之間／軀幹對手臂 | 90／121／20 | 含掌、兩指，以及同手兩指的配對。直接 parent–child 排除。 |
| 機器人對物體 | 16 + 4 | 非指 link 對罐納入碰撞，包含兩手掌；四個 finger link 對罐逐筆記錄，算指標時在**所有階段**都豁免。 |
| 機器人對桌墊／地面 | 20／20 | 有 collision mesh 且名稱不以 link0 結尾的 link 才檢查。 |
| 合計 | 291 個 pair／步 | 同一幀有多對相交只算一個碰撞步。 |

未檢查項目包括 22 對直接相鄰且都有 mesh 的 parent–child、軀幹與左右基座三個 link0 各對 can/pad/ground 的 9 對、can–pad、can–ground、pad–ground，以及涉及 world／左右 hand_tcp 無 mesh frame 的組合。亦未對重建影像中的其他場景表面建碰撞體。**這是離散檢查**：686 個 60 Hz 記錄步（14–699），不覆蓋開頭 setup 的 0–13，也沒有對相鄰 685 個時間區間做 swept volume、CCD 或中間插樣。291 對全零以外，還要考慮哪些接觸被豁免。

候選 52 在既有主指標為 0/686；仍有 323 步發生手指／罐子相交。在各自 holding 時段外，左手有 19 步、右手有 5 步出現此接觸。左手雙指在其 72 個持握步均與罐子幾何相交，右手是 252/252。baseline 主指標為 200/686，其中左 link5 對機身為 175 步，左右手之間 21 步；分類可重疊。這些數據來自已保存的 Isaac link 位姿，無法給出深度、摩擦、夾持穩定性或掃掠安全性。

## 4. 右手 J5 事件

按 robot/joint 名稱取右 J5 的實際模擬位置，統計 max_t |q5(t)−q5(t−1)|，rad 轉 degree，不做 unwrap、不除時間、不平滑。baseline 及 52 在步 276→277 均為 +44.075924°。陣列索引為 262→263，來源影格時間為 32.667→32.833；右手單獨搬運，closed=[false,true]，雙持從 422 才開始。兩組在這兩步的右 TCP target、實測 TCP 與實際七軸值逐值相同。下表 TCP 為環境基座座標的 xyz (m) 與 wxyz。

| 記錄 | 步 276 | 步 277 |
|---|---|---|
| 目標 TCP xyz | (0.301461, 0.004891, 0.369395) | (0.300969, 0.004831, 0.371359) |
| 目標 TCP wxyz | (−0.501870, 0.440789, 0.546756, 0.504866) | (−0.501835, 0.440735, 0.546786, 0.504915) |
| 實測 TCP xyz | (0.300224, 0.004981, 0.370671) | (0.299833, 0.004926, 0.372524) |
| 實測 TCP wxyz | (−0.455498, 0.485446, 0.551509, 0.502694) | (−0.458655, 0.482451, 0.551201, 0.503045) |
| 實際右 J1–J7，° | (44.00, 2.82, −43.79, 0.15, −49.98, 37.52, 90.00) | (44.16, 3.35, −87.85, 1.15, −5.90, 37.64, 90.00) |

目標只移動 2.025 mm、0.00988°。baseline solver trace 顯示第 277 步 seed 為前一步 raw 解；J5 的 seed/raw 為 −49.97789°／−5.90196°，裁切沒有造成這個 J5 差值；當時右 J7 raw 輕微越界。右 TCP 未加權幾何 Jacobian 的最小奇異值由 0.0002293 變 0.0016365，前一步條件數約 7894。固定同一 target，僅將前一步 seed 的 J7 裁回限位（差約 0.00063°），單步重算 J5 變化降至 0.096°，右 TCP 誤差仍相近。這支持近奇異姿態下的初始化敏感性；無法據此證明全程改 seed 都能改善。52 的舊紀錄沒有獨立的 raw solver buffer；兩案實際值有直接比對，raw/seed 的數據取自 baseline 的獨立診斷。完整精度見 j5_event.json 與 baseline/solver_probe.json。

## 5. 最小侵入設計提案（未實作）

| 建議檔案、函式 | 工作邊界與可重用部分 |
|---|---|
| openarm_simulators/video_bimanual.py，沿用 hand_observations、infer_contact、grasp_candidates、load_bimanual_data、replay_grasps | 延用既有影片與完整 T_OG 表示、每指 width 與 SHA 核對。若擴充 metadata，可選填「不因 shortlist 重排而變」的 source ID、幾何來源、方向 variant 與 seed，保留現有 schema 的讀取能力。 |
| 擬新增相鄰的 grasp_retargeting.py，純幾何函式 generate_grasp_variants | 輸入 mesh、候選、每手 frame convention 與觀測依據，輸出物體局部 pose 列表。重用原 AntipodalGrasps、compatible_grasp_indices 與平行夾爪 symmetry。固定中心方向枚舉與重採樣中心明列為不同族。水平側抓僅作可選 proposal，一個物體的世界 yaw 或 ID 不成為通用規則。 |
| openarm_pringles_bimanual.py，_screen_video_grasps、_calculate_target_poses | 第一個最小改動是讓現有篩選器**可選**回傳數個達原門檻的 pair 及每手誤差；固定手的 transform 只讀，可交換左右角色。重用既有雙 TCP IK 與 joint map。保持時間參數、目標合成及 controller 實作單一來源。只在 opt-in 離線工具中評估整段，不使預設 replay 支付額外成本。 |
| 擬新增 scripts/openarm/evaluate_bimanual_grasps.py 與不依賴 UI 的 pair 檢查函式 | 接收候選 pair、時間軸、URDF link 與場景 collider 清單；重用正式 replay 及既有 audit 的 mesh loader、link pose、coal.collide。將 pair 清單、排除理由、每手接觸允許時段、離散／掃掠覆蓋分開輸出。沿用原 TCP/limit gate，另列每階段碰撞、finger–object、最小距離（若量測）、J5／其他關節步差及時間。碰撞與跳動可作離線拒絕或排名，不把 screening pass 當成 task success。 |
| scripts/openarm/prepare_bimanual_track.py 與 run_openarm_pringles.py | 初版可完全沿用。離線工具輸出新的 handoff.json 與評估報告，由 --bimanual-data 配合 preserved 消費；不可覆寫來源或把示例候選變成預設。 |

驗證順序：先以兩個已封存 fixture 比對原有 target、關節及逐步 pair，再以新的影片、物體、擺位及角色交換驗證候選機制。若提出連續安全宣稱，需明確定義關節與物體之間的時間內插，再做 swept 或有界距離檢查；運動學資料不足以替代承重試驗。J5 的 seed 對照應獨立測整段；本階段沒有改 solver 或引入 motion planner。
