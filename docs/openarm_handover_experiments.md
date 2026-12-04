# OpenArm 雙臂交接實驗

所有研究均使用 preserved replay 的固定右手抓姿、物體軌跡與交接時間。依實驗順序閱讀：

1. [68 個左手抓姿的完整軌跡評估](../visualization_output/trajectory_selection_68_verified/REPORT.md)。22 個通過 TCP gate，9 個在整步主指標零碰撞。每個 ID 目錄保存可重播的 handoff.json。
2. [Baseline、16、18、52 的診斷](../visualization_output/grasp_diagnostics_20261204/REPORT.md)。比較實際碰撞事件、幀間距離、手指相交及右 J5 跳動。
3. [Collision-aware IK 模型稽核與 ablation](../visualization_output/coupled_ik_study/REPORT.md)。14 軸聯立求解消除了原回放的超速跳動，11 條受測軌跡都未通過所有運動學與碰撞條件。各組軌跡和失敗原因供診斷使用。

[完整比較表](../visualization_output/coupled_ik_study/comparison.csv) · [J3/J5 時序圖](../visualization_output/coupled_ik_study/joints.png) · [291 對碰撞幾何的涵蓋範圍](../visualization_output/retargeting_audit_20261203/pair_coverage.csv)

從專案根目錄重跑離線 A–E 實驗：

~~~bash
visualization_output/coupled_ik_study/reproduce.sh visualization_output/coupled_ik_repeat
~~~

執行腳本中的 Python 與 cmeel 路徑對應原實驗工作站。其他主機須指定當地含 Pinocchio、Coal、SciPy 的環境與製圖用 Python。離線 IK 使用本分支保存的關節模型、collision meshes、罐子 mesh 與回放紀錄；要從頭重跑 Isaac 影片流程，另須配置原資料集、視覺資產與 Isaac 環境，詳見[篩選方法](../visualization_output/trajectory_selection_68_verified/METHODS.md)。
