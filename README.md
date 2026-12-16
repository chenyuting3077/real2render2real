# Real2Render2Real
**Scaling Robot Data Without Dynamics Simulation or Robot Hardware**

[Project Page](https://real2render2real.com) | [arXiv](https://arxiv.org/abs/2505.09601)

Justin Yu*, Letian Fu*, Huang Huang, Karim El-Refai, Rares Ambrus, Richard Cheng, Muhammad Zubair Irshad, Ken Goldberg

University of California, Berkeley | Toyota Research Institute
*Equal contribution

> RTX 5080 with a single conda environment: start with the [installation guide](docs/install_rtx5080_conda.md), then follow the [full pipeline guide](docs/run_rtx5080_conda.md).

OpenArm Pringles 的校準、生成、訓練與部署指令見 [端到端操作手冊](#openarm-pringles-端到端操作手冊)。

## TODOs
- [X] **September 22nd, 2025:** Initial release (real-to-sim pipeline, data generation pipeline, assets dataset, policy training infrastructure)
- [ ] **Coming Soon!** Release converted datasets for diffusion policy and π₀-FAST to Hugging Face
- [ ] Integrate GraspNet-baseline for better grasp generation

## Overview 
**TLDR;** Real2Render2Real (R2R2R) is a scalable pipeline for generating data to train generalist manipulation policies - without dynamics simulation or teleoperation. 

https://github.com/user-attachments/assets/ef32378b-fdcd-4682-b27e-dee6881bd75c


The code used in this project to deploy high-frequency visuomotor policies on the YuMi IRB14000 robot is hosted on repo [uynitsuj/yumi_realtime](https://github.com/uynitsuj/yumi_realtime)

## Installation
Clone the repo and its submodules with: 
```bash
git clone --recursive https://github.com/uynitsuj/real2render2real.git
```
The submodules will be installed in [`dependencies/`](dependencies/).

We have three environments for each step in the pipeline: real-to-sim asset and trajectory extraction, 3DGS-to-mesh, and data generation.  

If you want to go directly to data generation, unzip `outputs.zip` and `data.zip` in the root of the repo and head to [Data Generation](#data-generation). 

## Real-to-Sim Asset and Trajectory Extraction

Set up your environment using conda and follow the install steps in [env_real_to_sim.sh](env_real_to_sim.sh)

The scans and demonstrations for all of our objects and tasks can be found [here](https://drive.google.com/drive/folders/1i3NFvjleSeClqEq7wNnIMyBFIAZW-3b0?usp=sharing).
We additionally provide all of the outputs from our asset and trajectory extraction in `outputs.zip` found [here](https://drive.google.com/drive/folders/14I_Y66uaiAbUDb5nO-uf_mLw4_OBgvdQ?usp=sharing) if you want to better follow along or go directly to [data generation](#data-generation). 

Set up the conda environment for running real-to-sim by following the install outlined in `env_real_to_sim.sh`. 
 
### Using Custom Data
To capture your own objects you should follow [this guide](https://docs.nerf.studio/quickstart/custom_dataset.html). All of our objects were captured using a LiDAR-supported iPhone with Polycam. For your demonstration videos we recommend recording it in a similar manner as we have done [here](https://drive.google.com/drive/folders/1i3NFvjleSeClqEq7wNnIMyBFIAZW-3b0?usp=sharing). 

### Training 4D-DPM
Note: if you aren't training from scratch and are using our provided GARField and DiG outputs you will have to edit the data path to reflect the scan's path on your machine in the `config.yml` for GARField and DiG.  

1) **Train GARField** We train GARField for 8000 steps by running the following in the root of the repo: `ns-train garfield --data <path/to/datasetname>`. This will produce an output config file inside `output/datasetname/garfield/<timestamp>/config.yml`. Example run:
```
ns-train garfield --data scans/coffee_maker
```

2) **Train DiG**  We then train DiG for 8000 steps, once again running in the root of the repo: `ns-train dig --data <path/to/data/directory> --pipeline.garfield-ckpt <path/to/config.yml>`, using the output config file from the GARField training. Example run:
```
ns-train dig --data scans/coffee_maker  --pipeline.garfield-ckpt outputs/coffee_maker/garfield/2025-02-16_195942/config.yml
```

3) **Segment the model**: inside the viewer for DiG, you should see the following GUI:
<img src="img_assets/1_dig_gui_init.png" width="70%" alt="image">
First we need to segment the model. To do this, click on the "Click" button, then click inside the viewer window to select a point in 3D. Next, click "Crop to Click". You should see a result like this:
<img src="img_assets/3_dig_gui_adjust.png" width="70%" alt="image">
Next adjust the group level until only the object is segmented, like this:
<img src="img_assets/4_dig_gui_save.png" width="70%" alt="image">
For a rigid object, you will just press "Save Rigid-Body State". For an articulated object switch to "Cluster" mode, then click "Cluster Scene" try to pick a scale such that the fewest parts are segmented while maintaing the part of interest. You can cluster multiple times, only the final clusters are saved. Then press "Save Articulated Body State". For visual clarity check out Robot See Robot Do's explanation: https://github.com/uynitsuj/rsrd?tab=readme-ov-file#training-4d-dpm
<img src="img_assets/5_dig_gui_final.png" width="70%" alt="image">
If you want to segment multiple rigid objects you will have to then press "Undo" and repeat the process for the next object. Each clustered object can be found in `outputs/datasetname/state_rigid_<timestamp>`.

### Reconstructing Video Motion
We require hand tracking to sample grasps so please follow the steps to install [HaMeR](https://github.com/geopavlakos/hamer), this will involve downloading model weights. Make sure that their [demo script](https://github.com/geopavlakos/hamer?tab=readme-ov-file#demo) runs properly before continuing!  

Example run:
```bash
conda activate r2r2r_rsrd
python dependencies/rsrd/scripts/run_tracker.py  --is-obj-jointed False --dig-config-path outputs/cardboard_box/dig/2025-04-18_204749/config.yml  --video-path demonstrations/cardboard_box_lift.MOV --output-dir outputs/cardboard_box/track --save-hand`
```


## 3DGS-to-Mesh
Set up the conda environment for running SuGaR by following the steps in [env_3dgs_to_mesh.sh](env_3dgs_to_mesh.sh)

Training SuGaR:
```
conda activate r2r2r_sugar
python dependencies/SuGaR/full_train_pipeline.py -s /home/<user>/real2render2real/outputs/cardboard_box/state_rigid_20250418_205353
```

After creating the mesh the normals may not be correct and the grasps generated initially from RSRD might not be the best. We refine these by running:

```
conda activate r2r2r_rsrd
python dependencies/rsrd/scripts/dev_grasp.py --dig-config /home/<user>/real2render2real/outputs/cardboard_box/dig/2025-04-18_204749/config.yml
```
This will produce a mesh with updated normals called `<mesh_name>_fixed_normals_centered.obj` and generate a new `track` folder. Ensure that the `track` folder is named just `track`.

## Data Generation
The environment for data generation is managed using [uv](https://docs.astral.sh/uv/). The instructions for manual installation are included in [env_data_gen.sh](env_data_gen.sh).

### Preparing Data for IsaacLab
Download and unzip data.zip from [here](https://drive.google.com/drive/folders/14I_Y66uaiAbUDb5nO-uf_mLw4_OBgvdQ?usp=sharing) into the root of the repo. This contains all of the assets we use for our tasks. If you haven't already, also download outputs.zip from [here](https://drive.google.com/drive/folders/14I_Y66uaiAbUDb5nO-uf_mLw4_OBgvdQ?usp=sharing) into the root of the repo. These are all of our tracked and grouped objects along with their meshes (this folder is ~50GB unzipped).

If you're using a new asset mesh you will have to convert it into a usd by running a variation of the following:
```
source .venv/bin/activate
python dependencies/IsaacLab/scripts/tools/convert_mesh.py outputs/cardboard_box/state_rigid_20250418_205353/sugarfine_3Dgs7000_
densityestim02_sdfnorm02_level005_decim200000_normalconsistency01_gaussperface6_fixed_normals_centered.obj outputs/cardboard_box/state_rigid_20250418_205353/usd/sugarfine_3Dgs7000_densityestim02
_sdfnorm02_level005_decim200000_normalconsistency01_gaussperface6_fixed_normals_centered.usd --make-instanceable --collision-approximation none --mass 1.0
```
Then make sure to include the path of the usd you want to use in the `[robot]_scene_cfg.py` for the given task.

### Running Data Generation
You can run data generation by running:
```
python scripts/run.py
```
Uncomment the `scene_config` and `simulator` of the environment you want to simulate.

This will generate a series of folders in `output_data/<task_name>/` with `output_data/<task_name>/successes/` being successful rollouts that you should use for training.

### Table Randomization
To do table randomization you will need to go to [vMaterials](https://developer.nvidia.com/vmaterials) and make an NVIDIA developer account. If you're using linux select `vMatierals X.Y for Linux` and it will install a `.run` executable. In a terminal run `chmod +x <executable>.run` then `sudo ./<executable>.run` it will then ask if you want to set system-global files to set the variable "MDL_USER_PATH" to "/opt/nvidia/mdl/vMaterials_2/" we selected yes. Now in whatever simulator you're using make sure to uncomment `randomize_table()` and run `source .venv/bin/activate && python scripts/run.py` in a new terminal! 

## Policy Training

For π₀-FAST policy training see https://github.com/Max-Fu/openpi/tree/main for details. You will need to convert the generated R2R2R data into the proper format using this script: [convert_dpgs_data.py](https://github.com/Max-Fu/openpi/blob/main/scripts/convert_dpgs_data.py) 

For diffusion policy training see https://github.com/Max-Fu/tinydp for details.

## Common Issues
- `No module named vitpose_model` in `_hamer_helper.py`: you can edit the file and include the following lines below `hamer_directory = ...`
```
import sys
sys.path.insert(0, str(hamer_directory.absolute()))
from vitpose_model import ViTPoseModel
```  
- "ValueError: ``target_reduction`` must be between 0 and 1" when performing analytical grasp sampling & scoring: this may be due to an outdated trimesh version. To resolve this, try changing `_mesh = _mesh.simplify_quadric_decimation(150)` in line 315 in `dependencies/rsrd/rsrd/robot/graspable_object.py` to `_mesh.simplify_quadric_decimation(face_count=150)`
- If you encounter issues with gsplat not building correctly try uninstalling gsplat and reinstalling with this command: 
```
NVCC_FLAGS="-gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_120,code=sm_120" pip install git+https://github.com/nerfstudio-project/gsplat.git@v1.4.0
``` 
- Viser import "No module named 'websockets.asyncio': Consult [asyncio_error.md](asyncio_error.md) for steps to debug.
- Cannot import cmake when running `./isaaclab.sh --install` or `egl_probe error`: try to make sure it is pointing to a compiled cmake and not one installed from pip. Also try to run `./isaaclab_alt.sh --install` 

## Bibtex
If you find this useful, please cite the paper!
<pre id="codecell0">@misc{yu2025real2render2realscalingrobotdata,
      title={Real2Render2Real: Scaling Robot Data Without Dynamics Simulation or Robot Hardware}, 
      author={Justin Yu and Letian Fu and Huang Huang and Karim El-Refai and Rares Andrei Ambrus and Richard Cheng and Muhammad Zubair Irshad and Ken Goldberg},
      year={2025},
      eprint={2505.09601},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2505.09601}, 
} </pre>

---

## OpenArm Pringles 端到端操作手冊

從已驗收的 R2R2R 軌跡開始，依序執行三相機校準、單筆驗證、單環境批次生成、30 Hz LeRobot 轉換、SmolVLA 訓練及部署。原始資料以 60 Hz 保存。可先用名義腕部外參跑單筆軟體驗證，正式三相機資料需要通過實機留出驗證的校準檔。

| 步驟 | 指令 |
| --- | --- |
| 環境變數與實機標定板錄製 | [三相機與手眼校準](#三相機與手眼校準) |
| 求解兩支腕部相機外參 | [求解實機腕部外參](#求解實機腕部外參) |
| 生成一筆並轉換驗證 | [單筆三相機軟體驗證](#單筆三相機軟體驗證) |
| 生成 120 條並清點通過數 | [生成 120 條與清點合格資料](#生成-120-條與清點合格資料) |
| 批次轉換、視覺化與訓練 | [LeRobot v3.0 與 SmolVLA](#lerobot-v30-與-smolvla) |
| 模擬與實機 rollout | [模擬評估及實機部署](#模擬評估及實機部署) |
| 回歸測試 | [回歸與後續效能紀錄](#回歸與後續效能紀錄) |

先依 [OpenArm 本機資產與環境](#setup-and-local-assets) 設好 Isaac Sim 環境和重建資產，並確認 `output_data/accepted_pringles_handoff/` 指向已驗收的 `retimed/` 回放與正式 episode。Quest 端使用實驗室的 LeRobot 0.6.2 環境及 VR Pringles 參考資料。單相機 smoke、首輪 12 條與驗收重現細節保存在 [驗收紀錄](docs/openarm_pringles_accepted_replay.md)。 抓姿篩選與 IK 研究的完整輸出收錄在 [test 分支的實驗紀錄](https://github.com/chenyuting3077/real2render2real/blob/34ee1fd8b132ff6319a30a569fee29706d94bcb7/docs/openarm_handover_experiments.md)。

### 三相機與手眼校準

維持每個 Isaac 進程一個環境。指定三個角色後，由 capture 在每個 60 Hz tick 寫入物體與關節狀態、更新感測器、擷取三路 RGB，再用同一個 `sim_step` 寫入 logger。Body 保留現有 H5 的 base-relative pose。capture 以各側實測 `link7` pose 合成腕部 optical pose，再更新相機。校準也使用 `link7`，可直接對應實驗室 IsaacLab 與 link7 重合的 `ee_tcp`。R2R2R 的抓取 `hand_tcp` 位於手指前方，使用不同的座標原點。ROS optical 座標為 X 向右、Y 向下、Z 向前，四元數以 wxyz 儲存。實機內參含各機序號、解析度與畸變；若使用去畸變影像，capture 與部署需共用對應的有效內參。

| 角色 | R2R2R 來源名稱 | Quest / LeRobot | SmolVLA |
| --- | --- | --- | --- |
| Body | `body_cam`（單相機入口為 `camera_0`） | `observation.images.body_cam` | `observation.images.camera3` |
| 左腕 | `wrist_cam` | `observation.images.wrist_cam` | `observation.images.camera2` |
| 右腕 | `right_wrist_cam` | `observation.images.right_wrist_cam` | `observation.images.camera1` |

三相機 capture 輸出表列的三個名稱。`--nominal-wrist-cameras` 的 manifest 標為 `camera-smoke` 與 `training_eligible=false`，LeRobot 只能用 `--three-camera-smoke` 讀取。正式三相機使用 `--wrist-calibration` 載入通過實機留出驗證的報告。校準用現有 Quest recorder 及固定 ChArUco 板。每腕取 20–25 個帶有不同俯仰與 roll 的靜態視角，每個姿態停留至少 1 秒。逐幀用 ChArUco/PnP 求 `T_camera←board`，用馬達角轉換及 FK 求 `T_base←link7`，分別解出左右 `T_link7←camera`。第三條錄製移動並旋轉標定板，檢查留出重投影 RMS ≤ 2 px、方法間差異 ≤ 5 mm／0.5°。交付時記錄量測來源、相機序號、座標約定、標定板實測尺寸、各側矩陣及留出結果。

Quest recorder 在每個 30 Hz 資料列收集三路影像和關節狀態。資料列具有共同的 `frame_index / 30`，實機曝光時差另用三路可見的閃光時間碼或可比較的裝置時間戳量測。模擬輸出查核三路 640×480 的 RGB 影像在每條 episode 具有相同幀號、幀數與 60 Hz PTS。Logger 完成後再跑既有 measured validation 與 export。Converter 對三路使用相同的降採樣索引和時間基準，並從區間終點重建絕對 action。先用一條實測驗收的軌跡做三路讀回，再使用同一個 capture 設定生成完整批次。已有 `retimed` 產物可供重新擷取。

以下命令從 R2R2R repo 根目錄設定變數。將 `out` 指向新目錄。相機設定沿用實驗室的 udev 裝置名稱，CAN 連線依實驗室 README 開啟。

```bash
repo="$PWD"
lab="$HOME/Stanley_ws/lerobot_openarm"
sim="$HOME/miniforge3/envs/r2r2r/bin/python"
lr="$lab/.venv/bin"
coal_lib="$lab/.venv/lib/python3.12/site-packages/cmeel.prefix/lib"
reference="$HOME/.cache/huggingface/lerobot/ethanCSL/openarm_pringles_lerobot_real_v00"
out="$repo/output_data/openarm_pringles_120_$(date +%Y%m%d_%H%M%S)"
task='Pick up the Pringles can with the right arm, hand it to the left arm'
cameras='{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}'
rename3='{"observation.images.right_wrist_cam":"observation.images.camera1","observation.images.wrist_cam":"observation.images.camera2","observation.images.body_cam":"observation.images.camera3"}'
rename1='{"observation.images.body_cam":"observation.images.camera3"}'
```

校準資料錄製時，在 Quest 依序各錄左腕、右腕及留出板位，並在記錄中對照 episode index。

```bash
(
  cd "$lab" || exit
  env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 "$lr/lerobot-record" \
    --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
    --robot.cameras="$cameras" --teleop.type=openarm_quest \
    --dataset.repo_id=local/openarm_charuco_handeye \
    --dataset.root="${out}_handeye" --dataset.no_stamp=true --dataset.push_to_hub=false \
    --dataset.single_task="OpenArm ChArUco hand-eye calibration" \
    --dataset.num_episodes=3 --dataset.fps=30 --dataset.episode_time_s=180 \
    --dataset.streaming_encoding=true --dataset.encoder_threads=2
)
```

### 求解實機腕部外參

先在三路影片挑選每個靜止姿態的清晰幀。建立 `wrist_samples.json`，頂層為 `wrist_cam` 與 `right_wrist_cam`。每側提供 `serial`、640×480 的 `intrinsics`（fx、fy、cx、cy）、OpenCV `distortion` 係數，以及 `fit` 和 `held_out`。後兩欄各為含 `episode` 和 `frames` 的物件，episode 使用錄製索引，frames 使用該 episode 內的幀號。每側建議 20–25 個 fit 姿態，留出 episode 選多個姿態。左右腕可各自挑選清晰幀。工具用留出區首個姿態定位移動後的板，並用其餘留出幀驗證投影。輸出含實機來源與兩側驗證結果。

```bash
wrist_samples="$repo/output_data/wrist_samples.json"
wrist_calibration="$repo/output_data/pringles_wrist_calibration.json"
"$lr/python" scripts/openarm/calibrate_wrist_cameras.py "${out}_handeye" \
  --lab-sysid "$HOME/Stanley_ws/IsaacLab/scripts/tools/sysid" \
  --motor-calibration "$lab/calibration.json" --samples "$wrist_samples" \
  --square-m "$CHARUCO_SQUARE_M" --marker-m "$CHARUCO_MARKER_M" \
  --output "$wrist_calibration"
```

`CHARUCO_SQUARE_M` 和 `CHARUCO_MARKER_M` 填入印刷後實際量測的尺寸，單位為公尺。應以量測相機的有效內參與畸變求解，並在部署端記錄是否採用相同 K 的去畸變影像。Isaac 的 RGB 是 pinhole 影像。此版 RTX 的 aperture offset 有限制，實機主點與畸變效果應另做投影比對。

### 單筆三相機軟體驗證

```bash
smoke="${out}_three_camera_smoke"
env LD_LIBRARY_PATH="$coal_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python scripts/openarm/generate_pringles_batch.py \
  --accepted "$repo/output_data/accepted_pringles_handoff" \
  --output-dir "$smoke" --sim-python "$sim" --coal-python "$lr/python" \
  --num-envs 1 --max-episodes 1 --seed 45 --nominal-wrist-cameras
HF_DATASETS_CACHE=/tmp/r2r2r-lerobot-datasets \
  "$lr/python" scripts/openarm/convert_to_lerobot.py \
  "$smoke/candidate-000000/camera-smoke-episode-000000" \
  --output "${smoke}_lerobot" --repo-id local/openarm_three_camera_smoke \
  --reference "$reference" --calibration "$lab/calibration.json" --fps 30 \
  --camera-map body_cam=body_cam --camera-map wrist_cam=wrist_cam \
  --camera-map right_wrist_cam=right_wrist_cam --three-camera-smoke
```

這一步重播一條已驗收的 60 Hz 軌跡，並重新跑 measured validation。名義相機輸出放在 `camera-smoke-episode-000000`，候選的 `result.json` 標為 `camera_smoke_exported=true`。已有實機校準後，改用新輸出路徑和 `--wrist-calibration "$wrist_calibration"` 做單筆驗證，轉換命令省略 `--three-camera-smoke`。

### 生成 120 條與清點合格資料

```bash
env LD_LIBRARY_PATH="$coal_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python scripts/openarm/generate_pringles_batch.py \
  --accepted "$repo/output_data/accepted_pringles_handoff" \
  --output-dir "$out" --sim-python "$sim" --coal-python "$lr/python" \
  --num-envs 1 --max-episodes 120 --seed 100 \
  --augment-placement --xy-m 0.005 --yaw-deg 3 \
  --wrist-calibration "$wrist_calibration"
```

120 是候選上限，每組 40 條。40 條外觀候選共用同一條已驗收運動軌跡。重新開 shell 時，將 `out` 指回已完成的批次根目錄。完成後先查看分組 `summary.json`，再逐筆比對 `result.json`、training manifest 與 converter 的量測驗收和 30 Hz 重採樣檢查。候選通過率用 measured acceptance 除以已結束的候選數，錄影範圍及轉換結果另外記錄。以下會印出三種數字，並將可交給 converter 的來源路徑寫到清單。正式三相機使用 `view=three`。既有單相機批次可指定 `view=body`。

```bash
view=three
"$lr/python" - "$out" "$lab/calibration.json" "$repo/scripts/openarm" "$view" <<'PY'
import json
from pathlib import Path
import sys

batch, calibration, scripts = map(Path, sys.argv[1:4])
sys.path.insert(0, str(scripts))
from convert_to_lerobot import check_camera_rig, read_episode

view = sys.argv[4]
required = {"camera_0"} if view == "body" else {"body_cam", "wrist_cam", "right_wrist_cam"}
calibration = json.loads(calibration.read_text())
batch_summary = json.loads((batch / "summary.json").read_text())
attempted = sum(group["attempted"] for group in batch_summary.values())
accepted = 0
eligible = []
for report in sorted(batch.glob("candidate-*/result.json")):
    data = json.loads(report.read_text())
    if data.get("accepted") is not True:
        print(report.parent.name, data.get("failure_stage"), data.get("failure_reason"))
        continue
    accepted += 1
    episode = report.parent / "training-episode-000000"
    try:
        manifest, *_ = read_episode(episode, 30, calibration)
        if not required.issubset(manifest["cameras"]):
            raise ValueError(f"missing camera roles: {sorted(required - set(manifest['cameras']))}")
        if view == "three":
            check_camera_rig(episode, manifest, camera_smoke=False)
    except (OSError, KeyError, ValueError, AssertionError) as error:
        print(f"{report.parent.name}: {error}")
        continue
    eligible.append(str(episode.resolve()))
if accepted != sum(group["accepted"] for group in batch_summary.values()):
    raise SystemExit("summary.json and candidate result.json disagree")
(batch / f"episodes-{view}-30.txt").write_text("".join(path + "\n" for path in eligible))
print(f"Attempted={attempted}  Accepted={accepted}  Ready for {view}/30 Hz conversion={len(eligible)}")
PY
```

### LeRobot v3.0 與 SmolVLA

```bash
export HF_DATASETS_CACHE=/tmp/r2r2r-lerobot-datasets
dataset="${out}_lerobot_${view}_30"
dataset_id="local/openarm_pringles_r2r2r_${view}_30"
mapfile -t episodes < "$out/episodes-$view-30.txt"
camera_args=(--camera-map camera_0=body_cam)
rename="$rename1"
if [[ $view == three ]]; then
  camera_args=(--camera-map body_cam=body_cam --camera-map wrist_cam=wrist_cam --camera-map right_wrist_cam=right_wrist_cam)
  rename="$rename3"
else
  camera_args+=(--single-camera-smoke)
fi
if (( ${#episodes[@]} )); then
  "$lr/python" scripts/openarm/convert_to_lerobot.py "${episodes[@]}" \
    --repo-id "$dataset_id" --output "$dataset" --reference "$reference" \
    --calibration "$lab/calibration.json" --fps 30 "${camera_args[@]}"
fi
"$lr/lerobot-dataset-viz" --repo-id "$dataset_id" --root "$dataset" \
  --episode-index 0 --save 1 --output-dir "${dataset}_viz" --num-workers 0
```

完整轉換成功後，以輸出 `meta/info.json` 的 `total_episodes` 為最終可訓練資料數。確認 `fps=30`、`codebase_version=v3.0`、`robot_type=openarm_umeow`、state 和 action 均為 16 維、命名交錯順序一致。單相機輸出標有 `single_camera_smoke`。格式上兩套資料都提供絕對馬達目標，Quest 的 action 來自 teleop 指令，R2R2R 則由驗收後的區間終點位置與夾爪事件重建。

SmolVLA 使用已快取的 base 權重。若缺 tokenizer 或模型設定，可以先由 lab venv 的 `hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 填入 Hub cache。以下從暫存 base 設定清除原始 6 維 input schema，讓 trainer 根據實際 dataset 建立模型輸入及 normalizer。先跑一個 optimizer step，長訓練使用三相機資料。

```bash
base="$HOME/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
policy_init="$(mktemp -d /tmp/openarm-smolvla-base.XXXXXX)"
"$lr/python" - "$base" "$policy_init" <<'PY'
import json
from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:])
for entry in source.iterdir():
    if entry.name != "config.json":
        (target / entry.name).symlink_to(entry.resolve())
cfg = json.loads((source / "config.json").read_text())
cfg["input_features"] = {}
(target / "config.json").write_text(json.dumps(cfg, indent=2))
PY

train_smolvla() {
  "$lr/lerobot-train" \
    --policy.path="$policy_init" --policy.load_vlm_weights=false \
    --policy.device="$1" --policy.push_to_hub=false \
    --dataset.repo_id="$dataset_id" --dataset.root="$dataset" \
    --dataset.video_backend=pyav --rename_map="$rename" \
    --batch_size="$2" --steps="$3" --save_freq="$4" --num_workers=0 \
    --wandb.enable=false --output_dir="$5"
}
train_smolvla cpu 1 1 1 "${dataset}_smoke"
# 完成三相機讀回後，以三相機 dataset 重設上述變數再執行這行。
train_dir="${dataset}_train"
if [[ $view == three ]]; then
  train_smolvla cuda "${BATCH_SIZE:-2}" "${STEPS:-10000}" 1000 "$train_dir"
fi
```

### 模擬評估及實機部署

核對 checkpoint 的 state/action 都是 16 維、三個預期 image keys 與 normalizer。先用同一 checkpoint 在實驗室 IsaacLab 的 closed-loop handover server 跑小樣本。這個 server 使用自身的物體動力學和成功條件，可測出 kinematic replay 未覆蓋的閉環問題。以下是兩個 terminal。第二個 terminal 需先載入前面定義的路徑、`task` 和 `rename3`。

```bash
# Terminal 1
cd "$HOME/Stanley_ws/IsaacLab"
conda activate env_isaaclab
./isaaclab.sh -p scripts/tools/lerobot_sim_server.py --enable_cameras --headless \
  --task Isaac-PickUp-RedCube-OpenArm-IK-Abs-v1 --task_mode handover \
  --domain_randomization none
```

```bash
# Terminal 2
checkpoint="$train_dir/checkpoints/last/pretrained_model"
"$lr/python" - "$checkpoint/config.json" <<'PY_CHECKPOINT' &&
import json
from pathlib import Path
import sys

cfg = json.loads(Path(sys.argv[1]).read_text())
state_and_images = {
    "observation.state": [16],
    **{f"observation.images.camera{i}": [3, 480, 640] for i in range(1, 4)},
}
actual = {key: value["shape"] for key, value in cfg["input_features"].items()}
if actual != state_and_images or cfg["output_features"]["action"]["shape"] != [16]:
    raise SystemExit(f"Unexpected checkpoint input/output features: {actual}")
PY_CHECKPOINT
(
  cd "$lab" || exit
  env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 "$lr/lerobot-rollout" \
    --policy.path="$checkpoint" --strategy.type=episodic --inference.type=sync \
    --robot.type=openarm_isaac --fps=30 --rename_map="$rename3" --task="$task" \
    --dataset.repo_id=local/rollout_pringles_r2r2r_sim --dataset.push_to_hub=false \
    --dataset.root="${dataset}_rollout_sim_$(date +%Y%m%d_%H%M%S)" \
    --dataset.single_task="$task" --dataset.fps=30 --dataset.num_episodes=3 \
    --dataset.episode_time_s=15 --dataset.reset_time_s=5 --display_data=true
)
```

完成模擬評估後，用實驗室既有的 `openarm_umeow` 30 Hz 流程做一條有人在場的實機驗證。CAN 和相機裝置的配置依實驗室 README，並先確認雙側夾爪校準與起始姿態。Rollout 沿用現有控制 guard。實機逐條記錄是否完成右手拾取、交給左手與穩定持罐，以及 guard、掉落或人工介入，另核對錄製是否達到 30 Hz。

```bash
(
  cd "$lab" || exit
  env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 "$lr/lerobot-rollout" \
    --policy.path="$checkpoint" --strategy.type=episodic --inference.type=sync \
    --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
    --robot.cameras="$cameras" --fps=30 --rename_map="$rename3" --task="$task" \
    --dataset.repo_id=local/rollout_pringles_r2r2r_real --dataset.push_to_hub=false \
    --dataset.root="${dataset}_rollout_real_$(date +%Y%m%d_%H%M%S)" \
    --dataset.single_task="$task" --dataset.fps=30 --dataset.num_episodes=1 \
    --dataset.episode_time_s=15 --dataset.reset_time_s=5 --display_data=true
)
```

### 回歸與後續效能紀錄

```bash
env PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 "$sim" -m unittest discover -s tests
```

三相機接線的回歸沿用原有 IK、抓姿、handover state machine、collision constraints 和兩階段 Quality Gate。驗收一條三相機 capture 時，將逐幀 joints、物體 pose、夾爪事件和同一條單相機回放比對，並以 30 Hz LeRobot 讀回和單步訓練查核 schema。

效能紀錄留作後續工作。歷史 XY／yaw 各需兩次 native replay，合計約 122–125 秒；planned 與 measured 密集驗收合計約 59–60 秒；單路 render 與讀回約 7 秒。單環境歷史吞吐約 19.3 條／小時。現階段這些數字用於估算執行時間。

---

## OpenArm: Video-Driven Bimanual Data Generation

This fork extends the upstream Real2Render2Real pipeline to OpenArm. Our current task is to generate demonstrations of a Pringles can handoff from a human video: **right-hand pickup -> left-hand reception -> placement**. Rendering uses the OpenArm head camera.

This section documents the interactive inspection workflow and earlier regression experiments. The runbook above covers the measured quality gate, dataset export and camera validation.

The detailed implementation plan, porting history, and validation evidence are in [OpenArm Port Plan](docs/openarm_port_plan.md).

### Pipeline

```text
Object scan + human demonstration video
  -> GARField / DiG reconstruction and RSRD object/hand tracking
  -> Object mesh, recorded object poses, reconstructed hand keypoints
  -> Per-hand contact estimation and video-ranked antipodal grasp candidates
  -> OpenArm grasp/initial-placement screening with dual-EE JaxMP IK
  -> Bimanual replay, head-camera rendering, and robot-state logging
  -> Data quality review before policy training
```

The reconstruction and tracking stages use the existing R2R2R pipeline. The OpenArm extension adds robot configuration, a head-camera scene, per-hand contact/grasp metadata, dual-arm replay, and process cleanup.

### Single-Arm and Bimanual Modes

| Mode | Video information used | Robot behavior |
|---|---|---|
| `right-pick` (default) | Object trajectory and saved `grasps.txt` | The robot's right arm follows the remaining object motion. The left arm does not participate. This mode does not read the human right-hand trajectory or stop at handoff. |
| `bimanual-track` | Object trajectory plus reconstructed hands and prepared contact/grasp metadata | Each robot arm follows the object during its inferred contact interval, with independent gripper commands and an overlap for handoff. |

In bimanual mode, hand keypoints estimate contact timing and rank grasp candidates. They are not copied directly into frame-by-frame robot wrist targets. During contact, each target is computed as:

```text
TCP target = recorded object pose x selected object-relative grasp
```

Approach and retreat now follow the official `CardboardLift` convention: apply an offset along each gripper's local TCP z-axis after its grasp transform. Each hand has its own video contact window; a released hand retreats relative to its recorded release pose. Relative object translation and rotation remain those of the tracked video, so horizontal motion in the source is retained. The bimanual mode uses all source frames and derives resampling from source FPS and simulation dt. The legacy single-arm mode retains its four-frame crop and interpolation factor of three.

### Experimental Bimanual Port and Regression Review (November 18, 2026)

The adapter uses the upstream [CardboardLift target composition](real2render2real/isaaclab_viser/yumi_simulators/yumi_cardboard_lift.py), two OpenArm TCPs in `[left, right]` order, and the existing JaxMP solver. Its setup/grasp clock is 13/80 steps, with local approach/grasp/retreat offsets -0.105/-0.005/-0.100 m. The source video's separate hand intervals and 67 post-clip retreat steps extend the upstream simultaneous-lift task.

**The earlier November 18 rollout failed task review.** Its TCP gate passed, but the user observed no satisfactory handoff and abnormal right-arm posture. Right joint 7 jumped approximately 108 degrees in one 60 Hz step. A target-formula parity test and correct binary gripper timing were insufficient to validate the task.

A fixed-input CPU comparison isolated two regressions: copying the cardboard task's absolute zero-yaw placement lost the existing OpenArm object alignment, and the grasp editor's arbitrary frame initialization was incorrectly treated as a robot wrist preference. The old alignment keeps the recorded motion inside the established workspace; the zero-yaw replacement moved the object outward to approximately X=0.54 m.

The corrective implementation restores the legacy OpenArm placement reference from the asset's saved `grasps.txt`. Bimanual placement augmentation is disabled by default; `--augment-placement` enables it explicitly. Video-ranked grasp centers and closing axes are retained, while their free roll is selected near each arm's actual URDF home orientation. No per-hand hardcoded roll, new object motion, or relaxed IK tolerance is introduced. Degenerate geometry proposals are rejected before screening, and the chosen left/right pair is verified with dual-EE IK.

Saved bimanual inspections go under `replay_checks_passed/`, with `task_success=null`, a review-required flag, actual selected poses, initial object placement, and `trajectory_audit.npz` containing targets, measured EEs, joints, object poses, phase counts, and gripper commands. They are not labeled task successes. Full collision avoidance remains unfinished. The earlier rejected evidence remains under `/tmp/openarm-cardboard-baseline-20261118-v5/`.

One corrected fixed-placement rollout reduced the maximum right-arm joint step from approximately 108 to 3.94 degrees without placement retries. Its full-scene geometry shows the intended right/overlap/left sequence, but sampled finger/can geometry still overlaps by approximately 1.8-6.1 mm and the head camera crops part of the transfer. It remains an unaccepted inspection, not evidence of reliable handoff completion. See the [recorded regression review](docs/openarm_port_plan.md#bimanual-baseline-regression-and-correction-on-2026-11-18) for measurements and artifacts.

### Setup and Local Assets

Use the `r2r2r` conda environment with **Isaac Sim 4.5 and this repository's IsaacLab 0.36.6**. Start with the [RTX 5080 installation guide](docs/install_rtx5080_conda.md) and [pipeline guide](docs/run_rtx5080_conda.md). A separate, newer IsaacLab installation is not interchangeable with this environment.

Run the following commands from the repository root. The example paths refer to the current local reconstruction. Restore the robot and scene assets before running on another machine; they are not all distributed with the tracked source files.

| Required local input | Current path |
|---|---|
| OpenArm URDF and meshes | `data/openarm_description/openarm_bimanual.urdf` and `data/openarm_description/meshes/` |
| Head-camera poses | `data/camera_poses/openarm_head_cam.h5` |
| Tracked video | `demonstrations/pick_up_pringle_10fps.mp4` |
| DiG configuration and scale | `outputs/pringles/dig/2026-10-30_181519/config.yml` and adjacent `dataparser_transforms.json` |
| Object trajectory and reconstructed hands | `outputs/pringles/track/keyframes.txt` |
| Object meshes, USD, and legacy grasps | `outputs/pringles/state_rigid_20261104_193955/` |

For a new video, complete reconstruction/tracking with saved hand information before preparing bimanual metadata. Changing the video alone does not regenerate its tracked motion.

### Prepare Bimanual Metadata

The current workspace already contains `outputs/pringles/bimanual/video_handoff.json`. If it matches the current track, skip this step. To create it for the first time:

```bash
conda activate r2r2r
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1 python scripts/openarm/prepare_bimanual_track.py \
  --track outputs/pringles/track/keyframes.txt \
  --dig-config outputs/pringles/dig/2026-10-30_181519/config.yml \
  --mesh outputs/pringles/state_rigid_20261104_193955/graspable_part_mesh.obj \
  --video demonstrations/pick_up_pringle_10fps.mp4 \
  --output outputs/pringles/bimanual/video_handoff.json
```

Preparation writes a separate JSON containing source hash, FPS, scale, inferred contact intervals, and per-hand grasp candidates. It leaves the original track, mesh, and `grasps.txt` untouched and refuses to overwrite an existing output. When regenerating, choose a new JSON filename and use it in the replay command. Use `--source-fps` if the tracking clip's FPS cannot be read from video metadata.

Contact inference is a local distance-based extension. Its defaults are 0.04 m to enter contact and 0.055 m to leave, exposed through `--contact-enter` and `--contact-leave`. Estimates can be wrong and require validation. For the current clip, the inferred zero-based intervals are right frames 3-38 and left frames 29-58; these are calculated results, not hardcoded task phases.

### Inspect One Bimanual Episode

```bash
conda activate r2r2r
PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES python scripts/openarm/run_openarm_pringles.py \
  --task bimanual-track \
  --bimanual-data outputs/pringles/bimanual/video_handoff.json \
  --num-envs 1 --seed 0 --max-episodes 1 --no-save
```

The Isaac Sim window opens and replay starts without a browser connection by default. Add `--headless` for browser-only viewing at `http://localhost:8080`; in that mode, connect to start or add `--auto-start`. Grasp/placement screening runs before replay and can take time. `--placement-attempts` sets the sampling budget when `--augment-placement` is enabled; the default reference inspection checks one fixed placement. Feasible environments replay; infeasible members hold their arms at home and their data is rejected. If the whole batch is infeasible, the run stops with an error.

The default desktop window uses a wide initial view of both arms. `--gui` remains an optional explicit alias for this mode. The window displays the Isaac scene meshes; Gaussian rendering remains in the browser pipeline. With `--max-episodes 1`, the application closes after one episode; omit that option to repeat until cancelled. Desktop GUI execution has not yet been visually verified.

To inspect the legacy right-arm behavior instead:

```bash
PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES python scripts/openarm/run_openarm_pringles.py \
  --task right-pick --num-envs 2 --max-episodes 1 --no-save
```

The legacy mode follows the object's remaining trajectory with one arm even when the source video contains a handoff. Its short release interval does not yet provide a complete release-and-retreat sequence before reset.

Useful runtime options:

- `--auto-start`: run without waiting for a browser client.
- `--no-save`: render/replay without starting data writers.
- `--output-dir <path>`: override the output folder.
- `--max-episodes N`: stop after N attempted episodes; use this to bound an inspection run.
- `--max-successes N`: stop after N accepted saved environments; it does not bound a no-save run.
- `--seed N`: reproduce rendering and optional placement augmentation for comparisons.
- `--augment-placement`: opt in to bimanual placement augmentation; the default uses the established reference placement.

One Ctrl+C requests cleanup. The supervisor escalates after a timeout; a second Ctrl+C forces the current simulation process group to stop. Forced interruption may leave the current episode incomplete. Previously completed output folders are retained.

### Output and Validation Status

Remove `--no-save` to save episodes. Default output roots are `output_data/openarm_pringles_pick/` and `output_data/openarm_pringles_bimanual_track/`. Saved episodes contain head-camera RGB images and `robot_data/robot_data.h5` with:

- `joint_angles`: 16 logged joints, comprising both arms and one finger joint per gripper.
- `ee_poses`: left XYZ/quaternion followed by right XYZ/quaternion, 14 values total, with quaternions in wxyz order.
- `gripper_binary_cmd`: commands ordered `[left, right]`.

Bimanual review outputs use `replay_checks_passed/` rather than `successes/` and include `replay_validation.json` plus `trajectory_audit.npz`. TCP checks are separate from task success; the latter is unvalidated until trajectory review.

**Status as of November 12, 2026:** the video-driven handoff generation path is connected. A saved two-environment test produced 633 frames per environment, with a maximum contact-period TCP position error of approximately 5.2 mm and rotation error of approximately 0.378 rad. Ten video-related regression checks and six launcher/process checks passed. Feasibility selection varies with sampled placements; another test found only one feasible environment after eight attempts.

The interactive replay folders contain inspection output. For measured Isaac collision and kinematic validation, use the accepted replay and batch entry points in the runbook above. These kinematic replays drive the object pose from the recorded trajectory. The deployment runbook includes a separate closed-loop handoff evaluation.

Current work focuses on:

1. Arm-arm, arm-object, and arm-table collision constraints or rejection throughout approach, handoff, and retreat.
2. More reliable contact, release, and placement/support detection.
3. Better grasp/placement selection and complete-trajectory feasibility checks.
4. Camera visibility filtering and rendering quality.
5. Validation across additional videos and tasks; current support covers two hands manipulating one tracked rigid object.

### Main Extension Files

| Production entry point | Purpose |
| --- | --- |
| [generate_pringles_batch.py](scripts/openarm/generate_pringles_batch.py) | Serial candidate generation, measured validation and export. |
| [capture_retimed.py](scripts/openarm/support_velocity/capture_retimed.py) | Replay retimed trajectories and capture RGB with synchronized state. |
| [mvp_validate.py](scripts/openarm/mvp_validate.py) | Validate dense kinematics, collisions and handoff timing. |
| [mvp_export_diagnostic.py](scripts/openarm/mvp_export_diagnostic.py) | Export the original 60 Hz episode and camera streams. |
| [calibrate_wrist_cameras.py](scripts/openarm/calibrate_wrist_cameras.py) | Fit and validate both wrist mounts with ChArUco. |
| [camera_calibration.py](scripts/openarm/camera_calibration.py) | Validate calibration provenance for capture, export and conversion. |
| [convert_to_lerobot.py](scripts/openarm/convert_to_lerobot.py) | Write and verify a Quest-compatible LeRobot v3 dataset. |

| File | Purpose |
|---|---|
| [run_openarm_pringles.py](scripts/openarm/run_openarm_pringles.py) | Select the mode, configure bounded runs, and supervise simulation startup/exit. |
| [prepare_bimanual_track.py](scripts/openarm/prepare_bimanual_track.py) | Prepare video-derived contact and grasp metadata without launching Isaac Sim. |
| [video_bimanual.py](real2render2real/isaaclab_viser/openarm_simulators/video_bimanual.py) | Hand-coordinate conversion, contact inference, grasp proposals, and per-hand timing. |
| [openarm_pringles_bimanual.py](real2render2real/isaaclab_viser/openarm_simulators/openarm_pringles_bimanual.py) | Dual-arm grasp screening, target generation, gripper control, and replay reports. |
| [cardboard_handoff.py](real2render2real/isaaclab_viser/openarm_simulators/cardboard_handoff.py) | CardboardLift target/offset conventions, independent handoff clocks, grasp geometry checks, and URDF reference roll selection. |
| [openarm_pringles_pick.py](real2render2real/isaaclab_viser/openarm_simulators/openarm_pringles_pick.py) | Legacy right-arm replay and shared rendering/replay machinery. |
| [process_lifecycle.py](scripts/openarm/process_lifecycle.py) | Bounded cancellation and cleanup of a simulation's process group. |
| [OpenArm Port Plan](docs/openarm_port_plan.md) | Detailed porting notes, evidence, commands, and remaining work. |
