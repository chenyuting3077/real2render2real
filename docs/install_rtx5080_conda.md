# Installation (RTX 5080 + conda)

This setup uses an RTX 5080 (`sm_120`), driver 590.48, Ubuntu 22.04, and Miniforge at `~/miniforge3`. Install everything in the `r2r2r` conda environment and leave the system CUDA installation in place.

## data generation

```bash
conda create -y -n r2r2r python=3.10 && conda activate r2r2r
conda install -y pip
export PYTHONNOUSERSITE=1 OMNI_KIT_ACCEPT_EULA=YES

cd ~/real2render2real && git submodule update --init --recursive
pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com
cd dependencies/IsaacLab && ./isaaclab.sh --install none
cd ../rsrd/dependencies && pip install -e jaxmp -e jaxls
cd ../.. && pip install -e trajgen viser 'viser[examples]' 'jax[cuda12]==0.5.3'
cd .. && pip install -e . mujoco==3.3.1
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128

P=$(ls -d $CONDA_PREFIX/lib/python3.10/site-packages/isaacsim/extscache/omni.kit.pip_archive-*/pip_prebundle)
mv $P/websockets $P/websockets.disabled_for_viser
```

## real-to-sim

```bash
conda install -y -c nvidia/label/cuda-12.8.1 cuda-toolkit
conda env config vars set CPATH=$CONDA_PREFIX/targets/x86_64-linux/include TORCH_CUDA_ARCH_LIST=12.0
conda deactivate && conda activate r2r2r
export PYTHONNOUSERSITE=1 CUDA_HOME=$CONDA_PREFIX TCNN_CUDA_ARCHITECTURES=120 MAX_JOBS=8

pip install "setuptools<81" wheel ninja
pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
pip install gsplat==1.4.0
cd ~/real2render2real/dependencies/rsrd && pip install -e .
pip install nerfstudio==1.1.5
pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12==24.10.* cuml-cu12==24.10.*
cd dependencies && pip install -e dig -e garfield -e hamer_helper
pip install torchtyping==0.1.5 && pip install typeguard==4.4.4 warp-lang
pip install --no-build-isolation git+https://github.com/mattloper/chumpy
pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2
cd hamer && pip install --no-build-isolation -e .[all]
pip install --no-build-isolation -e third-party/ViTPose
bash fetch_demo_data.sh

pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install 'jax[cuda12]==0.5.3' numpy==1.26.4 "cupy-cuda12x<14" "fast_simplification<0.2" viser==1.1.1
pip install --no-deps --target $HOME/viser027 viser==0.2.7 websockets==13.1
```

Download `mano_v1_2.zip` from [MANO](https://mano.is.tue.mpg.de) and place `models/MANO_RIGHT.pkl` in `dependencies/rsrd/dependencies/hamer/_DATA/data/mano/`.

## SuGaR

```bash
export PYTHONNOUSERSITE=1 CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1 MAX_JOBS=6
cd ~/real2render2real/dependencies/SuGaR/gaussian_splatting/submodules
pip install --no-build-isolation ./simple-knn -e diff-gaussian-rasterization
cd ../.. && git clone https://github.com/NVlabs/nvdiffrast && pip install --no-build-isolation ./nvdiffrast
pip install open3d==0.17.0 pymcubes==0.1.4 plyfile pyquaternion
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install numpy==1.26.4 viser==1.1.1
```

## Submodule changes

The patches are in `patches/`. Apply each patch in its submodule with `git apply`, for example `git -C dependencies/SuGaR apply ../../patches/SuGaR.patch`.

| File | Change |
|---|---|
| `rsrd/dependencies/dig/dig/twodgs.py:48` | Set `TORCH_CUDA_ARCH_LIST` to `"12.0"`. |
| `rsrd/dependencies/hamer_helper/src/hamer_helper/_hamer_helper.py` | Follow the README's Common Issues instructions for `vitpose_model`. Run the ViTDet hand detector in FP16 (`.half()` for the weights and `autocast`) to prevent out-of-memory errors in `run_tracker.py --save-hand` on 16 GB GPUs. |
| `rsrd/rsrd/robot/graspable_obj.py:315` | `simplify_quadric_decimation(face_count=150)` |
| Both `glob` calls in `rsrd/rsrd/extras/grasp_helper.py` | Exclude `graspable_part_mesh*`. |
| `rsrd/data` | `ln -s ../../data dependencies/rsrd/data` |
| `SuGaR/.../diff-gaussian-rasterization/CMakeLists.txt:33` | `CUDA_ARCHITECTURES "120"` |
| `SuGaR/.../diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h` | Add `#include <cstdint>`. |
| `SuGaR/.../simple-knn/simple_knn.cu` | Add `#include <cfloat>`. |

## Data

```bash
pip install gdown
gdown 1JA_8RcskQcFQKfjou4Sg9YzN8kDgsoeC -O data.zip
gdown 1r8nYx3WHf_6axkZAGn1RJJS6JmAKe6Jr -O outputs.zip
unzip -q data.zip && unzip -q outputs.zip && rm data.zip outputs.zip
```

The extracted `outputs/` directory is about 51 GB. Known problems are tracked in [GitHub Issues](https://github.com/chenyuting3077/real2render2real/issues).
