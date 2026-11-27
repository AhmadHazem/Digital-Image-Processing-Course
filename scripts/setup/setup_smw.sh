#!/bin/bash
# Path B1 setup (instruction.md Phase 2) for an sm_89 GPU on Ubuntu 26.04.
# Differences from instruction.md: gcc/g++ 12 come from conda-forge (CUDA 12.1 nvcc rejects gcc > 12, Ubuntu 26.04 has
# only gcc 15), and only conda-forge + nvidia channels are used (no Anaconda "defaults", no ToS prompt).
# Run: bash scripts/setup/setup_smw.sh 2>&1 | tee logs/setup_smw.log
set -euo pipefail
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh

# 1. Empty env with Python 3.10 (conda-forge only).
conda create -y -n smw --override-channels -c conda-forge python=3.10
conda activate smw

# 2. CUDA 12.1 toolkit pieces needed to compile (nvcc, runtime headers, libraries).
conda install -y --override-channels -c nvidia/label/cuda-12.1.1 \
      cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
# 3. Host C/C++ compiler 12 (the newest gcc nvcc 12.1 accepts), installed as plain `gcc`/`g++` in the env.
conda install -y --override-channels -c conda-forge gcc=12 gxx=12

# 4. CUDA_HOME points torch's extension builder at the env's CUDA.
conda env config vars set -n smw CUDA_HOME="$CONDA_PREFIX"
conda deactivate; conda activate smw
echo "CUDA_HOME=$CUDA_HOME"; which gcc g++ nvcc; gcc --version | head -1; nvcc --version | tail -2

# 5. PyTorch 2.4.1 built for CUDA 12.1 (~2.5 GB).
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# 6. Other packages, same versions as eamamba where they exist for Python 3.10.
pip install numpy==1.24.3 timm==1.0.16 einops==0.8.0 opencv-python==4.10.0.84 scipy==1.13.1 PyYAML==6.0.3 \
            tqdm==4.70.1 tensorboardX==2.6.5 tensorboard==2.17.1 mlflow==3.1.4 fvcore==0.1.5.post20221221 \
            transformers==4.45.2 packaging==25.0 ninja==1.13.2
python -c "import torch, numpy; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), 'numpy', numpy.__version__)"

# 7. mamba_ssm 2.2.2 from source. Old 3060 build dir is removed first. MAX_JOBS=6 keeps parallel nvcc within 11 GB RAM.
rm -rf mamba/build mamba/*.egg-info
export MAX_JOBS=6
time MAMBA_FORCE_BUILD=TRUE pip install --no-build-isolation -v ./mamba

# 8. Save the exact env record.
conda env export -n smw > env/smw_conda_export.yml
conda list -n smw --explicit > env/smw_conda_explicit.txt
pip freeze > env/smw_pip_freeze.txt

# 9. V1.
PYTHONPATH=2025-CVPR-MaIR python scripts/checks/check_env.py
echo "SETUP_SMW_DONE"
