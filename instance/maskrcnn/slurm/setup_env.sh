#!/bin/bash
# One-time: create venv with PyTorch + Detectron2 on Bender. Run INSIDE a GPU job / interactive GPU session
# (Detectron2 compiles CUDA ops), e.g.:  srun --partition=A40devel --gres=gpu:1 --time=01:00:00 --pty bash
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
module load CUDA/12.1.1 2>/dev/null || echo "check 'module avail CUDA' and load a 12.x module"

VENV=${VENV:-$HOME/venvs/bupst20}
python -m venv "$VENV" && source "$VENV/bin/activate"
pip install --upgrade pip wheel
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install pycocotools opencv-python-headless pyyaml pillow tifffile ninja
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
python -c "import torch, detectron2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'd2', detectron2.__version__)"
