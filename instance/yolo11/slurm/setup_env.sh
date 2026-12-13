#!/bin/bash
# One-time: create a venv with PyTorch + Ultralytics (YOLO11) on Bender.
#   bash slurm/setup_env.sh            (login node is fine - nothing is compiled)
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare     # check `module avail Python` if this name differs

VENV=${VENV:-$HOME/venvs/yolo11}
python -m venv "$VENV" && source "$VENV/bin/activate"
pip install --upgrade pip wheel
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install "ultralytics==8.3.*" pycocotools opencv-python-headless pyyaml tifffile
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"
echo "venv ready: $VENV"
