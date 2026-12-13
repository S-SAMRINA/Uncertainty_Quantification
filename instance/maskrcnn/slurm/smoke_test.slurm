#!/bin/bash
# Pipeline test on the synthetic dataset (~10 min). Run this FIRST, before any real data.
#   sbatch slurm/smoke_test.slurm
#SBATCH --job-name=maskrcnn_smoke
#SBATCH --partition=A40devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.out
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
source ${VENV:-$HOME/venvs/bupst20}/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/make_dummy_dataset.py --n-train 200 --n-val 40 --n-test 40
python scripts/visualize_gt.py --dataset dummy --split test --n 3
python train_maskrcnn.py --dataset dummy --output output/smoke --iters 1500 --eval-period 500 --ckpt-period 500 --workers 4
python evaluate_maskrcnn.py --output output/smoke
python predict_visualize.py --output output/smoke --n 5
echo "SMOKE TEST OK - look at output/smoke/final_eval_test/summary.txt and output/smoke/vis_test/"
