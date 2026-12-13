#!/bin/bash
# Pipeline test on the synthetic dataset (~5-10 min). Run this FIRST - no real data needed.
#   sbatch slurm/smoke_test.slurm
#SBATCH --job-name=yolo_smoke
#SBATCH --partition=A40devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.out
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
source ${VENV:-$HOME/venvs/yolo11}/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/make_dummy_dataset.py --n-train 200 --n-val 40 --n-test 40
python scripts/coco_to_yolo.py --dataset dummy
python predict_visualize.py --dataset dummy --gt-only --split test --n 3
python train_yolo.py --dataset dummy --model yolo11n-seg.pt --epochs 30 --imgsz 416 --batch 16 --workers 4
python evaluate_yolo.py --run output/dummy_yolo11n-seg_seed0
python predict_visualize.py --run output/dummy_yolo11n-seg_seed0 --n 5
echo "SMOKE TEST OK - see output/dummy_yolo11n-seg_seed0/final_eval_test/summary.txt and vis_test/"
