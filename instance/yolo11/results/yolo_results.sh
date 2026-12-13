#!/bin/bash
#SBATCH --job-name=yolo_results
#SBATCH --partition=A40devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

cd ~/projects/yolo11_baseline
source ~/venvs/yolo/bin/activate

python scripts/yolo_results.py \
  --weights runs/segment/runs/bup20_y11s/weights/best.pt \
  --data data/yolo/bup20/data.yaml \
  --split test --imgsz 1024 --conf 0.25 \
  --out final_results_yolo_baseline \
  --job-script jobs/yolo_results.sh
