#!/bin/bash
# Train + evaluate + figures, any dataset from configs/datasets.yaml.
#   DATASET=bupst20 sbatch slurm/train.slurm                              # yolo11s-seg (default)
#   DATASET=bupst20 MODEL=yolo11m-seg.pt sbatch slurm/train.slurm         # final baseline
#   DATASET=bupst20 SEED=1 sbatch slurm/train.slurm                       # another seed
# Hit the time limit? Submit the SAME command again - it resumes from last.pt.
#SBATCH --job-name=yolo_train
#SBATCH --partition=A100short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_%j.out
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
source ${VENV:-$HOME/venvs/yolo11}/bin/activate
cd "$SLURM_SUBMIT_DIR"
DATASET=${DATASET:?set DATASET, e.g. DATASET=bupst20 sbatch slurm/train.slurm}
MODEL=${MODEL:-yolo11s-seg.pt}
SEED=${SEED:-0}
IMGSZ=${IMGSZ:-1024}
EPOCHS=${EPOCHS:-100}
RUN=output/${DATASET}_${MODEL%.pt}_seed${SEED}

if [ -f "$RUN/weights/last.pt" ] && [ ! -f "$RUN/weights/.done" ]; then
  python train_yolo.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" --resume || true
else
  python train_yolo.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" --imgsz "$IMGSZ" --epochs "$EPOCHS"
fi
touch "$RUN/weights/.done"
python evaluate_yolo.py --run "$RUN"
python predict_visualize.py --run "$RUN" --n 10
echo "DONE -> $RUN/final_eval_test/summary.txt"
