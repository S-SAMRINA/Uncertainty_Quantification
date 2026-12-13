#!/bin/bash
# Train + evaluate on any dataset from configs/datasets.yaml.
#   DATASET=bupst20 sbatch slurm/train.slurm
#   DATASET=bupst20 SEED=1 sbatch slurm/train.slurm      # extra seed = deep-ensemble member
# Hit the 4 h limit? Submit the same command again - it resumes from the last checkpoint.
#SBATCH --job-name=maskrcnn_train
#SBATCH --partition=A100short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_%j.out
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
source ${VENV:-$HOME/venvs/bupst20}/bin/activate
cd "$SLURM_SUBMIT_DIR"
DATASET=${DATASET:?set DATASET, e.g. DATASET=bupst20 sbatch slurm/train.slurm}
SEED=${SEED:-0}
OUT=output/${DATASET}_seed${SEED}
RESUME=""; [ -f "$OUT/last_checkpoint" ] && RESUME="--resume"
python train_maskrcnn.py --dataset "$DATASET" --seed "$SEED" --output "$OUT" $RESUME
python evaluate_maskrcnn.py --output "$OUT"
python predict_visualize.py --output "$OUT" --n 10
