#!/bin/bash
#SBATCH --job-name=bupst20_coco
#SBATCH --partition=A40devel          # <- CPU-only job; switch to a CPU partition if Bender has one
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/convert_%j.out
set -euo pipefail
module load Python/3.10.8-GCCcore-12.2.0-bare
source ${VENV:-$HOME/venvs/bupst20}/bin/activate
RAW=${RAW:-$HOME/datasets/BUPST20_raw}
cd "$SLURM_SUBMIT_DIR"
python scripts/convert_to_coco.py \
  --ann-tar "$RAW/bupst20_annotations.tar.gz" \
  --rgb-root "$RAW/BUPST20/rgb" \
  --splits "$RAW/train_valid_eval_splits.yaml" \
  --out-dir data/coco --train-stride 2
