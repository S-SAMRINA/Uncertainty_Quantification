#!/bin/bash
#SBATCH --job-name=bupst20_dl
#SBATCH --partition=A40devel          # <- any partition is fine; no GPU needed (check `sinfo` for a CPU one)
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --output=logs/download_%j.out
set -euo pipefail
RAW=${RAW:-$HOME/datasets/BUPST20_raw}   # <- put on a filesystem with ~110 GB free
cd "$SLURM_SUBMIT_DIR"
bash scripts/download_bupst20.sh "$RAW"
cd "$RAW" && cat bupst20_rgb.tar.gz.a* | tar -xzf - && rm bupst20_rgb.tar.gz.a*
tar -xzf bupst20_odometry.tar.gz
ls BUPST20/rgb | wc -l   # expect 275 sequence folders
