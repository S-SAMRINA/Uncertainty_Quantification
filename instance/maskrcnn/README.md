# Mask R-CNN instance segmentation baseline (P08 UQ project, WS 26/27)

Detectron2 **Mask R-CNN R50-FPN**, COCO-pretrained. **Dataset-agnostic**: the dataset is
picked by name from `configs/datasets.yaml`, so the model code does not change when the
dataset is decided. Any dataset works once it is in COCO instance-segmentation format.

## Quick start on Bender
```bash
# copy this folder to Bender, e.g. $HOME/projects/maskrcnn_baseline, then:
cd ~/projects/maskrcnn_baseline && mkdir -p logs

# 1. environment (once, inside a GPU session - Detectron2 compiles CUDA code)
srun --partition=A40devel --gres=gpu:1 --time=01:00:00 --pty bash slurm/setup_env.sh

# 2. pipeline test on a synthetic dataset (~10 min). No real data needed.
sbatch slurm/smoke_test.slurm
#    -> logs/smoke_<jobid>.out ends with "SMOKE TEST OK"
#    -> output/smoke/final_eval_test/summary.txt, output/smoke/vis_test/*.png

# 3. once the real dataset is chosen and converted to COCO (see below):
python scripts/visualize_gt.py --dataset bupst20 --split test --n 6   # check the labels look right
DATASET=bupst20 sbatch slurm/train.slurm                              # train + evaluate + figures
```

## Adding / switching dataset
1. Convert it to COCO JSON (one file per split: train / val / test).
2. Add an entry to `configs/datasets.yaml` (classes, image folder, the 3 JSON paths).
3. `DATASET=<name> sbatch slurm/train.slurm`. The number of classes is taken from the config.

Already prepared:
| name | what | converter |
|---|---|---|
| `dummy` | synthetic "peppers", only for testing | `scripts/make_dummy_dataset.py` |
| `bupst20` | BUP-ST20, doi:10.60507/FK2/NUMVO1 | `scripts/download_bupst20.sh` + `scripts/convert_to_coco.py` (`slurm/download.slurm`, `slurm/convert.slurm`) |

### BUP-ST20 notes (if chosen)
16,240 RGB-D frames, 275 sequences. train 100–226 / valid 300–371 have **weak** (auto) labels;
eval 400–475 (3,810 frames) is **hand-labelled**, so this is the `test` split to report.
Download ~27 GB, RGB unpacked ~75 GB; annotations are read straight from the `.tar.gz`
(never unpacked, 150 GB). Need ~110 GB free during download. Steps:
`sbatch slurm/download.slurm` → `python scripts/convert_to_coco.py --ann-tar $RAW/bupst20_annotations.tar.gz --inspect 3`
→ `sbatch slurm/convert.slurm`.

## Outputs of a run (`output/<dataset>_seed<N>/`)
- `model_best.pth` (best val mask AP), `model_final.pth`, `config.yaml`, `run_info.json`, `metrics.json` (training curves)
- `final_eval_test/summary.txt` — mask AP / box AP / AP50 / AP75 / per-class AP on the test split
- `final_eval_test/instances_predictions.pth` — raw predictions, reused by the UQ methods later
- `vis_test/*.png` — ground truth | prediction side by side

## Training defaults
batch 4, LR 0.005 (linear scaling of 0.02 @ 16), 20k iters, LR drops at 70 % / 90 %, warm-up 1k,
AMP on, validate + checkpoint every 2k iters. Override anything:
`python train_maskrcnn.py --dataset X --output Y --iters 30000 INPUT.MIN_SIZE_TRAIN "(640,720,800)"`.
Extra seeds (`SEED=1,2,…`) give deep-ensemble members later.

## Files
- `configs/datasets.yaml` — dataset registry
- `register_dataset.py` — registers a dataset's train/val/test with Detectron2
- `train_maskrcnn.py`, `evaluate_maskrcnn.py`, `predict_visualize.py`
- `scripts/` — `make_dummy_dataset.py`, `visualize_gt.py`, BUP-ST20 download + COCO converter
- `slurm/` — `setup_env.sh`, `smoke_test.slurm`, `train.slurm`, `download.slurm`, `convert.slurm`
  (partitions / venv path / `$HOME` paths: check against your account)
