# YOLO11 instance-segmentation baseline (P08 UQ project, WS 26/27)

Ultralytics **YOLO11-seg**, COCO-pretrained. **Dataset-agnostic**: any dataset works once it is
in COCO instance-segmentation format. The model code does not change when the dataset is decided.

Model names: `yolo11<size>-seg.pt`, size = **n**ano < **s**mall < **m**edium < **l**arge < **x**.
Plan: `yolo11s-seg` for development / many runs, `yolo11m-seg` for the final baseline numbers.

## Pipeline
```
your dataset ──(converter)──> COCO JSON ──scripts/coco_to_yolo.py──> YOLO labels + data.yaml
      ──train_yolo.py──> weights ──evaluate_yolo.py──> mAP tables ──predict_visualize.py──> figures
```

## Quick start on Bender
```bash
# copy this folder to Bender (copy_yolo_to_bender.bat on Windows), then:
cd ~/projects/yolo11_baseline && mkdir -p logs

# 1. environment (once, ~5 min)
bash slurm/setup_env.sh

# 2. pipeline test on synthetic data - no real dataset needed
sbatch slurm/smoke_test.slurm
#    -> logs/smoke_<jobid>.out ends with "SMOKE TEST OK"
```

## When the real dataset arrives
1. Get it into **COCO instance-segmentation JSON**, one file per split (train / val / test).
   - BUP-ST20: already done by `scripts/download_bupst20.sh` + `scripts/convert_to_coco.py` (`slurm/download.slurm`).
   - Other dataset: write a small converter, or use the dataset's own COCO files if it has them.
2. Add an entry to `configs/datasets.yaml` (class names + 3 JSON paths). Copy the template at the bottom.
3. Convert + check the labels:
   ```bash
   python scripts/coco_to_yolo.py --dataset <name>
   python predict_visualize.py --dataset <name> --gt-only --n 6     # look at output/gt_check_<name>/
   ```
4. Train + evaluate + figures:
   ```bash
   DATASET=<name> sbatch slurm/train.slurm                          # yolo11s-seg
   DATASET=<name> MODEL=yolo11m-seg.pt sbatch slurm/train.slurm     # final baseline
   ```

## Outputs of a run (`output/<dataset>_<model>_seed<N>/`)
- `weights/best.pt` (best val mask mAP), `weights/last.pt`
- `results.csv`, `results.png` - training curves; `args.yaml` + `run_info.json` - all settings & versions
- `final_eval_test/summary.txt` - **mask & box: precision, recall, mAP50, mAP75, mAP50-95, per-class mAP**
- `final_eval_test/metrics.json`, `predictions.json` (COCO format - reused by the UQ methods later)
- `vis_test/*.png` - RGB | ground truth | prediction

## Training defaults (change on the command line)
100 epochs, early stop after 30 without improvement, imgsz 1024 (small peppers), batch 16, seed 0,
deterministic, AMP, Ultralytics default augmentation + SGD/AdamW auto. Any Ultralytics setting can be
appended: `python train_yolo.py --dataset X lr0=0.005 mosaic=0.5`.
Reproducible: same seed + same data = same result. Other seeds (`SEED=1,2,...`) = deep-ensemble members later.

## Files
| file | what |
|---|---|
| `configs/datasets.yaml` | dataset registry |
| `common.py` | registry + path helpers |
| `scripts/coco_to_yolo.py` | COCO (RLE or polygon) -> YOLO polygon labels, images symlinked |
| `train_yolo.py` / `evaluate_yolo.py` / `predict_visualize.py` | train / test metrics / figures |
| `scripts/make_dummy_dataset.py` | synthetic "pepper" dataset for testing |
| `scripts/download_bupst20.sh`, `scripts/convert_to_coco.py` | BUP-ST20 download + COCO conversion (if chosen) |
| `slurm/` | `setup_env.sh`, `smoke_test.slurm`, `train.slurm`, `download.slurm` |

Check partitions / venv path / `$HOME` paths in `slurm/` against your account.
