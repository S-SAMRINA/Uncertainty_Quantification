# Per-pepper uncertainty on Mask R-CNN

Instance-level UQ for the BUP20 sweet-pepper Mask R-CNN (ResNet-50 FPN, detectron2). Every predicted pepper gets a confidence; a pepper counts as correct when its class matches and its mask IoU with a ground-truth pepper is ≥ 0.5.

| File | What it does |
|---|---|
| `scripts/export_coco_splits.py` | BUP20 → COCO JSON splits in `data/` |
| `register_dataset.py`, `train.py` | register the splits in detectron2, train Mask R-CNN |
| `uq_methods/extract_instance_confidence.py` | score, class and match (correct / wrong) per predicted pepper |
| `uq_methods/calibration_metrics.py`, `run_calibration_analysis.py` | ECE, ACE, reliability diagram, confidence histogram |
| `uq_methods/temperature_scaling.py` | fit one temperature T on the scores |
| `uq_methods/selective_prediction.py` | risk–coverage curve and AURC |
| `uq_methods/tta.py` | test-time augmentation per pepper |
| `uq_methods/mc_dropout.py` | MC Dropout per pepper |
| `uq_methods/distribution_shift_evaluation.py`, `plot_*.py` | shift curve, per-class and spatial uncertainty plots |

## Results (2,632 predicted peppers, test set)

| Method | Result |
|---|---|
| Temperature scaling | T = 1.71 · ECE 0.191 → 0.157 |
| Selective prediction | 10 % coverage → 96.6 % correct · all → 53.2 % · AURC 0.200 |

Raw numbers: `output/temperature_scaling_results.json`, `output/selective_prediction_results.json`.

## Run
Run from this folder with `PYTHONPATH=.`. Put the COCO splits in `data/` and the BUP20 images in `data/bup_20/`; trained weights go to `output/model_final.pth` (not in the repo).
