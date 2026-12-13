#!/usr/bin/env python3
"""
COCO evaluation (mask AP, box AP, per-class AP) of a trained run on the dataset's TEST split.
The dataset is read from <output>/run_info.json, written by train_maskrcnn.py.

  python evaluate_maskrcnn.py --output output/bupst20_seed0
  python evaluate_maskrcnn.py --output output/bupst20_seed0 --split val --weights output/bupst20_seed0/model_best.pth

Writes <output>/final_eval_<split>/:
  metrics.json                 all COCO numbers (Detectron2 format)
  summary.txt                  short readable table
  instances_predictions.pth    raw predictions (reused later by the UQ methods)
"""
import argparse
import json
import os

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

from register_dataset import register


def pick_weights(out):
    for f in ("model_best.pth", "model_final.pth"):
        if os.path.exists(os.path.join(out, f)):
            return os.path.join(out, f)
    raise FileNotFoundError(f"no model_best.pth / model_final.pth in {out}")


def summary_table(results, classes):
    lines = [f"{'':14s}{'mask (segm)':>12s}{'box (bbox)':>12s}"]
    for key in ("AP", "AP50", "AP75", "APs", "APm", "APl"):
        lines.append(f"{key:14s}{results['segm'].get(key, float('nan')):12.2f}{results['bbox'].get(key, float('nan')):12.2f}")
    lines.append("per class AP:")
    for c in classes:
        lines.append(f"  {c:12s}{results['segm'].get('AP-' + c, float('nan')):12.2f}{results['bbox'].get('AP-' + c, float('nan')):12.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="training output dir (has config.yaml + run_info.json)")
    ap.add_argument("--weights", default=None, help="default: model_best.pth, else model_final.pth")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--device", default=None, help="e.g. cpu (default: from config)")
    args = ap.parse_args()

    run = json.load(open(os.path.join(args.output, "run_info.json")))
    ds = register(run["dataset"], run["dataset_config"])

    cfg = get_cfg()
    cfg.merge_from_file(os.path.join(args.output, "config.yaml"))
    cfg.MODEL.WEIGHTS = args.weights or pick_weights(args.output)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05      # COCO-standard low threshold for AP
    if args.device:
        cfg.MODEL.DEVICE = args.device

    model = DefaultTrainer.build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    out_dir = os.path.join(args.output, f"final_eval_{args.split}")
    evaluator = COCOEvaluator(ds[args.split], output_dir=out_dir)
    results = inference_on_dataset(model, build_detection_test_loader(cfg, ds[args.split]), evaluator)

    os.makedirs(out_dir, exist_ok=True)
    results = {k: dict(v) for k, v in results.items()}
    results["weights"] = cfg.MODEL.WEIGHTS
    json.dump(results, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    table = summary_table(results, ds["classes"])
    open(os.path.join(out_dir, "summary.txt"), "w").write(f"{run['dataset']} / {args.split}\n{table}\n")
    print(table)


if __name__ == "__main__":
    main()
