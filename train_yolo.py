#!/usr/bin/env python3
"""
Train a YOLO11 instance-segmentation baseline on any dataset in configs/datasets.yaml.

  python train_yolo.py --dataset dummy --model yolo11n-seg.pt --epochs 3 --imgsz 416 --device cpu
  python train_yolo.py --dataset bupst20 --model yolo11s-seg.pt              # development model
  python train_yolo.py --dataset bupst20 --model yolo11m-seg.pt              # final baseline
  python train_yolo.py --dataset bupst20 --seed 1                            # extra seed = ensemble member later
  python train_yolo.py --dataset bupst20 --resume                            # continue a stopped run

Model sizes: n(ano) < s(mall) < m(edium) < l(arge) < x. "-seg" = segmentation version.
The .pt is COCO-pretrained and downloaded automatically on first use.

Output: output/<dataset>_<model>_seed<N>/
    weights/best.pt, weights/last.pt     best = highest val mask mAP50-95 (Ultralytics fitness)
    results.csv, results.png             training curves
    args.yaml                            every training setting (reproducibility)
    run_info.json                        dataset / model / seed / versions
"""
import argparse
import json
import os
import platform

import torch
import ultralytics
from ultralytics import YOLO

from common import ROOT, data_yaml


def run_dir(dataset, model, seed):
    return os.path.join(ROOT, "output", f"{dataset}_{os.path.splitext(os.path.basename(model))[0]}_seed{seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024, help="peppers are small: 1024 keeps detail (640 = YOLO default)")
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-fit GPU memory")
    ap.add_argument("--patience", type=int, default=30, help="early stop after N epochs without val improvement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' = first GPU, 'cpu' for testing")
    ap.add_argument("--resume", action="store_true")
    a, extra = ap.parse_known_args()   # extra: any Ultralytics arg, e.g. lr0=0.005 mosaic=0.5

    out = run_dir(a.dataset, a.model, a.seed)
    last = os.path.join(out, "weights", "last.pt")
    if a.resume:
        if not os.path.exists(last):
            raise FileNotFoundError(f"nothing to resume: {last}")
        YOLO(last).train(resume=True)
        return

    overrides = dict(kv.split("=", 1) for kv in extra)
    for k, v in overrides.items():     # turn "0.5" -> 0.5, "True" -> True
        try:
            overrides[k] = json.loads(v.lower() if v in ("True", "False") else v)
        except ValueError:
            pass

    os.makedirs(out, exist_ok=True)
    json.dump({"dataset": a.dataset, "model": a.model, "seed": a.seed, "imgsz": a.imgsz,
               "data_yaml": data_yaml(a.dataset), "overrides": overrides,
               "ultralytics": ultralytics.__version__, "torch": torch.__version__,
               "python": platform.python_version(),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
              open(os.path.join(out, "run_info.json"), "w"), indent=2)

    model = YOLO(a.model)
    model.train(
        data=data_yaml(a.dataset), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        patience=a.patience, seed=a.seed, deterministic=True, workers=a.workers, device=a.device,
        project=os.path.dirname(out), name=os.path.basename(out), exist_ok=True,
        plots=True, amp=a.device != "cpu", **overrides,
    )
    print(f"TRAINING DONE -> {out}/weights/best.pt")


if __name__ == "__main__":
    main()
