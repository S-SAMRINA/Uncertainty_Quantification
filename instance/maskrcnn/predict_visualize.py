#!/usr/bin/env python3
"""
Side-by-side figures (ground truth | prediction) for a few images of a split.

  python predict_visualize.py --output output/bupst20_seed0 --n 10
-> <output>/vis_<split>/*.png
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import ColorMode, Visualizer

from evaluate_maskrcnn import pick_weights
from register_dataset import register


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--score", type=float, default=0.5, help="only draw predictions above this score")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    run = json.load(open(os.path.join(args.output, "run_info.json")))
    ds = register(run["dataset"], run["dataset_config"])
    name = ds[args.split]

    cfg = get_cfg()
    cfg.merge_from_file(os.path.join(args.output, "config.yaml"))
    cfg.MODEL.WEIGHTS = args.weights or pick_weights(args.output)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score
    if args.device:
        cfg.MODEL.DEVICE = args.device
    predictor = DefaultPredictor(cfg)  # expects BGR input

    data, meta = DatasetCatalog.get(name), MetadataCatalog.get(name)
    out_dir = os.path.join(args.output, f"vis_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    for d in random.Random(0).sample(data, min(args.n, len(data))):
        rgb = read_image(d["file_name"], format="RGB")
        inst = predictor(rgb[:, :, ::-1].copy())["instances"].to("cpu")
        gt = Visualizer(rgb, meta, instance_mode=ColorMode.SEGMENTATION).draw_dataset_dict(d).get_image()
        pr = Visualizer(rgb, meta, instance_mode=ColorMode.SEGMENTATION).draw_instance_predictions(inst).get_image()
        h = gt.shape[0]
        pad = np.full((40, gt.shape[1] * 2, 3), 255, np.uint8)
        cv2.putText(pad, f"ground truth ({len(d['annotations'])})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(pad, f"prediction ({len(inst)}, score>{args.score})", (gt.shape[1] + 10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        fig = np.vstack([pad, np.hstack([gt, pr])])
        base = os.path.splitext(os.path.basename(d["file_name"]))[0]
        cv2.imwrite(os.path.join(out_dir, f"{base}.png"), fig[:, :, ::-1])
    print(f"wrote {min(args.n, len(data))} figures to {out_dir}")


if __name__ == "__main__":
    main()
