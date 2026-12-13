#!/usr/bin/env python3
"""Sanity check of a dataset BEFORE training: draw GT masks on a few images -> PNGs.
  python scripts/visualize_gt.py --dataset bupst20 --split test --n 6
-> output/gt_check/<dataset>_<split>/*.png
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402
from detectron2.data.detection_utils import read_image  # noqa: E402
from detectron2.utils.visualizer import Visualizer  # noqa: E402

from register_dataset import DEFAULT_CONFIG, register  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--dataset-config", default=DEFAULT_CONFIG)
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--out", default="output/gt_check")
a = ap.parse_args()

ds = register(a.dataset, a.dataset_config)
name = ds[a.split]
out = os.path.join(a.out, name)
os.makedirs(out, exist_ok=True)
data, meta = DatasetCatalog.get(name), MetadataCatalog.get(name)
n_inst = sum(len(d["annotations"]) for d in data)
print(f"{name}: {len(data)} images, {n_inst} instances, classes={ds['classes']}")
for d in random.Random(0).sample(data, min(a.n, len(data))):
    img = read_image(d["file_name"], format="RGB")
    print(" ", os.path.basename(d["file_name"]), img.shape, img.dtype, len(d["annotations"]), "instances")
    vis = Visualizer(img, meta).draw_dataset_dict(d).get_image()
    base = os.path.splitext(os.path.basename(d["file_name"]))[0]
    cv2.imwrite(os.path.join(out, base + ".png"), vis[:, :, ::-1])
print("->", out)
