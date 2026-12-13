#!/usr/bin/env python3
"""
Make a tiny synthetic COCO instance-segmentation dataset ("fake peppers": coloured
ellipses on a leafy-green noisy background, 5 classes) so the whole pipeline can be
tested before the real dataset is decided/downloaded.

  python scripts/make_dummy_dataset.py                    # -> data/dummy/ (60/20/20 images)
  python scripts/make_dummy_dataset.py --n-train 200      # bigger

Numbers from this dataset mean nothing; it only proves train -> eval -> visualise runs.
"""
import argparse
import json
import os

import cv2
import numpy as np
from pycocotools import mask as mask_utils

CLASSES = ["red", "yellow", "green", "mixed_red", "mixed_yellow"]
# RGB colours: plain classes, and "mixed" = two colours split across the ellipse
COLORS = {"red": [(200, 30, 30)], "yellow": [(230, 200, 40)], "green": [(40, 150, 40)],
          "mixed_red": [(200, 30, 30), (40, 150, 40)], "mixed_yellow": [(230, 200, 40), (40, 150, 40)]}


def make_image(rng, H, W):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (25, 70, 30)
    img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)
    anns = []
    occupied = np.zeros((H, W), bool)
    for _ in range(rng.integers(1, 7)):
        cls = rng.integers(len(CLASSES))
        cx, cy = int(rng.integers(40, W - 40)), int(rng.integers(40, H - 40))
        ax, ay = int(rng.integers(15, 40)), int(rng.integers(20, 50))
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (cx, cy), (ax, ay), float(rng.integers(0, 180)), 0, 360, 1, -1)
        m = m.astype(bool) & ~occupied                     # later objects are occluded by earlier ones
        if m.sum() < 100:
            continue
        cols = COLORS[CLASSES[cls]]
        if len(cols) == 1:
            img[m] = cols[0]
        else:
            top = m & (np.arange(H)[:, None] < cy)
            img[top], img[m & ~top] = cols[0], cols[1]
        occupied |= m
        rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
        anns.append({"segmentation": {"size": rle["size"], "counts": rle["counts"].decode("ascii")},
                     "bbox": [float(v) for v in mask_utils.toBbox(rle)],
                     "area": float(mask_utils.area(rle)), "category_id": int(cls) + 1, "iscrowd": 0})
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img, anns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dummy")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--size", type=int, nargs=2, default=[320, 416], metavar=("H", "W"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    H, W = a.size
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    cats = [{"id": i + 1, "name": n, "supercategory": "pepper"} for i, n in enumerate(CLASSES)]
    for split, n in (("train", a.n_train), ("val", a.n_val), ("test", a.n_test)):
        images, annotations = [], []
        for i in range(n):
            img, anns = make_image(rng, H, W)
            fname = f"{split}_{i:04d}.png"
            cv2.imwrite(os.path.join(a.out, "images", fname), img[:, :, ::-1])
            images.append({"id": i + 1, "file_name": fname, "height": H, "width": W})
            for an in anns:
                annotations.append({**an, "id": len(annotations) + 1, "image_id": i + 1})
        path = os.path.join(a.out, f"annotations_{split}.json")
        json.dump({"images": images, "annotations": annotations, "categories": cats}, open(path, "w"))
        print(f"{split}: {n} images, {len(annotations)} instances -> {path}")


if __name__ == "__main__":
    main()
