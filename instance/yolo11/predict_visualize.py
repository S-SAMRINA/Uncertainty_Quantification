#!/usr/bin/env python3
"""
Side-by-side figures: RGB | ground truth | prediction, for N images of a split.

  python predict_visualize.py --run output/bupst20_yolo11s-seg_seed0 --n 10
  python predict_visualize.py --dataset dummy --gt-only --n 4        # just check the labels (no model needed)

Writes <run>/vis_<split>/*.png  (or output/gt_check_<dataset>/ with --gt-only)
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import yaml

from common import ROOT, data_yaml

PALETTE = [(220, 40, 40), (240, 210, 40), (40, 180, 40), (230, 120, 60), (180, 230, 60),
           (60, 120, 230), (200, 60, 200), (60, 200, 200)]   # RGB per class


def read_rgb(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(p)
    if im.dtype != np.uint8:                       # 16-bit TIFFs -> 8-bit
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)


def draw(img, polys, classes, names, scores=None):
    out, over = img.copy(), img.copy()
    for k, (poly, c) in enumerate(zip(polys, classes)):
        pts = poly.astype(np.int32).reshape(-1, 1, 2)
        col = PALETTE[int(c) % len(PALETTE)]
        cv2.fillPoly(over, [pts], col)
        cv2.polylines(out, [pts], True, col, 2)
        label = names[int(c)] + (f" {scores[k]:.2f}" if scores is not None else "")
        x, y = pts[:, 0, 0].min(), max(pts[:, 0, 1].min() - 4, 12)
        cv2.putText(out, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(over, 0.4, out, 0.6, 0)


def gt_polys(label_file, w, h):
    polys, cls = [], []
    if os.path.exists(label_file):
        for line in open(label_file).read().strip().splitlines():
            v = line.split()
            cls.append(int(v[0]))
            polys.append(np.array(v[1:], np.float32).reshape(-1, 2) * [w, h])
    return polys, cls


def title(img, text):
    bar = np.full((28, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--dataset", help="only needed with --gt-only")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--gt-only", action="store_true")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    if a.gt_only:
        dataset, model, out = a.dataset, None, os.path.join(ROOT, "output", f"gt_check_{a.dataset}")
    else:
        from ultralytics import YOLO
        run = os.path.abspath(a.run)
        info = json.load(open(os.path.join(run, "run_info.json")))
        dataset, out = info["dataset"], os.path.join(run, f"vis_{a.split}")
        model = YOLO(os.path.join(run, "weights", "best.pt"))
    data = yaml.safe_load(open(data_yaml(dataset)))
    names = data["names"]
    imgs = sorted(glob.glob(os.path.join(data["path"], "images", a.split, "*")))
    idx = np.linspace(0, len(imgs) - 1, min(a.n, len(imgs))).astype(int)   # spread over the split
    os.makedirs(out, exist_ok=True)

    for i in idx:
        p = imgs[i]
        img = read_rgb(p)
        h, w = img.shape[:2]
        lbl = os.path.join(data["path"], "labels", a.split, os.path.splitext(os.path.basename(p))[0] + ".txt")
        gp, gc = gt_polys(lbl, w, h)
        panels = [title(img, "RGB"), title(draw(img, gp, gc, names), f"Ground truth ({len(gp)})")]
        if model is not None:
            r = model.predict(p, imgsz=info["imgsz"], conf=a.conf, device=a.device, verbose=False)[0]
            pp = [] if r.masks is None else list(r.masks.xy)
            pc = [] if r.boxes is None else r.boxes.cls.cpu().numpy()
            ps = None if r.boxes is None else r.boxes.conf.cpu().numpy()
            panels.append(title(draw(img, pp, pc, names, ps), f"Prediction ({len(pp)}, conf>{a.conf})"))
        fig = np.hstack(panels)
        cv2.imwrite(os.path.join(out, os.path.splitext(os.path.basename(p))[0] + ".png"), fig[:, :, ::-1])
    print(f"{len(idx)} figures -> {out}")


if __name__ == "__main__":
    main()
