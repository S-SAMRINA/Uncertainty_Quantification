#!/usr/bin/env python3
"""
COCO instance-segmentation JSON  ->  YOLO segmentation dataset (polygon labels).

  python scripts/coco_to_yolo.py --dataset dummy
  python scripts/coco_to_yolo.py --dataset bupst20 --copy     # copy images instead of symlinking

Output: data/yolo/<dataset>/
    images/{train,val,test}/<name>   (symlinks to the original images, no extra disk space)
    labels/{train,val,test}/<name>.txt
    data.yaml                        (what Ultralytics reads)
    conversion_stats.json

YOLO label line, one per instance, coordinates normalised to [0,1]:
    <class_index> x1 y1 x2 y2 ... xn yn
class_index = category_id - 1. Images with no peppers get an empty .txt (kept as negatives).
A mask split into several pieces (occlusion) is joined into one polygon (like Ultralytics' own
converter); --largest-only keeps just the biggest piece. YOLO polygons cannot store holes, so a
mask with a hole is filled in (rare; checked on synthetic data: mean polygon-vs-mask IoU 0.997).
"""
import argparse
import json
import os
import shutil
import sys
from collections import defaultdict

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import YOLO_DATA, load_dataset  # noqa: E402


def ann_to_mask(seg, h, w):
    if isinstance(seg, list):                         # polygon(s)
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):            # uncompressed RLE
        rle = mask_utils.frPyObjects(seg, h, w)
    else:                                             # compressed RLE
        rle = seg
    return mask_utils.decode(rle).astype(np.uint8)


def mask_to_polygons(m, min_points=3):
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = [c.reshape(-1, 2) for c in contours if len(c) >= min_points]
    return sorted(polys, key=lambda p: cv2.contourArea(p.astype(np.float32)), reverse=True)


def merge_parts(polys):
    """Join several polygons into one by connecting them with zero-width bridges (Ultralytics style)."""
    out = polys[0]
    for p in polys[1:]:
        d = np.linalg.norm(out[:, None, :] - p[None, :, :], axis=2)
        i, j = np.unravel_index(d.argmin(), d.shape)
        p = np.roll(p, -j, axis=0)
        out = np.concatenate([out[: i + 1], p, p[:1], out[i:]], axis=0)
    return out


def unique_name(img, used):
    """Flat file name that stays unique even if originals share names in different folders."""
    base = os.path.basename(img["file_name"])
    if "sequence_id" in img:
        base = f"{img['sequence_id']}_{base}"
    stem, ext = os.path.splitext(base)
    name, k = base, 1
    while name in used:
        name, k = f"{stem}_{k}{ext}", k + 1
    used.add(name)
    return name


def convert_split(split, json_file, image_root, out, copy, merge, stats):
    coco = json.load(open(json_file))
    anns = defaultdict(list)
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            anns[a["image_id"]].append(a)
    img_dir, lbl_dir = os.path.join(out, "images", split), os.path.join(out, "labels", split)
    for d in (img_dir, lbl_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    used = set()
    for img in coco["images"]:
        src = img["file_name"] if os.path.isabs(img["file_name"]) else os.path.join(image_root, img["file_name"])
        if not os.path.exists(src):
            stats[split]["missing_image"] += 1
            continue
        name = unique_name(img, used)
        dst = os.path.join(img_dir, name)
        shutil.copy(src, dst) if copy else os.symlink(os.path.abspath(src), dst)
        h, w = img["height"], img["width"]
        lines = []
        for a in anns[img["id"]]:
            polys = mask_to_polygons(ann_to_mask(a["segmentation"], h, w))
            if not polys:
                stats[split]["empty_mask"] += 1
                continue
            if len(polys) > 1:
                stats[split]["multi_part_masks"] += 1
            poly = merge_parts(polys) if merge else polys[0]
            xy = (poly / np.array([w, h], dtype=np.float32)).clip(0, 1).reshape(-1)
            lines.append(f"{a['category_id'] - 1} " + " ".join(f"{v:.6f}" for v in xy))
            stats[split][f"class_{a['category_id'] - 1}"] += 1
        with open(os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), "w") as f:
            f.write("\n".join(lines))
        stats[split]["images"] += 1
        stats[split]["instances"] += len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="name in configs/datasets.yaml")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinks")
    ap.add_argument("--largest-only", action="store_true", help="keep only the biggest piece of a split mask")
    a = ap.parse_args()

    cfg = load_dataset(a.dataset)
    out = os.path.join(YOLO_DATA, a.dataset)
    stats = defaultdict(lambda: defaultdict(int))
    for split in ("train", "val", "test"):
        convert_split(split, cfg["splits"][split], cfg["image_root"], out, a.copy, not a.largest_only, stats)
        print(f"{split:5s}: {dict(stats[split])}")

    data = {"path": out, "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {i: n for i, n in enumerate(cfg["classes"])}}
    yaml.safe_dump(data, open(os.path.join(out, "data.yaml"), "w"), sort_keys=False)
    json.dump({k: dict(v) for k, v in stats.items()}, open(os.path.join(out, "conversion_stats.json"), "w"), indent=2)
    print(f"-> {out}/data.yaml")


if __name__ == "__main__":
    main()
