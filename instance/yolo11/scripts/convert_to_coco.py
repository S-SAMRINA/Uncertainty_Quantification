#!/usr/bin/env python3
"""
Convert BUP-ST20 per-frame .pkl annotations -> COCO instance-segmentation JSON
(one file per split: train / valid / eval), ready for scripts/coco_to_yolo.py.

Reads bupst20_annotations.tar.gz as a STREAM, so the ~150 GB of raw masks
never touch the disk. Masks are stored as compressed RLE (a few hundred MB total).

Annotation format (from how_to_use_BUPST20.md):
  one pkl per frame: {instance_id: {"bbox": [x,y,w,h], "area", "semlabel", "instance_mask"}}
  semlabel: 0 red, 1 yellow, 2 green, 3 mixed_red, 4 mixed_yellow
  no pkl            -> frame not labelled (skipped)
  pkl, empty list   -> labelled, zero peppers (kept as negative image)

Usage
  # 1) look at the raw format first (prints 3 frames, then exits)
  python scripts/convert_to_coco.py --ann-tar RAW/bupst20_annotations.tar.gz --inspect 3

  # 2) full conversion
  python scripts/convert_to_coco.py \
      --ann-tar   RAW/bupst20_annotations.tar.gz \
      --rgb-root  RAW/BUPST20/rgb \
      --splits    RAW/train_valid_eval_splits.yaml \
      --out-dir   data/coco \
      --train-stride 2      # keep every 2nd frame in train/valid (video frames are near-duplicates)
"""
import argparse
import io
import json
import pickle  # data comes from the official Uni Bonn release; pickle is the provided format
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pycocotools import mask as mask_utils

CLASSES = ["red", "yellow", "green", "mixed_red", "mixed_yellow"]  # semlabel 0..4 -> category_id 1..5
NAME_TO_ID = {n: i for i, n in enumerate(CLASSES)}


# ----------------------------------------------------------------------------- helpers
def iter_instances(obj):
    """pkl may be a dict {inst_id: {...}} or a (possibly empty) list."""
    if obj is None:
        return []
    if isinstance(obj, dict):
        return list(obj.items())
    if isinstance(obj, (list, tuple)):
        return [(d.get("instanceid", i) if isinstance(d, dict) else i, d) for i, d in enumerate(obj)]
    raise TypeError(f"unexpected pkl content type {type(obj)}")


def to_numpy(x):
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def semlabel_to_cat(s):
    if isinstance(s, str):
        return NAME_TO_ID[s.strip().lower()] + 1
    s = int(to_numpy(s).item())
    if not 0 <= s <= 4:
        raise ValueError(f"semlabel {s} outside 0..4")
    return s + 1


def mask_to_rle(m, bbox, img_hw):
    """Full-image binary mask -> RLE. If the mask is a bbox crop, paste it into the full image."""
    if isinstance(m, dict) and "counts" in m:  # already RLE
        rle = dict(m)
        if isinstance(rle["counts"], list):
            rle = mask_utils.frPyObjects(rle, *rle["size"])
        return rle
    m = to_numpy(m).squeeze().astype(np.uint8)
    H, W = img_hw
    if m.shape != (H, W):
        x, y, w, h = [int(round(v)) for v in to_numpy(bbox).tolist()]
        if m.shape == (h, w):
            full = np.zeros((H, W), np.uint8)
            full[y:y + h, x:x + w] = m[: H - y, : W - x]
            m = full
        else:
            raise ValueError(f"mask shape {m.shape} != image {(H, W)} and != bbox {(h, w)}")
    return mask_utils.encode(np.asfortranarray(m))


def parse_member_name(name):
    """.../annotations/<seq>/<frameid>.pkl -> (seq:int, frame:str)"""
    p = Path(name)
    return int(p.parent.name), p.stem


def describe(obj, indent="  "):
    for k, v in iter_instances(obj)[:3]:
        print(f"{indent}instance {k!r}:")
        if isinstance(v, dict):
            for kk, vv in v.items():
                a = to_numpy(vv) if not isinstance(vv, (str, dict)) else vv
                if isinstance(a, np.ndarray) and a.size > 8:
                    print(f"{indent}  {kk}: array shape={a.shape} dtype={a.dtype} unique={np.unique(a)[:5]}")
                else:
                    print(f"{indent}  {kk}: {a!r}")
        else:
            print(f"{indent}  {type(v)}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-tar", required=True)
    ap.add_argument("--rgb-root", help="BUPST20/rgb (needed for full conversion)")
    ap.add_argument("--splits", help="train_valid_eval_splits.yaml")
    ap.add_argument("--out-dir", default="data/coco")
    ap.add_argument("--train-stride", type=int, default=1, help="keep every k-th frame in train/valid")
    ap.add_argument("--eval-stride", type=int, default=1, help="keep every k-th frame in eval (default: all)")
    ap.add_argument("--min-area", type=int, default=50, help="drop instance fragments smaller than this (px)")
    ap.add_argument("--inspect", type=int, default=0, help="print N pkl files and exit")
    args = ap.parse_args()

    tf = tarfile.open(args.ann_tar, mode="r|gz")  # streaming read

    # ---------------- inspect mode
    if args.inspect:
        n = 0
        for mem in tf:
            if not mem.name.endswith(".pkl"):
                continue
            obj = pickle.load(tf.extractfile(mem))
            print(f"\n{mem.name}  type={type(obj).__name__}  n_instances={len(iter_instances(obj))}")
            describe(obj)
            n += 1
            if n >= args.inspect:
                return
        return

    assert args.rgb_root and args.splits, "--rgb-root and --splits are required"
    rgb_root = Path(args.rgb_root).resolve()
    split_cfg = yaml.safe_load(open(args.splits))
    seq2split = {int(s): sp for sp, seqs in split_cfg.items() for s in seqs}

    # frames[split][seq] = list of (frame_id, [ann dicts], (H, W))
    frames = defaultdict(lambda: defaultdict(list))
    size_cache = {}
    stats = defaultdict(int)
    t0 = time.time()

    for mem in tf:
        if not mem.isfile() or not mem.name.endswith(".pkl"):
            continue
        seq, fid = parse_member_name(mem.name)
        split = seq2split.get(seq)
        if split is None:
            stats["skipped_unknown_seq"] += 1
            continue
        img_path = rgb_root / str(seq) / f"{fid}.tiff"
        if not img_path.exists():
            stats["missing_rgb"] += 1
            continue
        if seq not in size_cache:  # all frames of a sequence share a resolution
            with Image.open(img_path) as im:
                size_cache[seq] = (im.height, im.width)
        hw = size_cache[seq]

        obj = pickle.load(tf.extractfile(mem))
        anns = []
        for inst_id, d in iter_instances(obj):
            rle = mask_to_rle(d["instance_mask"], d.get("bbox"), hw)
            area = float(mask_utils.area(rle))
            if area < args.min_area:
                stats["dropped_small"] += 1
                continue
            rle["counts"] = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
            anns.append({
                "segmentation": rle,
                "bbox": [float(v) for v in mask_utils.toBbox(rle)],  # derived from mask -> always consistent
                "area": area,
                "category_id": semlabel_to_cat(d["semlabel"]),
                "iscrowd": 0,
                "track_id": int(inst_id) if str(inst_id).lstrip("-").isdigit() else str(inst_id),
            })
        frames[split][seq].append((fid, anns, hw))
        stats[f"frames_{split}"] += 1
        if sum(stats[k] for k in stats if k.startswith("frames_")) % 1000 == 0:
            print(f"  ... {dict(stats)}  ({time.time()-t0:.0f}s)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    categories = [{"id": i + 1, "name": n, "supercategory": "pepper"} for i, n in enumerate(CLASSES)]

    for split, seqs in frames.items():
        stride = args.eval_stride if split == "eval" else args.train_stride
        images, annotations = [], []
        img_id = ann_id = 0
        per_class = defaultdict(int)
        for seq in sorted(seqs):
            for k, (fid, anns, (H, W)) in enumerate(sorted(seqs[seq], key=lambda t: int(t[0]))):
                if k % stride:
                    continue
                img_id += 1
                images.append({
                    "id": img_id, "file_name": str(rgb_root / str(seq) / f"{fid}.tiff"),
                    "height": H, "width": W, "sequence_id": seq, "frame_id": fid,
                })
                for a in anns:
                    ann_id += 1
                    annotations.append({**a, "id": ann_id, "image_id": img_id})
                    per_class[CLASSES[a["category_id"] - 1]] += 1
        path = out_dir / f"annotations_{split}.json"
        json.dump({"images": images, "annotations": annotations, "categories": categories,
                   "info": {"dataset": "BUP-ST20", "doi": "10.60507/FK2/NUMVO1",
                            "labels": "hand-labelled" if split == "eval" else "weak (PAg-NeRF)",
                            "frame_stride": stride}}, open(path, "w"))
        print(f"{split:5s}: {len(seqs)} seqs, {len(images)} images, {len(annotations)} instances "
              f"-> {path}\n       per class: {dict(per_class)}")

    print("stats:", dict(stats), f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
