#!/usr/bin/env python3
"""
Evaluate a trained run on the dataset's TEST split (or val): mask + box mAP, per class.

  python evaluate_yolo.py --run output/bupst20_yolo11s-seg_seed0
  python evaluate_yolo.py --run output/bupst20_yolo11s-seg_seed0 --split val --weights last.pt

Writes <run>/final_eval_<split>/:
    summary.txt        readable table (mask & box: P, R, mAP50, mAP50-95, per-class mAP50-95)
    metrics.json       same numbers, machine-readable
    predictions.json   COCO-format predictions (masks as RLE) - input for the UQ methods later
    confusion_matrix.png, PR curves, ...
"""
import argparse
import json
import os

from ultralytics import YOLO

from common import data_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--imgsz", type=int, default=None, help="default: same as training")
    ap.add_argument("--conf", type=float, default=0.001, help="low conf = standard for mAP")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    run = os.path.abspath(a.run)
    info = json.load(open(os.path.join(run, "run_info.json")))
    imgsz = a.imgsz or info["imgsz"]
    model = YOLO(os.path.join(run, "weights", a.weights))
    out_name = f"final_eval_{a.split}"
    r = model.val(data=data_yaml(info["dataset"]), split=a.split, imgsz=imgsz, conf=a.conf, iou=0.7,
                  batch=8, device=a.device, save_json=True, plots=True,
                  project=run, name=out_name, exist_ok=True)
    out = os.path.join(run, out_name)

    names = r.names
    def block(m):
        return {"precision": float(m.mp), "recall": float(m.mr), "mAP50": float(m.map50),
                "mAP50-95": float(m.map), "mAP75": float(m.map75),
                "per_class_mAP50-95": {names[int(c)]: float(m.maps[int(c)]) for c in r.box.ap_class_index}}
    metrics = {"run": run, "weights": a.weights, "split": a.split, "imgsz": imgsz,
               "mask": block(r.seg), "box": block(r.box),
               "speed_ms_per_image": {k: float(v) for k, v in r.speed.items()}}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    if os.path.exists(os.path.join(out, "predictions.json")):
        pass  # Ultralytics already wrote it

    L = [f"{os.path.basename(run)}  |  split={a.split}  weights={a.weights}  imgsz={imgsz}", "",
         f"{'':12s}{'mask':>10s}{'box':>10s}"]
    for k in ("precision", "recall", "mAP50", "mAP75", "mAP50-95"):
        L.append(f"{k:12s}{metrics['mask'][k]:10.4f}{metrics['box'][k]:10.4f}")
    L += ["", "per-class mAP50-95:"]
    for c in metrics["mask"]["per_class_mAP50-95"]:
        L.append(f"  {c:12s}{metrics['mask']['per_class_mAP50-95'][c]:10.4f}{metrics['box']['per_class_mAP50-95'][c]:10.4f}")
    L += ["", "speed (ms/img): " + ", ".join(f"{k} {v:.1f}" for k, v in metrics["speed_ms_per_image"].items())]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
