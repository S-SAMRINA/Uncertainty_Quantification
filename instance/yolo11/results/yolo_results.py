#!/usr/bin/env python3
"""
YOLO11-seg baseline -> final_results/{code,figures,metrics}  (same layout as the team's other result packages)

Run on Bender (GPU node), from ~/projects/yolo11_baseline:
    python scripts/yolo_results.py \
        --weights runs/segment/runs/bup20_y11s/weights/best.pt \
        --data data/yolo/bup20/data.yaml --split test --out final_results_yolo_baseline

What it produces
  metrics/
    baseline_metrics.json        all numbers (segmentation + calibration + error detection), nested JSON
    baseline_report.txt          same numbers, human-readable
    instance_calibration_data.json  one row per predicted pepper (score, class, correct, IoU...) -> input for UQ methods later
  figures/
    <image>.png                  5 panels: RGB | ground truth | prediction | errors | confidence map  (first --n-figures images)
    reliability_diagram.png      confidence vs. actual accuracy (calibration)
    confidence_histogram.png     confidence of correct vs. wrong predictions
    training_curves.png          losses + mask mAP per epoch (from results.csv)
  code/                          this script, data.yaml, training args.yaml, results.csv, job script
  ../<out>.zip                   everything zipped, ready to share

How "correct" is defined (instance level, same idea as the old instance_calibration_data.json):
  Predictions are matched to ground-truth peppers greedily by confidence (highest first), class-agnostic,
  mask IoU >= --iou-thr (0.5). A prediction is CORRECT if it is matched AND has the right ripeness class.
  Unmatched predictions = false positives (wrong). Unmatched ground truth = missed peppers (false negatives).
"""
import argparse
import json
import os
import shutil
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# class colours (RGB, 0-255) — index = YOLO class id
CLASS_COLORS = [(220, 40, 40), (240, 200, 0), (40, 170, 60), (230, 120, 170), (150, 110, 230)]


# ----------------------------------------------------------------------------- metrics (no YOLO needed)
def ece_score(conf, correct, n_bins=15):
    """Expected Calibration Error: weighted mean |accuracy - confidence| over equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan"), []
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            bins.append({"lo": lo, "hi": hi, "count": 0, "conf": None, "acc": None})
            continue
        acc, c = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c)
        bins.append({"lo": float(lo), "hi": float(hi), "count": int(m.sum()), "conf": float(c), "acc": float(acc)})
    return float(ece), bins


def brier_score(conf, correct):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2)) if len(conf) else float("nan")


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties count 0.5 (Mann-Whitney)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):                                   # average ranks for ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def aupr(scores, labels):
    """Average precision for detecting the positive class."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def match_image(pred_masks, pred_cls, pred_conf, gt_masks, gt_cls, iou_thr=0.5):
    """Greedy, class-agnostic matching by confidence. Returns per-pred dict list + per-gt matched flags.
    pred_masks: (N,H,W) bool, gt_masks: (M,H,W) bool."""
    N, M = len(pred_masks), len(gt_masks)
    if N and M:
        P = pred_masks.reshape(N, -1).astype(np.float32)
        G = gt_masks.reshape(M, -1).astype(np.float32)
        inter = P @ G.T
        union = P.sum(1, keepdims=True) + G.sum(1)[None] - inter
        iou = inter / np.maximum(union, 1)
    else:
        iou = np.zeros((N, M), np.float32)
    gt_used = np.zeros(M, bool)
    out = [None] * N
    for i in np.argsort(-np.asarray(pred_conf)):
        best_iou = float(iou[i].max()) if M else 0.0
        cand = np.where(~gt_used)[0]
        j = cand[np.argmax(iou[i, cand])] if len(cand) else -1
        matched = j >= 0 and iou[i, j] >= iou_thr
        if matched:
            gt_used[j] = True
        out[i] = {
            "matched": bool(matched),
            "gt_index": int(j) if matched else -1,
            "gt_class": int(gt_cls[j]) if matched else -1,
            "iou_with_gt": float(iou[i, j]) if matched else best_iou,
            "correct": bool(matched and gt_cls[j] == pred_cls[i]),
        }
    return out, gt_used


# ----------------------------------------------------------------------------- data helpers
def load_gt(label_path, h, w):
    """YOLO polygon .txt -> (M,H,W) bool masks + classes."""
    masks, cls = [], []
    if os.path.exists(label_path):
        for line in open(label_path):
            v = line.split()
            if len(v) < 7:
                continue
            pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            masks.append(m.astype(bool))
            cls.append(int(v[0]))
    if not masks:
        return np.zeros((0, h, w), bool), np.zeros(0, int)
    return np.stack(masks), np.array(cls)


def label_path_for(img_path):
    root, _ = os.path.splitext(img_path)
    return root.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}") + ".txt"


# ----------------------------------------------------------------------------- figures
def overlay(rgb, masks, classes, alpha=0.5):
    out = rgb.astype(np.float32).copy()
    for m, c in zip(masks, classes):
        out[m] = (1 - alpha) * out[m] + alpha * np.array(CLASS_COLORS[c % len(CLASS_COLORS)], np.float32)
    return out.clip(0, 255).astype(np.uint8)


def draw_contours(img, masks, color, thick=3):
    for m in masks:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, color, thick)


def save_panel(path, title, rgb, gt_masks, gt_cls, p_masks, p_cls, p_conf, matches, gt_used, names):
    gt_img = overlay(rgb, gt_masks, gt_cls)
    pr_img = overlay(rgb, p_masks, p_cls)
    err = (rgb * 0.45).astype(np.uint8)
    tp = [m for m, r in zip(p_masks, matches) if r["correct"]]
    wc = [m for m, r in zip(p_masks, matches) if r["matched"] and not r["correct"]]
    fp = [m for m, r in zip(p_masks, matches) if not r["matched"]]
    fn = [m for m, u in zip(gt_masks, gt_used) if not u]
    draw_contours(err, tp, (40, 200, 60))
    draw_contours(err, wc, (255, 150, 0))
    draw_contours(err, fp, (230, 30, 30))
    draw_contours(err, fn, (0, 200, 255))
    conf_map = np.full(rgb.shape[:2], np.nan, np.float32)
    for i in np.argsort(p_conf):                         # higher conf drawn on top
        conf_map[p_masks[i]] = p_conf[i]

    fig, ax = plt.subplots(1, 5, figsize=(22, 8.5))
    panels = [(rgb, "RGB"), (gt_img, f"Ground truth ({len(gt_masks)})"),
              (pr_img, f"Prediction ({len(p_masks)})"),
              (err, f"Errors  TP {len(tp)} | wrong cls {len(wc)} | FP {len(fp)} | FN {len(fn)}")]
    for a, (im, t) in zip(ax[:4], panels):
        a.imshow(im); a.set_title(t, fontsize=10); a.axis("off")
    ax[4].imshow((rgb * 0.35).astype(np.uint8))
    im = ax[4].imshow(conf_map, cmap="RdYlGn", vmin=0, vmax=1)
    ax[4].set_title("Confidence per predicted pepper", fontsize=10); ax[4].axis("off")
    fig.colorbar(im, ax=ax[4], fraction=0.046, pad=0.02)
    handles = [plt.Line2D([], [], color=np.array(c) / 255, lw=6, label=n) for c, n in zip(CLASS_COLORS, names)]
    handles += [plt.Line2D([], [], color=np.array(c) / 255, lw=2, label=l) for c, l in
                [((40, 200, 60), "TP (correct)"), ((255, 150, 0), "right pepper, wrong class"),
                 ((230, 30, 30), "FP (no pepper)"), ((0, 200, 255), "FN (missed)")]]
    fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_reliability(path, bins, ece):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 2]})
    w = bins[0]["hi"] - bins[0]["lo"]
    centers = [(b["lo"] + b["hi"]) / 2 for b in bins]
    acc = [b["acc"] if b["acc"] is not None else 0 for b in bins]
    ax[0].bar(centers, acc, width=w * 0.95, color="#4C72B0", edgecolor="k", label="actual accuracy")
    ax[0].plot([0, 1], [0, 1], "k--", label="perfect calibration")
    gaps = [(c, b["conf"], b["acc"]) for c, b in zip(centers, bins) if b["acc"] is not None]
    for c, cf, ac in gaps:
        ax[0].plot([c, c], [ac, cf], color="red", lw=2)
    ax[0].plot([], [], color="red", lw=2, label="gap to mean confidence")
    ax[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="fraction correct",
              title=f"Reliability diagram (instance level)  ECE = {ece:.3f}")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].bar(centers, [b["count"] for b in bins], width=w * 0.95, color="grey", edgecolor="k")
    ax[1].set(xlabel="confidence", ylabel="# predictions", title="How many predictions per bin")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_conf_hist(path, conf, correct):
    conf, correct = np.asarray(conf), np.asarray(correct, bool)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b = np.linspace(0, 1, 26)
    ax.hist(conf[correct], bins=b, alpha=0.65, color="#2ca02c", label=f"correct ({correct.sum()})")
    ax.hist(conf[~correct], bins=b, alpha=0.65, color="#d62728", label=f"wrong ({(~correct).sum()})")
    ax.set(xlabel="confidence", ylabel="# predicted peppers", title="Confidence: correct vs. wrong predictions")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_training_curves(path, csv_path):
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    ep = [float(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows] if k in rows[0] else None  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, lab in [("train/seg_loss", "train seg loss"), ("val/seg_loss", "val seg loss"),
                   ("train/box_loss", "train box loss"), ("val/box_loss", "val box loss")]:
        v = col(k)
        if v: ax[0].plot(ep, v, label=lab)
    ax[0].set(xlabel="epoch", ylabel="loss", title="Losses"); ax[0].legend()
    for k, lab in [("metrics/mAP50(M)", "mask mAP50"), ("metrics/mAP50-95(M)", "mask mAP50-95"),
                   ("metrics/mAP50(B)", "box mAP50")]:
        v = col(k)
        if v: ax[1].plot(ep, v, label=lab)
    ax[1].set(xlabel="epoch", ylabel="val score", title="Validation scores per epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/segment/runs/bup20_y11s/weights/best.pt")
    ap.add_argument("--data", default="data/yolo/bup20/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25, help="keep predictions above this confidence")
    ap.add_argument("--iou-thr", type=float, default=0.5, help="mask IoU to count as the same pepper")
    ap.add_argument("--n-figures", type=int, default=10)
    ap.add_argument("--out", default="final_results_yolo_baseline")
    ap.add_argument("--job-script", default="jobs/yolo_results.sh")
    a = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    for d in ("code", "figures", "metrics"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    cfg = yaml.safe_load(open(a.data))
    names = [cfg["names"][i] for i in sorted(cfg["names"])] if isinstance(cfg["names"], dict) else list(cfg["names"])
    img_dir = os.path.join(cfg["path"], cfg[a.split])
    imgs = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir)
                  if f.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")))
    model = YOLO(a.weights)

    # 1) standard Ultralytics metrics (mAP etc.)
    print(f"[1/3] Ultralytics val on '{a.split}' ({len(imgs)} images)")
    v = model.val(data=a.data, split=a.split, imgsz=a.imgsz, plots=False, verbose=False)
    seg = {"overall": {"precision": float(v.seg.mp), "recall": float(v.seg.mr),
                       "mAP50": float(v.seg.map50), "mAP50_95": float(v.seg.map)},
           "box_overall": {"precision": float(v.box.mp), "recall": float(v.box.mr),
                           "mAP50": float(v.box.map50), "mAP50_95": float(v.box.map)},
           "per_class": {}}
    for i, c in enumerate(v.ap_class_index):
        p, r, m50, m = v.seg.class_result(i)
        seg["per_class"][names[int(c)]] = {"precision": float(p), "recall": float(r),
                                           "mAP50": float(m50), "mAP50_95": float(m)}

    # 2) per-instance predictions, matching, calibration data
    print("[2/3] predicting + matching instances")
    rows, n_gt, n_missed, times = [], 0, 0, []
    for k, path in enumerate(imgs):
        rgb = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        t0 = time.time()
        r = model.predict(path, imgsz=a.imgsz, conf=a.conf, retina_masks=True, verbose=False)[0]
        times.append(time.time() - t0)
        if r.masks is not None and len(r.boxes):
            pm = r.masks.data.cpu().numpy() > 0.5
            if pm.shape[1:] != (h, w):
                pm = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in pm])
            pc = r.boxes.cls.cpu().numpy().astype(int)
            pf = r.boxes.conf.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy()
        else:
            pm, pc, pf, boxes = np.zeros((0, h, w), bool), np.zeros(0, int), np.zeros(0), np.zeros((0, 4))
        gm, gc = load_gt(label_path_for(path), h, w)
        matches, gt_used = match_image(pm, pc, pf, gm, gc, a.iou_thr)
        n_gt += len(gm); n_missed += int((~gt_used).sum())
        for i, mres in enumerate(matches):
            rows.append({"image": os.path.basename(path), "score": float(pf[i]), "predicted_class": int(pc[i]),
                         "class_name": names[pc[i]], "box": [float(x) for x in boxes[i]],
                         "area": int(pm[i].sum()), "img_width": w, "img_height": h, **mres})
        if k < a.n_figures:
            save_panel(os.path.join(a.out, "figures", os.path.splitext(os.path.basename(path))[0] + ".png"),
                       os.path.basename(path), rgb, gm, gc, pm, pc, pf, matches, gt_used, names)
        print(f"  {k + 1}/{len(imgs)}", end="\r")
    print()

    # 3) calibration + uncertainty-quality numbers
    print("[3/3] calibration metrics + figures")
    conf = np.array([r["score"] for r in rows]); corr = np.array([r["correct"] for r in rows])
    ece, bins = ece_score(conf, corr)
    per_cls = {}
    for ci, n in enumerate(names):
        m = np.array([r["predicted_class"] == ci for r in rows], bool)
        if m.any():
            per_cls[n] = {"n_pred": int(m.sum()), "accuracy": float(corr[m].mean()),
                          "mean_conf": float(conf[m].mean()), "ece": ece_score(conf[m], corr[m])[0]}
    uncertainty = 1 - conf
    calib = {
        "definition": f"instance correct = matched to a GT pepper with mask IoU >= {a.iou_thr} AND same class",
        "n_predictions": int(len(rows)), "n_correct": int(corr.sum()), "n_wrong": int((~corr).sum()),
        "n_gt_instances": int(n_gt), "n_missed_gt": int(n_missed),
        "instance_accuracy": float(corr.mean()) if len(corr) else float("nan"),
        "mean_confidence": float(conf.mean()) if len(conf) else float("nan"),
        "ece": ece, "brier": brier_score(conf, corr), "per_class": per_cls, "bins": bins}
    errdet = {"uncertainty": "1 - confidence (MSP)",
              "auroc": auroc(uncertainty, ~corr), "aupr_errors": aupr(uncertainty, ~corr),
              "mean_conf_correct": float(conf[corr].mean()) if corr.any() else float("nan"),
              "mean_conf_wrong": float(conf[~corr].mean()) if (~corr).any() else float("nan")}

    metrics = {"method": "Baseline (YOLO11-seg, MSP)", "weights": os.path.abspath(a.weights),
               "split": a.split, "num_images": len(imgs), "imgsz": a.imgsz, "conf_threshold": a.conf,
               "class_names": names, "segmentation": seg, "calibration": calib, "error_detection": errdet,
               "speed_ms_per_image": {"ultralytics_val": {k: float(x) for k, x in v.speed.items()},
                                      "predict_wall_clock_mean": 1000 * float(np.mean(times[1:] or times))}}
    json.dump(metrics, open(os.path.join(a.out, "metrics", "baseline_metrics.json"), "w"), indent=2)
    json.dump(rows, open(os.path.join(a.out, "metrics", "instance_calibration_data.json"), "w"))

    L = ["YOLO11-seg baseline summary", "=" * 50, f"Split: {a.split} ({len(imgs)} images)   imgsz={a.imgsz}   conf>={a.conf}",
         "", "Segmentation (Ultralytics, masks):",
         f"  Precision {seg['overall']['precision']:.3f}  Recall {seg['overall']['recall']:.3f}  "
         f"mAP50 {seg['overall']['mAP50']:.3f}  mAP50-95 {seg['overall']['mAP50_95']:.3f}",
         f"  (boxes: mAP50 {seg['box_overall']['mAP50']:.3f}  mAP50-95 {seg['box_overall']['mAP50_95']:.3f})",
         "", f"  {'class':<14}{'P':>7}{'R':>7}{'mAP50':>8}{'mAP50-95':>10}"]
    for n, d in seg["per_class"].items():
        L.append(f"  {n:<14}{d['precision']:>7.3f}{d['recall']:>7.3f}{d['mAP50']:>8.3f}{d['mAP50_95']:>10.3f}")
    L += ["", f"Calibration (instance level, {calib['definition']}):",
          f"  predictions {calib['n_predictions']}  correct {calib['n_correct']}  wrong {calib['n_wrong']}  "
          f"missed GT {calib['n_missed_gt']}/{calib['n_gt_instances']}",
          f"  accuracy {calib['instance_accuracy']:.3f}  mean confidence {calib['mean_confidence']:.3f}",
          f"  ECE {ece:.4f}   Brier {calib['brier']:.4f}",
          "", "Error detection (uncertainty = 1 - confidence):",
          f"  AUROC {errdet['auroc']:.4f}   AUPR(errors) {errdet['aupr_errors']:.4f}",
          f"  mean conf correct {errdet['mean_conf_correct']:.3f}   wrong {errdet['mean_conf_wrong']:.3f}",
          "", f"Speed: {metrics['speed_ms_per_image']['predict_wall_clock_mean']:.1f} ms / image (predict, wall clock)"]
    open(os.path.join(a.out, "metrics", "baseline_report.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    save_reliability(os.path.join(a.out, "figures", "reliability_diagram.png"), bins, ece)
    save_conf_hist(os.path.join(a.out, "figures", "confidence_histogram.png"), conf, corr)
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.weights)))
    for f in ("results.csv", "args.yaml"):
        if os.path.exists(os.path.join(run_dir, f)):
            shutil.copy(os.path.join(run_dir, f), os.path.join(a.out, "code", f))
    if os.path.exists(os.path.join(run_dir, "results.csv")):
        save_training_curves(os.path.join(a.out, "figures", "training_curves.png"), os.path.join(run_dir, "results.csv"))
    shutil.copy(os.path.abspath(__file__), os.path.join(a.out, "code"))
    shutil.copy(a.data, os.path.join(a.out, "code", "data.yaml"))
    if os.path.exists(a.job_script):
        shutil.copy(a.job_script, os.path.join(a.out, "code"))
    shutil.make_archive(a.out, "zip", root_dir=os.path.dirname(os.path.abspath(a.out)) or ".",
                        base_dir=os.path.basename(os.path.abspath(a.out)))
    print(f"\nDone -> {a.out}/  and  {a.out}.zip")


if __name__ == "__main__":
    main()
