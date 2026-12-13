"""
temperature_scaling.py
Post-hoc calibration via Temperature Scaling (Guo et al., 2017), applied to the
confidence scores in instance_calibration_data.json. Runs on CPU, no GPU needed.
"""

import json
import numpy as np
import matplotlib.pyplot as plt

EPS = 1e-6


def compute_ece(confidences, accuracies, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            bin_data.append({"conf": (lo + hi) / 2, "acc": None, "count": 0})
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = accuracies[mask].mean()
        bin_weight = mask.sum() / len(confidences)
        ece += bin_weight * abs(bin_acc - bin_conf)
        bin_data.append({"conf": bin_conf, "acc": bin_acc, "count": int(mask.sum())})
    return ece, bin_data


def scores_to_logits(scores):
    s = np.clip(scores, EPS, 1 - EPS)
    return np.log(s / (1 - s))


def apply_temperature(scores, T):
    logits = scores_to_logits(scores)
    scaled = logits / T
    return 1.0 / (1.0 + np.exp(-scaled))


def find_best_temperature(scores, accuracies, n_bins=10,
                          T_grid=np.linspace(0.5, 5.0, 451)):
    best_T, best_ece = 1.0, np.inf
    for T in T_grid:
        scaled = apply_temperature(scores, T)
        ece, _ = compute_ece(scaled, accuracies, n_bins=n_bins)
        if ece < best_ece:
            best_ece, best_T = ece, T
    return best_T, best_ece


def plot_before_after(bins_before, bins_after, T, ece_before, ece_after, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, bins, title in [
        (axes[0], bins_before, f"Before (ECE={ece_before:.3f})"),
        (axes[1], bins_after, f"After  T={T:.2f}  (ECE={ece_after:.3f})"),
    ]:
        confs = [b["conf"] for b in bins if b["acc"] is not None]
        accs = [b["acc"] for b in bins if b["acc"] is not None]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax.bar(confs, accs, width=0.08, alpha=0.75, edgecolor="black",
               color="#2E86AB", label="Model")
        for c, a in zip(confs, accs):
            ax.plot([c, c], [c, a], color="red", alpha=0.5, linewidth=1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(title); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved reliability comparison -> {save_path}")


def main(data_path="instance_calibration_data.json",
         out_plot="temperature_scaling_reliability.png",
         out_json="temperature_scaling_results.json",
         n_bins=10):
    with open(data_path) as f:
        data = json.load(f)
    confidences = np.array([d["score"] for d in data])
    accuracies = np.array([1.0 if d["correct"] else 0.0 for d in data])

    ece_before, bins_before = compute_ece(confidences, accuracies, n_bins)
    best_T, _ = find_best_temperature(confidences, accuracies, n_bins)
    scaled_conf = apply_temperature(confidences, best_T)
    ece_after, bins_after = compute_ece(scaled_conf, accuracies, n_bins)

    print("=" * 55)
    print("TEMPERATURE SCALING")
    print("=" * 55)
    print(f"Instances:                {len(data)}")
    print(f"Mean confidence (raw):    {confidences.mean():.4f}")
    print(f"Overall accuracy:         {accuracies.mean():.4f}")
    print(f"Gap (raw):                {confidences.mean() - accuracies.mean():+.4f}")
    print("-" * 55)
    print(f"Optimal temperature T:    {best_T:.3f}")
    print(f"ECE before scaling:       {ece_before:.4f}")
    print(f"ECE after scaling:        {ece_after:.4f}")
    print(f"ECE reduction:            {ece_before - ece_after:.4f} "
          f"({100 * (ece_before - ece_after) / ece_before:.1f}% lower)")
    print(f"Mean confidence (scaled): {scaled_conf.mean():.4f}")
    print("=" * 55)

    plot_before_after(bins_before, bins_after, best_T, ece_before, ece_after, out_plot)
    with open(out_json, "w") as f:
        json.dump({
            "n_instances": len(data), "temperature": float(best_T),
            "ece_before": float(ece_before), "ece_after": float(ece_after),
            "mean_conf_raw": float(confidences.mean()),
            "mean_conf_scaled": float(scaled_conf.mean()),
            "accuracy": float(accuracies.mean()),
        }, f, indent=2)
    print(f"Saved results -> {out_json}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="instance_calibration_data.json")
    parser.add_argument("--plot", default="temperature_scaling_reliability.png")
    parser.add_argument("--out", default="temperature_scaling_results.json")
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    main(args.data, args.plot, args.out, args.bins)