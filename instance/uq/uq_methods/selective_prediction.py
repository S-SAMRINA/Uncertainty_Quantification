"""
selective_prediction.py

Selective Prediction (a.k.a. risk-coverage / accuracy-coverage analysis).

Idea: instead of forcing the model to answer on every instance, let it ABSTAIN
on its least-confident predictions and only keep the most-confident ones. As the
model is allowed to reject more, the accuracy on what it keeps should rise. This
quantifies how useful the confidence score is for deciding "when to trust the
model vs. ask for human review" — objective 5 of the project brief.

Coverage = fraction of instances kept (highest confidence first).
Risk      = error rate on the kept instances (1 - accuracy).
A good uncertainty signal gives low risk at low coverage.

We also report AURC (Area Under the Risk-Coverage curve): lower is better.
Runs fully on CPU from instance_calibration_data.json. No model, no GPU.
"""

import json
import numpy as np
import matplotlib.pyplot as plt


def risk_coverage_curve(confidences, accuracies):
    """Sort by confidence (desc) and sweep coverage from high-conf to all."""
    order = np.argsort(-confidences)
    acc_sorted = accuracies[order]

    n = len(acc_sorted)
    coverages = np.arange(1, n + 1) / n
    # cumulative accuracy of the top-k most confident predictions
    cum_acc = np.cumsum(acc_sorted) / np.arange(1, n + 1)
    risks = 1.0 - cum_acc
    return coverages, risks, cum_acc


def compute_aurc(coverages, risks):
    """Area under the risk-coverage curve (trapezoidal). Lower = better."""
    # np.trapz was renamed to np.trapezoid in newer numpy; support both.
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return trap(risks, coverages)


def summary_table(confidences, accuracies,
                  coverage_points=(0.10, 0.25, 0.50, 0.70, 0.90, 1.00)):
    order = np.argsort(-confidences)
    acc_sorted = accuracies[order]
    n = len(acc_sorted)

    rows = []
    for cov in coverage_points:
        k = max(1, int(round(cov * n)))
        acc = acc_sorted[:k].mean()
        rows.append((cov, k, acc, 1.0 - acc))
    return rows


def plot_curves(coverages, risks, cum_acc, aurc, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy-coverage
    axes[0].plot(coverages, cum_acc, color="#2E86AB", linewidth=2)
    axes[0].set_xlabel("Coverage (fraction of instances kept)")
    axes[0].set_ylabel("Accuracy on kept instances")
    axes[0].set_title("Accuracy vs Coverage")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.3)

    # Risk-coverage
    axes[1].plot(coverages, risks, color="#EF4444", linewidth=2,
                 label=f"AURC = {aurc:.4f}")
    axes[1].set_xlabel("Coverage (fraction of instances kept)")
    axes[1].set_ylabel("Risk (error rate on kept)")
    axes[1].set_title("Risk vs Coverage")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, max(risks) * 1.1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved risk-coverage plot -> {save_path}")


def main(data_path="instance_calibration_data.json",
         out_plot="selective_prediction_curve.png",
         out_json="selective_prediction_results.json"):

    with open(data_path) as f:
        data = json.load(f)

    confidences = np.array([d["score"] for d in data])
    accuracies = np.array([1.0 if d["correct"] else 0.0 for d in data])

    coverages, risks, cum_acc = risk_coverage_curve(confidences, accuracies)
    aurc = compute_aurc(coverages, risks)
    rows = summary_table(confidences, accuracies)

    print("=" * 60)
    print("SELECTIVE PREDICTION (Risk-Coverage Analysis)")
    print("=" * 60)
    print(f"Instances:            {len(data)}")
    print(f"Baseline accuracy:    {accuracies.mean():.4f}  (100% coverage)")
    print(f"AURC (lower better):  {aurc:.4f}")
    print("-" * 60)
    print(f"{'Coverage':>10} {'Kept':>8} {'Accuracy':>10} {'Risk':>8}")
    print("-" * 60)
    for cov, k, acc, risk in rows:
        print(f"{int(cov*100):>9}% {k:>8} {acc:>10.4f} {risk:>8.4f}")
    print("=" * 60)
    print("Interpretation: if the model abstains on its least-confident")
    print("predictions, accuracy on the rest rises sharply — the confidence")
    print("score is a useful signal for selective / human-in-the-loop use.")
    print("=" * 60)

    plot_curves(coverages, risks, cum_acc, aurc, out_plot)

    with open(out_json, "w") as f:
        json.dump({
            "n_instances": len(data),
            "baseline_accuracy": float(accuracies.mean()),
            "aurc": float(aurc),
            "table": [
                {"coverage": float(c), "kept": int(k),
                 "accuracy": float(a), "risk": float(r)}
                for c, k, a, r in rows
            ],
        }, f, indent=2)
    print(f"Saved results -> {out_json}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Selective Prediction analysis")
    parser.add_argument("--data", default="instance_calibration_data.json")
    parser.add_argument("--plot", default="selective_prediction_curve.png")
    parser.add_argument("--out", default="selective_prediction_results.json")
    args = parser.parse_args()
    main(args.data, args.plot, args.out)
