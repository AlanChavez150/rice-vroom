"""Cost-weighted loss against a raised threshold: two ways to make false "supported" answers rarer.

    python src/model/experiments.py loss      # trains with --fp-cost 1, 2, 5, 10
    python src/model/loss_study.py

A false positive (the model says the application will work, and it does not) is worse than a false negative. Two
remedies are compared, for each cost k:
    weighted loss    train with --fp-cost k (windows labelled 0 count k times in the cross-entropy), threshold 0.5
    raised threshold train with plain cross-entropy, answer "supported" only above k / (k + 1)
For a well-calibrated model the two give the same decisions: weighting the 0s by k moves the learned probability
from p to p / (p + k (1 - p)), which crosses 0.5 exactly where p crosses k / (k + 1).

Writes results/tables/loss.md and results/figures/loss.png (false-positive rate against missed opportunities).
Rates are macro averages over the 9 labels, on the Salzburg + Berlin test drives, mean over seeds.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dataset import PROJECT_ROOT  # noqa: E402
from plot_results import COLORS, MUTED, NAMES, TEXT, style  # noqa: E402

COSTS = [1, 2, 5, 10]
SEEDS = [1, 2]
MARKERS = {1: "o", 2: "s", 5: "D", 10: "^"}


def rates(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Macro false-positive rate, missed rate (1 - recall), precision and accuracy over the labels."""
    out = {"fpr": [], "missed": [], "precision": [], "accuracy": []}
    for i in range(labels.shape[1]):
        known = ~np.isnan(labels[:, i])
        y, said = labels[known, i] == 1, probs[known, i] >= threshold
        if (~y).any():
            out["fpr"].append((said & ~y).sum() / (~y).sum())
        if y.any():
            out["missed"].append((~said & y).sum() / y.sum())
        if said.any():
            out["precision"].append((said & y).sum() / said.sum())
        out["accuracy"].append((said == y).mean())
    return {key: float(np.mean(values)) for key, values in out.items()}


def load(run_root: Path, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    files = [np.load(run_root / f"{name}_s{seed}" / "test_predictions.npz") for seed in SEEDS]
    return [(f["labels"], f["probs"]) for f in files]


def mean_rates(runs: list[tuple[np.ndarray, np.ndarray]], threshold: float) -> dict[str, float]:
    per_seed = [rates(labels, probs, threshold) for labels, probs in runs]
    return {key: float(np.mean([r[key] for r in per_seed])) for key in per_seed[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=PROJECT_ROOT / "runs" / "experiments" / "runs")
    parser.add_argument("--tables", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--figures", type=Path, default=PROJECT_ROOT / "results" / "figures")
    args = parser.parse_args()

    lines = ["| Model | Cost k of a false \"supported\" | Remedy | Threshold | False-positive rate | Missed | "
             "Precision | Accuracy |", "|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, model in zip(axes, ["gru", "cnn"]):
        plain = load(args.input, model)
        sweep = np.linspace(0.02, 0.98, 97)
        curve = [mean_rates(plain, t) for t in sweep]
        ax.plot([c["missed"] for c in curve], [c["fpr"] for c in curve], color=COLORS[model], linewidth=2,
                label="plain cross-entropy, threshold varied")
        for cost in COSTS:
            threshold = cost / (cost + 1)
            raised = mean_rates(plain, threshold)
            weighted = raised if cost == 1 else mean_rates(load(args.input, f"{model}_fpcost{cost}"), 0.5)
            ax.plot(raised["missed"], raised["fpr"], MARKERS[cost], color=COLORS[model], markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            if cost > 1:
                ax.plot(weighted["missed"], weighted["fpr"], MARKERS[cost], color=TEXT, markersize=8,
                        markerfacecolor="none", markeredgewidth=1.5)
            ax.annotate(f"k = {cost}", (raised["missed"], raised["fpr"]), xytext=(8, 4), textcoords="offset points",
                        fontsize=8, color=MUTED)
            rows = [("plain, threshold 0.5" if cost == 1 else "raised threshold", threshold, raised)]
            if cost > 1:
                rows.append(("weighted loss", 0.5, weighted))
            for remedy, t, r in rows:
                lines.append(f"| {NAMES[model]} | {cost} | {remedy} | {t:.2f} | {r['fpr']:.3f} | {r['missed']:.3f} | "
                             f"{r['precision']:.3f} | {r['accuracy']:.3f} |")
        ax.plot([], [], "o", color=COLORS[model], label="plain, threshold k / (k + 1)")
        ax.plot([], [], "o", color=TEXT, markerfacecolor="none", label="trained with cost k, threshold 0.5")
        ax.set_title(NAMES[model], loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("missed: share of 1s answered \"not supported\"", color=MUTED)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        style(ax, "both")
    axes[0].set_ylabel("false \"supported\": share of 0s answered \"supported\"", color=MUTED)
    fig.suptitle("Fewer false \"supported\": weighted loss or raised threshold  (macro over the 9 labels)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    args.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figures / "loss.png", dpi=150)
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "loss.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.figures / 'loss.png'} and {args.tables / 'loss.md'}")


if __name__ == "__main__":
    main()
