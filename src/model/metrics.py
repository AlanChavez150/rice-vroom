"""Metrics for the nine outputs (see binary_metrics for what each means). Unknown (NaN) labels are ignored."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from schema import APPS, LABELS, QOS_LEVELS


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability and observed success rate in equal-width probability bins."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    frame = pd.DataFrame({"bin": bins, "predicted": p, "observed": y})
    return frame.groupby("bin").agg(
        predicted=("predicted", "mean"),
        observed=("observed", "mean"),
        count=("observed", "size"),
    )


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Metrics of one output, from its 0/1 labels y and predicted probabilities p.

    accuracy     share of all intervals classified right when p is cut at the threshold
    precision    of the intervals predicted supportable (p >= threshold), the share that really were
    auroc        chance that a random supportable interval gets a higher probability than a random
                 unsupportable one: 0.5 is guessing, 1 is a perfect ranking. Ignores the threshold.
    brier        mean squared difference between the probability and the 0/1 outcome (lower is better)
    brier_skill  how much of the Brier score of always predicting the test set's own share of 1s is removed:
                 0 = no better than that, 1 = perfect, negative = worse
    ece          calibration error: how far "70% sure" is from being right 70% of the time, on average

    A metric that is undefined on this data (e.g. AUROC when every label is 1) is NaN.
    """
    if len(y) == 0:
        return {"n": 0}
    positive = p >= threshold
    n_pred, n_pos = float(positive.sum()), float((y == 1).sum())
    rate = n_pos / len(y)
    brier = float(np.mean((p - y) ** 2))
    bins = reliability_bins(y, p)
    return {
        "n": len(y),
        "positive_rate": rate,
        "accuracy": float(np.mean(positive == (y == 1))),
        "precision": float((positive & (y == 1)).sum()) / n_pred if n_pred else np.nan,
        "auroc": float(roc_auc_score(y, p)) if 0 < rate < 1 else np.nan,
        "brier": brier,
        "brier_skill": 1 - brier / (rate * (1 - rate)) if 0 < rate < 1 else np.nan,
        "ece": float(((bins["predicted"] - bins["observed"]).abs() * bins["count"]).sum() / len(y)),
    }


def evaluate(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """One row of metrics per output, plus their unweighted mean in the row "macro"."""
    rows = {}
    for i, name in enumerate(LABELS):
        known = ~np.isnan(labels[:, i])
        rows[name] = binary_metrics(labels[known, i].astype(np.float64), probs[known, i].astype(np.float64), threshold)
    table = pd.DataFrame.from_dict(rows, orient="index")
    macro = table.mean()
    macro["n"] = table["n"].sum()
    # Pooled over the outputs rather than averaged: an output that is almost always 0 or 1 has a tiny reference
    # score, and its skill alone can be hugely negative.
    both = table["positive_rate"].between(0, 1, inclusive="neither")
    reference = (table["positive_rate"] * (1 - table["positive_rate"]))[both].sum()
    macro["brier_skill"] = 1 - table["brier"][both].sum() / reference if reference else np.nan
    table.loc["macro"] = macro
    return table.astype({"n": int})


def plot_reliability(labels: np.ndarray, probs: np.ndarray, title: str, path: Path) -> None:
    """Reliability diagram of each output: a calibrated model follows the diagonal."""
    fig, axes = plt.subplots(len(APPS), len(QOS_LEVELS), figsize=(9, 9), sharex=True, sharey=True)
    for i, (ax, name) in enumerate(zip(axes.flat, LABELS)):
        known = ~np.isnan(labels[:, i])
        ax.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1)
        if known.any():
            bins = reliability_bins(labels[known, i], probs[known, i])
            ax.plot(bins["predicted"], bins["observed"], marker="o", markersize=4, color="#2a6fbb")
        ax.set_title(name.replace("_", " "), fontsize=10)
        ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.supxlabel("Predicted probability")
    fig.supylabel("Observed success rate")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
