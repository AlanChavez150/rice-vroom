"""Is model A really better than model B? 95% intervals for the difference in test AUROC, Brier score and accuracy.

    python src/model/bootstrap.py runs/experiments/runs/gru_s1 runs/experiments/runs/gru_s2 \
        --vs runs/experiments/runs/xgb_s1 runs/experiments/runs/xgb_s2

Each side is one or more runs of the same setting (e.g. one per seed); a side's score is the mean over its runs.
The test drives are resampled with replacement, whole groups at a time (drives logged at the same time count as
one), and both sides are scored on the same resample. Neighbouring windows overlap almost entirely, so resampling
windows instead would give intervals that are far too narrow. Needs test_predictions.npz from test.py.

If the interval of "A - B" excludes 0, the difference is unlikely to come from which drives happen to be in the
test set. It says nothing about other datasets.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from schema import LABELS


def load(run_dirs: list[Path], dataset: str | None) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Labels, drive groups and the probabilities of each run, on the same test windows."""
    files = [np.load(run_dir / "test_predictions.npz") for run_dir in run_dirs]
    if any("group" not in f for f in files):
        raise ValueError("test_predictions.npz has no drive groups; run test.py on these runs again")
    first = files[0]
    keep = np.ones(len(first["labels"]), bool) if dataset is None else first["dataset"] == dataset
    for run_dir, f in zip(run_dirs, files):
        if not np.array_equal(f["labels"], first["labels"], equal_nan=True):
            raise ValueError(f"{run_dir} was tested on other windows than {run_dirs[0]}")
    return first["labels"][keep], first["group"][keep], [f["probs"][keep] for f in files]


def scores(labels: np.ndarray, probs: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Macro AUROC, Brier score and accuracy (p cut at 0.5) over the labels, each window counted `weights` times."""
    aurocs, briers, accuracies = [], [], []
    for i in range(len(LABELS)):
        known = ~np.isnan(labels[:, i]) & (weights > 0)
        y, p, w = labels[known, i], probs[known, i], weights[known]
        if 0 < y.sum() < len(y):
            aurocs.append(roc_auc_score(y, p, sample_weight=w))
        if len(y):
            briers.append(np.average((p - y) ** 2, weights=w))
            accuracies.append(np.average((p >= 0.5) == (y == 1), weights=w))
    return float(np.mean(aurocs)), float(np.mean(briers)), float(np.mean(accuracies))


def side(labels: np.ndarray, runs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    return np.mean([scores(labels, probs, weights) for probs in runs], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="model A: one or more run folders")
    parser.add_argument("--vs", type=Path, nargs="+", required=True, help="model B: one or more run folders")
    parser.add_argument("--dataset", help="only the test drives of this dataset (default: all)")
    parser.add_argument("--resamples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    labels, groups, runs_a = load(args.runs, args.dataset)
    labels_b, _, runs_b = load(args.vs, args.dataset)
    if not np.array_equal(labels, labels_b, equal_nan=True):
        raise ValueError("the two sides were tested on different windows")
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = group_index.max() + 1

    observed = side(labels, runs_a, np.ones(len(labels))) - side(labels, runs_b, np.ones(len(labels)))
    rng = np.random.default_rng(args.seed)
    differences = []
    for _ in range(args.resamples):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)[group_index]
        differences.append(side(labels, runs_a, weights) - side(labels, runs_b, weights))
    differences = np.array(differences)

    print(f"A: {', '.join(r.name for r in args.runs)}")
    print(f"B: {', '.join(r.name for r in args.vs)}")
    print(f"test drives: {args.dataset or 'all'}, {n_groups} groups, {args.resamples} resamples")
    for column, (metric, better) in enumerate([("AUROC", "higher"), ("Brier", "lower"), ("Acc.", "higher")]):
        low, high = np.percentile(differences[:, column], [2.5, 97.5])
        wins = np.mean(differences[:, column] > 0 if better == "higher" else differences[:, column] < 0)
        print(f"{metric:6s} A - B = {observed[column]:+.4f}  95% interval [{low:+.4f}, {high:+.4f}]  "
              f"A better in {wins:.0%} of resamples ({better} is better)")


if __name__ == "__main__":
    main()
