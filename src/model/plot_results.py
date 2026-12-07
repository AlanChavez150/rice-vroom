"""Figures for the report, from the tables that experiments.py writes to runs/experiments/.

    python src/model/plot_results.py

Writes to results/figures/ (kept in git, so the README can show them), one figure per experiment that has been run:

    input_ablation.png  accuracy bars of the input ablation, with the baselines: each radio indicator left out, throughput alone or added (inputs)
    generalize.png      train on one dataset or a combination, test on each dataset (generalize)
    learnability.png    each dataset's own AUROC against how closely its throughput follows the signal
    lookahead_scores.png  accuracy and AUROC against how far ahead the labels look, with the baselines (lookahead)
    history_length.png  accuracy against how many seconds of history the models see, with the baselines (windows)
    sizes.png           accuracy against the number of parameters (size_sweep, size_match)
    accuracy_per_label.png  accuracy of each application and resolution, and accuracy_per_label.csv with the numbers (compare)

Dots are the mean over the seeds; the horizontal lines span the seeds.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from dataset import LABELLED_ROOT, PROJECT_ROOT, describe  # noqa: E402
from schema import DATASETS, LABELS  # noqa: E402

# One colour per model in every figure (categorical slots of the reference palette, in order).
COLORS = {"gru": "#257de0", "cnn": "#f47230", "xgb": "#00b894", "logreg": "#f2a600", "persist": "#ee7fac"}
NAMES = {"gru": "GRU", "cnn": "1D CNN", "xgb": "XGBoost", "logreg": "Logistic regression", "persist": "Naive"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])


def style(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=9)


def accuracy(labels: np.ndarray, probs: np.ndarray) -> float:
    """Macro accuracy: per label, the share of known windows classified right at p >= 0.5; mean over labels."""
    return float(np.mean([np.mean((probs[known, i] >= 0.5) == (labels[known, i] == 1))
                          for i in range(labels.shape[1]) for known in [~np.isnan(labels[:, i])]]))


def existing(runs: pd.DataFrame, run_root: Path) -> pd.DataFrame:
    """Only the rows whose run folder is there (runs being re-made are left out until they finish)."""
    keep = [(run_root / f"{name}_s{seed}" / "summary.json").exists() for name, seed in zip(runs["name"], runs["seed"])]
    return runs[keep].reset_index(drop=True)


def add_accuracy(runs: pd.DataFrame, run_root: Path) -> pd.DataFrame:
    """Fill test_accuracy from test_predictions.npz for runs made before test.py reported it."""
    runs = runs.copy()
    if "test_accuracy" not in runs:
        runs["test_accuracy"] = np.nan
    for index, row in runs[runs["test_accuracy"].isna()].iterrows():
        f = np.load(run_root / f"{row['name']}_s{row['seed']}" / "test_predictions.npz")
        runs.loc[index, "test_accuracy"] = accuracy(f["labels"], f["probs"])
    return runs


def baseline_lines(ax: plt.Axes, values: dict[str, float], vertical: bool = False) -> None:
    """Dotted reference lines, labelled at the end of the axis."""
    for name, value in values.items():
        if vertical:
            ax.axvline(value, color=MUTED, linewidth=1, linestyle=":")
            ax.annotate(name, (value, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                        textcoords="offset points", fontsize=8, color=MUTED, rotation=90, va="top")
        else:
            ax.axhline(value, color=MUTED, linewidth=1, linestyle=":")
            ax.annotate(name, (1, value), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=8, color=MUTED)


def spread(runs: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean, min and max over the seeds of each setting, in the order of the table."""
    return runs.groupby("name", sort=False).agg(model=("model", "first"), mean=(column, "mean"),
                                                low=(column, "min"), high=(column, "max"))


def dot_rows(ax: plt.Axes, table: pd.DataFrame, labels: list[str]) -> None:
    """One row per setting: a dot at the mean, a line over the seeds, coloured by model."""
    y = np.arange(len(table))[::-1]
    for yi, (_, row) in zip(y, table.iterrows()):
        color = COLORS[row["model"]]
        ax.plot([row["low"], row["high"]], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(row["mean"], yi, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{row['mean']:.3f}", (row["high"], yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y, labels)
    style(ax)


def plot_inputs(runs: pd.DataFrame, output: Path, run_root: Path) -> None:
    """Grouped bars of test accuracy per input set; the bars start at the always-the-common-answer baseline."""
    runs = add_accuracy(runs, run_root)
    label = {"radio": "all 4 radio\nvalues", "radio+dl": "radio +\npast throughput", "dl": "past throughput\nonly"}
    runs = runs.assign(inputs=runs["name"].str.split("_", n=1).str[1].fillna("radio"))
    settings = ["radio", "radio-RSRP", "radio-RSRQ", "radio-SINR", "radio-RSSI", "dl", "radio+dl"]
    floor = 0.82  # the bars differ by under 0.03; from 0 they would look equal
    compare = add_accuracy(existing(pd.read_csv(run_root.parent / "compare.csv"), run_root), run_root)
    references = compare.groupby("name")["test_accuracy"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(settings))
    width = 0.38
    for offset, model in zip((-width / 2, width / 2), ("gru", "cnn")):
        own = runs[runs["model"] == model].groupby("inputs")["test_accuracy"].agg(["mean", "min", "max"])
        own = own.reindex(settings)
        ax.bar(x + offset, own["mean"] - floor, bottom=floor, width=width - 0.04, color=COLORS[model],
               label=NAMES[model], edgecolor="white", linewidth=1)
        ax.vlines(x + offset, own["min"], own["max"], color=TEXT, linewidth=1)
        for xi, value, top in zip(x + offset, own["mean"], own["max"]):
            ax.annotate(f"{value:.3f}", (xi, top), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=7, color=MUTED)
    baseline_lines(ax, {f"XGBoost, radio\n{references['xgb']:.3f}": references["xgb"],
                        f"Naive, past\nthroughput {references['persist']:.3f}": references["persist"]})
    ax.set_xticks(x, [label.get(s, s.replace("radio-", "radio\nwithout ")) for s in settings], fontsize=8.5)
    ax.set_ylim(floor, 0.915)
    ax.set_ylabel("test accuracy, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "y")
    ax.set_title(f"Which inputs matter  (the axis starts at {floor})", loc="left", fontsize=11, color=TEXT)
    save(fig, output)


def plot_generalize(runs: pd.DataFrame, output: Path) -> None:
    """Heatmaps of test AUROC: training set (rows) by test dataset (columns), one per model."""
    models = [model for model in ("gru", "cnn") if model in set(runs["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models) + 2, 6), squeeze=False, sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, model in zip(axes[0], models):
        own = runs[runs["model"] == model].copy()
        own["train"] = own["name"].str.split("_", n=1).str[1].fillna("salzburg+berlin")
        columns = [f"{d}_stream_auroc" for d in DATASETS]
        matrix = own.groupby("train", sort=False)[columns].mean()
        matrix.columns = DATASETS
        image = ax.imshow(matrix.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.8 else TEXT)
        ax.set_xticks(range(len(DATASETS)), DATASETS, rotation=30, ha="right")
        ax.set_yticks(range(len(matrix)), [t.replace("all-", "all but ") for t in matrix.index])
        ax.set_xlabel("tested on", color=MUTED)
        if ax is axes[0][0]:
            ax.set_ylabel("trained on", color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{NAMES[model]}: streaming AUROC", loc="left", fontsize=11, color=TEXT)
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.6, label="AUROC (0.5 = guessing)")
    save(fig, output, tight=False)


def plot_learnability(runs: pd.DataFrame, output: Path) -> None:
    """Each dataset's own test AUROC (trained on itself) against how closely its throughput follows SINR."""
    stats = describe(LABELLED_ROOT).set_index("dataset").loc[DATASETS]  # not the "irish (download)" subset row
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for model, marker in (("cnn", "s"), ("gru", "o")):  # GRU on top where they coincide
        own = runs[runs["model"] == model]
        x, y = [], []
        for dataset in stats.index:
            rows = own[own["name"] == f"{model}_{dataset}"]
            x.append(stats.loc[dataset, "sinr_tput_corr"])
            y.append(rows[f"{dataset}_stream_auroc"].mean())
        ax.plot(x, y, marker, color=COLORS[model], markersize=9, markeredgecolor="white", markeredgewidth=1.5,
                label=NAMES[model], linestyle="none")
        if model == "gru":
            for dataset, xi, yi in zip(stats.index, x, y):
                ax.annotate(dataset, (xi, yi), xytext=(8, -3), textcoords="offset points", fontsize=9, color=TEXT)
    ax.axhline(0.5, color="#c2c2c2", linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate("guessing", (1, 0.5), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("rank correlation of SINR and downlink throughput in the dataset", color=MUTED)
    ax.set_ylabel("streaming AUROC, trained and tested on it", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "y")
    ax.set_title("A dataset is learnable when its throughput follows the radio link", loc="left", fontsize=11,
                 color=TEXT)
    save(fig, output)


def plot_lookahead(runs: pd.DataFrame, output: Path, run_root: Path) -> None:
    runs = add_accuracy(runs, run_root)
    runs = runs.assign(ahead=runs["name"].str.extract(r"ahead(\d+)s", expand=False).astype(float).fillna(20).astype(int))
    aheads = sorted(runs["ahead"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (column, title) in zip(axes, [("test_accuracy", "Accuracy"), ("test_auroc", "AUROC")]):
        for model in ("gru", "cnn", "xgb", "persist"):
            own = runs[runs["model"] == model].groupby("ahead")[column].mean()
            if own.empty:
                continue
            ax.plot(own.index, own.to_numpy(), color=COLORS[model], linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model])
        ax.set_xticks(aheads)
        ax.set_xlabel("seconds ahead that the label covers", color=MUTED)
        ax.set_title(f"{title} (higher is better)", loc="left", fontsize=10, color=TEXT)
        style(ax, "y")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("How far ahead we predict", x=0.01, ha="left", fontsize=11, color=TEXT)
    save(fig, output)


def plot_windows(runs: pd.DataFrame, output: Path, run_root: Path) -> None:
    runs = add_accuracy(runs, run_root)
    runs = runs.assign(window=runs["name"].str.extract(r"window(\d+)", expand=False).astype(float).fillna(40))
    compare = add_accuracy(existing(pd.read_csv(run_root.parent / "compare.csv"), run_root), run_root)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model in ("gru", "cnn", "xgb"):
        own = runs[runs["model"] == model].groupby("window")["test_accuracy"].agg(["mean", "min", "max"])
        if own.empty:
            continue
        ax.fill_between(own.index, own["min"], own["max"], color=COLORS[model], alpha=0.15, linewidth=0)
        ax.plot(own.index, own["mean"], color=COLORS[model], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model])
    persist = compare.groupby("name")["test_accuracy"].mean()["persist"]
    baseline_lines(ax, {f"Naive\n{persist:.3f}": persist})
    ax.set_xticks(sorted(runs["window"].unique()))
    ax.set_xlabel("seconds of history the model sees", color=MUTED)
    ax.set_ylabel("test accuracy, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "y")
    ax.set_title("How much history is needed", loc="left", fontsize=11, color=TEXT)
    save(fig, output)


def plot_sizes(root: Path, output: Path) -> None:
    """Test accuracy against parameter count, from size_sweep, size_match and compare (same runs, any table)."""
    tables = [root / f"{name}.csv" for name in ("size_sweep", "size_match", "compare")]
    if not all(table.exists() for table in tables):
        print("skipped sizes.png: run experiments.py size_sweep, size_match and compare first")
        return
    runs = existing(pd.concat([pd.read_csv(table) for table in tables]).drop_duplicates(["name", "seed"]), root / "runs")
    runs = add_accuracy(runs.reset_index(drop=True), root / "runs")
    runs = runs[runs["model"].isin(["gru", "cnn"]) & ~runs["name"].str.contains("radio")]
    runs["parameters"] = [
        json.loads((root / "runs" / f"{name}_s{seed}" / "summary.json").read_text())["parameters"]
        for name, seed in zip(runs["name"], runs["seed"])
    ]
    references = add_accuracy(existing(pd.read_csv(root / "compare.csv"), root / "runs"), root / "runs").groupby("name")["test_accuracy"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model in ("gru", "cnn"):
        own = runs[runs["model"] == model].groupby("parameters")["test_accuracy"].agg(["mean", "min", "max"])
        ax.fill_between(own.index, own["min"], own["max"], color=COLORS[model], alpha=0.15, linewidth=0)
        ax.plot(own.index, own["mean"], color=COLORS[model], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model])
    for model in ("xgb", "logreg"):
        ax.axhline(references[model], color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(NAMES[model], (1, references[model]), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", ha="right", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters", color=MUTED)
    ax.set_ylabel("test accuracy, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.12))
    style(ax, "y")
    ax.set_title("How small the networks can be", loc="left", fontsize=11, color=TEXT)
    save(fig, output)


def plot_applications(runs: pd.DataFrame, output: Path, run_root: Path) -> None:
    """Test accuracy per label for the main models and baselines, from test_predictions.npz; also writes a CSV."""
    rows = []
    for _, run in runs[runs["name"].isin(["gru", "cnn", "xgb", "persist"])].iterrows():
        f = np.load(run_root / f"{run['name']}_s{run['seed']}" / "test_predictions.npz")
        for i, label in enumerate(LABELS):
            known = ~np.isnan(f["labels"][:, i])
            y, p = f["labels"][known, i], f["probs"][known, i]
            rows.append({"output": label, "model": run["model"], "positive_rate": y.mean(),
                         "accuracy": np.mean((p >= 0.5) == (y == 1))})
    table = pd.DataFrame(rows).groupby(["output", "model"], sort=False).mean()
    table.round(3).to_csv(output.with_suffix(".csv"))

    per_seed = pd.DataFrame(rows).groupby(["output", "model"], sort=False)["accuracy"].agg(["min", "max"])
    floor = 0.65  # the labels range from 0.69 to 0.98; from 0 the differences between models would not show
    models = ["gru", "cnn", "xgb", "persist"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(LABELS))
    width = 0.2
    for k, model in enumerate(models):
        offset = (k - (len(models) - 1) / 2) * width
        values = table.xs(model, level="model").reindex(LABELS)["accuracy"]
        spread_ = per_seed.xs(model, level="model").reindex(LABELS)
        ax.bar(x + offset, values - floor, bottom=floor, width=width - 0.03, color=COLORS[model], label=NAMES[model],
               edgecolor="white", linewidth=1)
        ax.vlines(x + offset, spread_["min"], spread_["max"], color=TEXT, linewidth=1)
    rates = table.xs("gru", level="model").reindex(LABELS)["positive_rate"]
    ax.set_xticks(x, [f"{label.replace('_', ' ')}\n{rate:.0%} are 1" for label, rate in zip(LABELS, rates)],
                  fontsize=8.5)
    for xi in x[:-1]:
        ax.axvline(xi + 0.5, color=GRID, linewidth=0.8)
    ax.set_ylim(floor, 1.0)
    ax.set_ylabel("test accuracy, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9, ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    style(ax, "y")
    ax.set_title(f"By application and resolution  (the axis starts at {floor}; networks and XGBoost: radio inputs)",
                 loc="left", fontsize=11, color=TEXT, pad=26)
    save(fig, output)


def save(fig: plt.Figure, output: Path, tight: bool = True) -> None:
    if tight:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


PLOTS = {"inputs": "input_ablation", "generalize": "generalize", "lookahead": "lookahead_scores",
         "windows": "history_length"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=PROJECT_ROOT / "runs" / "experiments",
                        help="folder of experiments.py (default: runs/experiments/)")
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "results" / "figures",
                        help="figure folder (default: results/figures/)")
    args = parser.parse_args()
    run_root = args.input / "runs"
    plots = {"input_ablation": lambda runs, out: plot_inputs(runs, out, run_root),
             "generalize": plot_generalize,
             "lookahead_scores": lambda runs, out: plot_lookahead(runs, out, run_root),
             "history_length": lambda runs, out: plot_windows(runs, out, run_root)}
    extra = {"generalize": ("learnability", plot_learnability)}
    compare = args.input / "compare.csv"
    if compare.exists():
        plot_applications(existing(pd.read_csv(compare), run_root), args.output / "accuracy_per_label.png", run_root)
    for experiment, name in PLOTS.items():
        plot = plots[name]
        table = args.input / f"{experiment}.csv"
        if table.exists():
            plot(existing(pd.read_csv(table), run_root), args.output / f"{name}.png")
            if experiment in extra:
                extra_name, extra_plot = extra[experiment]
                extra_plot(existing(pd.read_csv(table), run_root), args.output / f"{extra_name}.png")
        else:
            print(f"skipped {name}.png: run experiments.py {experiment} first")
    plot_sizes(args.input, args.output / "sizes.png")


if __name__ == "__main__":
    main()
