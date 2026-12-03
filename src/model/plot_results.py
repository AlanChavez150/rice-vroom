"""Figures for the report, from the tables that experiments.py writes to runs/experiments/.

    python src/model/plot_results.py

Writes to results/figures/ (kept in git, so the README can show them), one figure per experiment that has been run:

    models.png          AUROC and Brier skill of every model, radio inputs and with past throughput (compare)
    inputs.png          input ablation: each radio indicator left out, throughput alone or added (inputs)
    generalize.png      train on one dataset or a combination, test on each dataset (generalize)
    learnability.png    each dataset's own AUROC against how closely its throughput follows the signal
    lookahead.png       AUROC against how far ahead the labels look (lookahead)
    windows.png         AUROC against how many seconds of history the models see (windows)
    applications.png    AUROC of each application and resolution, and applications.csv with the numbers (compare)

Dots are the mean over the seeds; the horizontal lines span the seeds.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from dataset import LABELLED_ROOT, PROJECT_ROOT, describe  # noqa: E402
from schema import DATASETS  # noqa: E402

# One colour per model in every figure (categorical slots of the reference palette, in order).
COLORS = {"gru": "#257de0", "cnn": "#f47230", "xgb": "#00b894", "logreg": "#f2a600", "persist": "#ee7fac"}
NAMES = {"gru": "GRU", "cnn": "1D CNN", "xgb": "XGBoost", "logreg": "Logistic regression", "persist": "Persistence"}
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


def plot_models(runs: pd.DataFrame, output: Path) -> None:
    names = {name: f"{NAMES[model]}" + (" + past throughput" if "radio+dl" in name else "")
             for name, model in runs.groupby("name", sort=False)["model"].first().items()}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (column, title) in zip(axes, [("test_auroc", "AUROC (higher is better)"),
                                          ("test_brier_skill", "Brier skill (higher is better)")]):
        table = spread(runs, column).sort_values("mean", ascending=False)
        if ax is axes[0]:
            order = table.index
        dot_rows(ax, table.loc[order], [names[name] for name in order])
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    fig.suptitle("Models on the Salzburg + Berlin test drives (radio inputs unless noted)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    save(fig, output)


def plot_inputs(runs: pd.DataFrame, output: Path) -> None:
    label = {"radio": "RSRP, RSRQ, SINR, RSSI", "radio+dl": "radio + past throughput", "dl": "past throughput only"}
    runs = runs.assign(inputs=runs["name"].str.split("_", n=1).str[1].fillna("radio"))
    settings = list(dict.fromkeys(runs["inputs"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(settings))[::-1]
    for offset, model in zip((0.15, -0.15), ("gru", "cnn")):
        own = runs[runs["model"] == model].groupby("inputs")["test_auroc"].agg(["mean", "min", "max"])
        own = own.reindex(settings)
        ax.hlines(y + offset, own["min"], own["max"], color=COLORS[model], linewidth=2)
        ax.plot(own["mean"], y + offset, "o", color=COLORS[model], markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=NAMES[model])
    ax.set_yticks(y, [label.get(s, s.replace("radio-", "radio without ")) for s in settings])
    ax.set_xlabel("test AUROC, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    ax.set_title("Which inputs matter", loc="left", fontsize=11, color=TEXT)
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
    stats = describe(LABELLED_ROOT).set_index("dataset")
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


def plot_lookahead(runs: pd.DataFrame, output: Path) -> None:
    runs = runs.assign(ahead=runs["name"].str.extract(r"ahead(\d+)s", expand=False).astype(float).fillna(20).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (column, title) in zip(axes, [("test_auroc", "AUROC"), ("test_brier_skill", "Brier skill")]):
        for model in ("gru", "cnn", "persist"):
            own = runs[runs["model"] == model].groupby("ahead")[column].mean()
            ax.plot(own.index, own.to_numpy(), color=COLORS[model], linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model])
        ax.set_xticks(sorted(runs["ahead"].unique()))
        ax.set_xlabel("seconds ahead that the label covers", color=MUTED)
        ax.set_title(f"{title} (higher is better)", loc="left", fontsize=10, color=TEXT)
        style(ax, "y")
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, output)


def plot_windows(runs: pd.DataFrame, output: Path) -> None:
    runs = runs.assign(window=runs["name"].str.extract(r"window(\d+)", expand=False).astype(float).fillna(40))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model in ("gru", "cnn"):
        own = runs[runs["model"] == model].groupby("window")["test_auroc"].agg(["mean", "min", "max"])
        ax.fill_between(own.index, own["min"], own["max"], color=COLORS[model], alpha=0.15, linewidth=0)
        ax.plot(own.index, own["mean"], color=COLORS[model], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model])
    ax.set_xticks(sorted(runs["window"].unique()))
    ax.set_xlabel("seconds of history the model sees", color=MUTED)
    ax.set_ylabel("test AUROC, Salzburg + Berlin", color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "y")
    ax.set_title("How much history is needed", loc="left", fontsize=11, color=TEXT)
    save(fig, output)


def plot_applications(runs: pd.DataFrame, output: Path, run_root: Path) -> None:
    """Test AUROC per label for the main models, from their test_metrics.csv; also writes the numbers as CSV."""
    rows = []
    for _, run in runs[runs["name"].isin(["gru", "cnn", "xgb", "persist"])].iterrows():
        metrics = pd.read_csv(run_root / f"{run['name']}_s{run['seed']}" / "test_metrics.csv")
        metrics = metrics[(metrics["dataset"] == "all") & (metrics["output"] != "macro")]
        rows.append(metrics.assign(model=run["model"]))
    table = pd.concat(rows).groupby(["output", "model"], sort=False)[["positive_rate", "auroc", "brier_skill"]].mean()
    table.round(3).to_csv(output.with_suffix(".csv"))

    labels = list(dict.fromkeys(table.index.get_level_values("output")))
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(labels))[::-1]
    for model in ("gru", "cnn", "xgb", "persist"):
        values = table.xs(model, level="model").reindex(labels)["auroc"]
        ax.plot(values, y, "o", color=COLORS[model], markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=NAMES[model])
    rates = table.xs("gru", level="model").reindex(labels)["positive_rate"]
    ax.set_yticks(y, [f"{label.replace('_', ' ')}  ({rate:.0%} are 1)" for label, rate in zip(labels, rates)])
    ax.set_xlabel("test AUROC, Salzburg + Berlin (radio inputs)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    ax.set_title("By application and resolution", loc="left", fontsize=11, color=TEXT)
    save(fig, output)


def save(fig: plt.Figure, output: Path, tight: bool = True) -> None:
    if tight:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output}")


PLOTS = {"compare": ("models", plot_models), "inputs": ("inputs", plot_inputs),
         "generalize": ("generalize", plot_generalize), "lookahead": ("lookahead", plot_lookahead),
         "windows": ("windows", plot_windows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=PROJECT_ROOT / "runs" / "experiments",
                        help="folder of experiments.py (default: runs/experiments/)")
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "results" / "figures",
                        help="figure folder (default: results/figures/)")
    args = parser.parse_args()
    extra = {"generalize": ("learnability", plot_learnability),
             "compare": ("applications", lambda runs, out: plot_applications(runs, out, args.input / "runs"))}
    for experiment, (name, plot) in PLOTS.items():
        table = args.input / f"{experiment}.csv"
        if table.exists():
            plot(pd.read_csv(table), args.output / f"{name}.png")
            if experiment in extra:
                extra_name, extra_plot = extra[experiment]
                extra_plot(pd.read_csv(table), args.output / f"{extra_name}.png")
        else:
            print(f"skipped {name}.png: run experiments.py {experiment} first")


if __name__ == "__main__":
    main()
