"""Poster versions of the README figures: compact, large text, one value per model, persistence called "Naive".

    python src/model/poster.py

Reads the same runs as plot_results.py, loss_study.py, plot_throughput.py and plot_history.py, and writes to
results/figures/for_poster/ at 300 dpi:

    models.png             one accuracy bar per model: naive rule, logistic regression, and XGBoost, 1D CNN and GRU
                           with past downlink throughput (the best inputs); replaces the results table
    accuracy_by_label.png  accuracy per application and resolution
    inputs.png             which inputs matter
    generalize.png         train on one dataset or a mix, test on each
    learnability.png       learnability against how closely throughput follows SINR
    throughput.png         downlink throughput per second and per drive
    windows.png            accuracy against seconds of history
    lookahead.png          accuracy and AUROC against how far ahead the labels look
    sizes.png              accuracy against the number of parameters
    loss.png               weighted loss against a raised threshold
    loss_curves_26k.png    learning curves of the two networks

Every value is the mean over the seeds; the seed ranges are in the README figures.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import loss_study  # noqa: E402
import plot_throughput as tput  # noqa: E402
from dataset import LABELLED_ROOT, PROJECT_ROOT, describe  # noqa: E402
from plot_results import BLUES, COLORS, GRID, MUTED, TEXT, add_accuracy, existing  # noqa: E402
from schema import DATASETS, LABELS  # noqa: E402
from tables import run_scores  # noqa: E402

OUT = PROJECT_ROOT / "results" / "figures" / "for_poster"
ROOT = PROJECT_ROOT / "runs" / "experiments"
RUNS = ROOT / "runs"
NAMES = {"gru": "GRU", "cnn": "1D CNN", "xgb": "XGBoost", "logreg": "Logistic regression", "persist": "Naive"}
DATASET_NAMES = {"salzburg": "Salzburg", "berlin": "Berlin", "nordicdat": "NordicDat", "irish": "Irish",
                 "vienna": "Vienna"}
SMALL = 14  # annotations; everything else uses the rcParams below

plt.rcParams.update({
    "font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 16, "axes.titlelocation": "left", "axes.titlecolor": TEXT, "axes.labelcolor": MUTED,
    "legend.frameon": False, "lines.linewidth": 2.5, "lines.markersize": 9,
})


def style(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED)


def line(ax, x, y, model, **kwargs):
    ax.plot(x, y, color=COLORS[model], marker="o", markeredgecolor="white", markeredgewidth=1.5,
            label=NAMES[model], **kwargs)


def reference(ax, value: float, text: str, where: str = "right") -> None:
    """Dotted horizontal line with its label just above it, at the left or right end of the axis."""
    ax.axhline(value, color=MUTED, linewidth=1.2, linestyle=":")
    if where == "outside":  # beside the axis, for plots whose bars would hide the label
        ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=SMALL, color=MUTED)
        return
    x, ha, dx = (0.01, "left", 2) if where == "left" else (0.99, "right", -2)
    ax.annotate(text, (x, value), xycoords=("axes fraction", "data"), xytext=(dx, 3), textcoords="offset points",
                ha=ha, va="bottom", fontsize=SMALL, color=MUTED)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def compare_runs() -> pd.DataFrame:
    return add_accuracy(existing(pd.read_csv(ROOT / "compare.csv"), RUNS), RUNS)


def table(name: str) -> pd.DataFrame:
    return add_accuracy(existing(pd.read_csv(ROOT / f"{name}.csv"), RUNS), RUNS)


# --------------------------------------------------------------------------------------------------- figures


def plot_models() -> None:
    bars = [("persist", "persist", "Naive"), ("logreg", "logreg", "Logistic\nregression"),
            ("xgb_radio+dl", "xgb", "XGBoost"), ("cnn_radio+dl", "cnn", "1D CNN"), ("gru_radio+dl", "gru", "GRU")]
    floor = 0.80
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for i, (name, key, label) in enumerate(bars):
        value = run_scores(RUNS, name)["acc"].mean()
        ax.bar(i, value - floor, bottom=floor, width=0.68, color=COLORS[key])
        ax.annotate(f"{value:.3f}", (i, value), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontweight="bold", color=TEXT)
    ax.set_xticks(range(len(bars)), [label for *_, label in bars], color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(floor, 0.925)
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Accuracy on the test drives  (axis from {floor:.2f})")
    style(ax)
    save(fig, "models.png")


def plot_accuracy_by_label() -> None:
    rows = []
    for _, run in compare_runs().query("name in ['gru', 'cnn', 'xgb', 'persist']").iterrows():
        f = np.load(RUNS / f"{run['name']}_s{run['seed']}" / "test_predictions.npz")
        for i, label in enumerate(LABELS):
            known = ~np.isnan(f["labels"][:, i])
            y, p = f["labels"][known, i], f["probs"][known, i]
            rows.append({"label": label, "model": run["model"], "share": y.mean(),
                         "accuracy": np.mean((p >= 0.5) == (y == 1))})
    means = pd.DataFrame(rows).groupby(["label", "model"]).mean()
    models, floor, width = ["gru", "cnn", "xgb", "persist"], 0.65, 0.2
    fig, ax = plt.subplots(figsize=(12, 5.0))
    x = np.arange(len(LABELS))
    for k, model in enumerate(models):
        values = means.xs(model, level="model").reindex(LABELS)["accuracy"]
        ax.bar(x + (k - 1.5) * width, values - floor, bottom=floor, width=width - 0.03, color=COLORS[model],
               label=NAMES[model])
    share = means.xs("gru", level="model").reindex(LABELS)["share"]
    ax.set_xticks(x, [f"{label.split('_')[1].replace('k', 'K')}\n{s:.0%}" for label, s in zip(LABELS, share)],
                  color=TEXT)
    ax.tick_params(axis="x", length=0)
    for i, app in enumerate(["Streaming", "Video call", "Remote piloting"]):
        ax.annotate(app, (3 * i + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -62),
                    textcoords="offset points", ha="center", va="top", fontweight="bold", color=TEXT)
        if i:
            ax.axvline(3 * i - 0.5, color="#c2c2c2", linewidth=1)
    ax.set_ylim(floor, 1.0)
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2, columnspacing=1.4)
    ax.set_title(f"Accuracy per application  (axis from {floor})", pad=40)
    ax.annotate("% = share of test windows in which the application was supported", (0, 0),
                xycoords="axes fraction", xytext=(0, -100), textcoords="offset points", fontsize=SMALL, color=MUTED)
    style(ax)
    save(fig, "accuracy_by_label.png")


def plot_inputs() -> None:
    runs = table("inputs")
    runs = runs.assign(inputs=runs["name"].str.split("_", n=1).str[1].fillna("radio"))
    settings = {"radio": "all 4\nradio", "radio-RSRP": "no\nRSRP", "radio-RSRQ": "no\nRSRQ", "radio-SINR": "no\nSINR",
                "radio-RSSI": "no\nRSSI", "dl": "past DL\nonly", "radio+dl": "radio +\npast DL"}
    references = compare_runs().groupby("name")["test_accuracy"].mean()
    floor, width = 0.82, 0.38
    fig, ax = plt.subplots(figsize=(13, 5.0))
    x = np.arange(len(settings))
    for offset, model in ((-width / 2, "gru"), (width / 2, "cnn")):
        values = runs[runs["model"] == model].groupby("inputs")["test_accuracy"].mean().reindex(list(settings))
        ax.bar(x + offset, values - floor, bottom=floor, width=width - 0.03, color=COLORS[model], label=NAMES[model])
        for xi, value in zip(x + offset, values):
            ax.annotate(f"{value:.3f}"[1:], (xi, value), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=SMALL - 2, color=MUTED)
    reference(ax, references["xgb"], f"XGBoost,\nradio {references['xgb']:.3f}", where="outside")
    reference(ax, references["persist"], f"Naive\n{references['persist']:.3f}", where="outside")
    ax.set_xticks(x, list(settings.values()), color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(floor, 0.92)
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2)
    ax.set_title(f"Which inputs matter  (axis from {floor})", pad=40)
    style(ax)
    save(fig, "inputs.png")


def plot_generalize() -> None:
    runs = existing(pd.read_csv(ROOT / "generalize.csv"), RUNS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for ax, model in zip(axes, ("gru", "cnn")):
        own = runs[runs["model"] == model].copy()
        own["train"] = own["name"].str.split("_", n=1).str[1].fillna("salzburg+berlin")
        matrix = own.groupby("train", sort=False)[[f"{d}_stream_auroc" for d in DATASETS]].mean()
        image = ax.imshow(matrix.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=SMALL,
                    color="white" if value > 0.8 else TEXT)
        ax.set_xticks(range(len(DATASETS)), [DATASET_NAMES[d] for d in DATASETS], rotation=30, ha="right")
        names = []
        for t in matrix.index:
            for key, value in DATASET_NAMES.items():
                t = t.replace(key, value)
            names.append(t.replace("all-", "all but ").replace("all", "All", 1) if t.startswith("all") else t)
        ax.set_yticks(range(len(matrix)), names)
        ax.set_xlabel("tested on")
        ax.tick_params(length=0, colors=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(NAMES[model])
    axes[0].set_ylabel("trained on")
    bar = fig.colorbar(image, ax=axes.tolist(), shrink=0.7, pad=0.02)
    bar.set_label("streaming AUROC  (0.5 = guessing)", color=MUTED)
    bar.ax.tick_params(colors=MUTED)
    bar.outline.set_visible(False)
    save(fig, "generalize.png")


def plot_learnability() -> None:
    runs = existing(pd.read_csv(ROOT / "generalize.csv"), RUNS)
    stats = describe(LABELLED_ROOT).set_index("dataset").loc[DATASETS]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for model, marker in (("cnn", "s"), ("gru", "o")):
        own = runs[runs["model"] == model]
        x = [stats.loc[d, "sinr_tput_corr"] for d in stats.index]
        y = [own.loc[own["name"] == f"{model}_{d}", f"{d}_stream_auroc"].mean() for d in stats.index]
        ax.plot(x, y, marker, color=COLORS[model], markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model],
                linestyle="none", markersize=11)
        if model == "gru":
            for d, xi, yi in zip(stats.index, x, y):
                left = d == "berlin"
                ax.annotate(DATASET_NAMES[d], (xi, yi), xytext=(-11 if left else 11, 0), textcoords="offset points",
                            ha="right" if left else "left", va="center", color=TEXT)
    ax.axhline(0.5, color="#c2c2c2", linewidth=1.2, linestyle=(0, (3, 3)))
    ax.annotate("guessing", (0.99, 0.5), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=SMALL, color=MUTED)
    ax.set_xlim(-0.05, 1.12)
    ax.set_xlabel("SINR–throughput rank correlation")
    ax.set_ylabel("streaming AUROC")
    ax.legend(loc="upper left")
    ax.set_title("Learnable when throughput follows SINR")
    style(ax)
    save(fig, "learnability.png")


def plot_throughput() -> None:
    drives = tput.load(LABELLED_ROOT)
    colors, floor = tput.COLORS, tput.FLOOR
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1.1]})
    rng = np.random.default_rng(0)
    ticks = []
    for i, name in enumerate(tput.DATASETS):
        seconds = np.sort(np.clip(np.concatenate(drives[name]), floor, None))
        left.plot(seconds, np.arange(1, len(seconds) + 1) / len(seconds), color=colors[i], label=DATASET_NAMES[name])
        per_drive = np.clip([np.median(d) for d in drives[name] if len(d)], floor, None)
        right.scatter(i + rng.uniform(-0.28, 0.28, len(per_drive)), per_drive, s=16, color=colors[i], alpha=0.55,
                      linewidths=0)
        right.hlines(np.median(per_drive), i - 0.36, i + 0.36, color=TEXT, linewidth=2)
        ticks.append(f"{DATASET_NAMES[name]}\n({len(per_drive)})")
    left.set_xscale("log")
    left.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    left.set_xlabel("downlink throughput in one second (Mbps)")
    left.set_ylabel("share of seconds at or below")
    left.set_ylim(0, 1.01)
    left.set_title("Per second")
    style(left, "both")
    right.set_yscale("log")
    right.set_xticks(range(len(ticks)), ticks, color=TEXT, fontsize=SMALL)
    right.tick_params(axis="x", length=0)
    right.set_ylabel("median of the drive (Mbps)")
    right.set_title("Per drive  (bar = median; drives in brackets)")
    style(right)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=5, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.4)
    fig.text(0.01, -0.03, f"Idle seconds are drawn at {floor} Mbps. Berlin: only the 17 of 58 drives with a downlink "
             "measurement.", fontsize=SMALL, color=MUTED)
    fig.tight_layout()
    save(fig, "throughput.png")


def plot_windows() -> None:
    runs = table("windows")
    runs = runs.assign(window=runs["name"].str.extract(r"window(\d+)", expand=False).astype(float).fillna(40))
    naive = compare_runs().groupby("name")["test_accuracy"].mean()["persist"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model in ("gru", "cnn", "xgb"):
        own = runs[runs["model"] == model].groupby("window")["test_accuracy"].mean()
        line(ax, own.index, own.to_numpy(), model)
    reference(ax, naive, f"Naive  {naive:.3f}")
    ax.set_xticks(sorted(runs["window"].unique()))
    ax.set_xlabel("seconds of history")
    ax.set_ylabel("test accuracy")
    ax.legend(loc="center right")
    ax.set_title("How much history is needed")
    style(ax)
    save(fig, "windows.png")


def plot_lookahead() -> None:
    runs = table("lookahead")
    runs = runs.assign(ahead=runs["name"].str.extract(r"ahead(\d+)s", expand=False).astype(float).fillna(20))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (column, title) in zip(axes, [("test_accuracy", "Accuracy"), ("test_auroc", "AUROC")]):
        for model in ("gru", "cnn", "xgb", "persist"):
            own = runs[runs["model"] == model].groupby("ahead")[column].mean()
            line(ax, own.index, own.to_numpy(), model)
        ax.set_xticks(sorted(runs["ahead"].unique()))
        ax.set_xlabel("seconds ahead the label covers")
        ax.set_title(title)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    save(fig, "lookahead.png")


def plot_sizes() -> None:
    runs = existing(pd.concat([pd.read_csv(ROOT / f"{t}.csv") for t in ("size_sweep", "size_match", "compare")])
                    .drop_duplicates(["name", "seed"]), RUNS)
    runs = add_accuracy(runs.reset_index(drop=True), RUNS)
    runs = runs[runs["model"].isin(["gru", "cnn"]) & ~runs["name"].str.contains("radio")].copy()
    runs["parameters"] = [json.loads((RUNS / f"{n}_s{s}" / "summary.json").read_text())["parameters"]
                          for n, s in zip(runs["name"], runs["seed"])]
    references = compare_runs().groupby("name")["test_accuracy"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model in ("gru", "cnn"):
        own = runs[runs["model"] == model].groupby("parameters")["test_accuracy"].mean()
        line(ax, own.index, own.to_numpy(), model)
    reference(ax, references["xgb"], "XGBoost", where="left")
    reference(ax, references["logreg"], "Logistic regression", where="right")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("test accuracy")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.1))
    ax.set_title("How small the networks can be")
    style(ax)
    save(fig, "sizes.png")


def plot_loss() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, model in zip(axes, ["gru", "cnn"]):
        plain = loss_study.load(RUNS, model)
        curve = [loss_study.mean_rates(plain, t) for t in np.linspace(0.02, 0.98, 97)]
        ax.plot([c["missed"] for c in curve], [c["fpr"] for c in curve], color=COLORS[model],
                label="plain loss, threshold varied")
        for cost in loss_study.COSTS:
            raised = loss_study.mean_rates(plain, cost / (cost + 1))
            ax.plot(raised["missed"], raised["fpr"], loss_study.MARKERS[cost], color=COLORS[model], markersize=10,
                    markeredgecolor="white", markeredgewidth=1.5)
            if cost > 1:
                weighted = loss_study.mean_rates(loss_study.load(RUNS, f"{model}_fpcost{cost}"), 0.5)
                ax.plot(weighted["missed"], weighted["fpr"], loss_study.MARKERS[cost], color=TEXT, markersize=11,
                        markerfacecolor="none", markeredgewidth=1.8)
            ax.annotate(f"k = {cost}", (raised["missed"], raised["fpr"]), xytext=(10, 6), textcoords="offset points",
                        fontsize=SMALL, color=MUTED)
        ax.plot([], [], "o", color=MUTED, label="plain loss, threshold k / (k+1)")
        ax.plot([], [], "o", color=TEXT, markerfacecolor="none", label="weighted loss (cost k), threshold 0.5")
        ax.set_title(NAMES[model])
        ax.set_xlabel("missed (1s answered \"no\")")
        style(ax, "both")
    axes[0].set_ylabel("false \"supported\"\n(0s answered \"yes\")")
    handles, labels = axes[0].get_legend_handles_labels()
    labels[0] = "plain loss, any threshold"
    handles[0] = plt.Line2D([], [], color=MUTED)
    fig.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=SMALL,
               handlelength=1.4)
    fig.tight_layout()
    save(fig, "loss.png")


def plot_loss_curves() -> None:
    short = PROJECT_ROOT / "runs" / "short_epochs"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    curves = [("train_eval_loss", "train", COLORS["gru"], "-"), ("val_loss", "validation", COLORS["cnn"], "-"),
              ("test_loss", "test", COLORS["xgb"], "-")]
    for ax, (run, title) in zip(axes, [("cnn_3blocks_16", "1D CNN"), ("gru_48units", "GRU")]):
        history = pd.read_csv(short / run / "history.csv")
        summary = json.loads((short / run / "summary.json").read_text())
        if (short / run / "first_epoch.csv").exists():
            first = pd.read_csv(short / run / "first_epoch.csv")
            history = pd.concat([first[first["epoch"] < 1], history], ignore_index=True)
        for column, label, color, dash in curves:
            points = history[["epoch", column]].dropna()
            ax.plot(points["epoch"], points[column], color=color, linestyle=dash, linewidth=2, label=label)
        ax.axvline(summary["best_epoch"], color=MUTED, linewidth=1.2, linestyle=":")
        ax.annotate(f"saved\n(epoch {summary['best_epoch']})", (summary["best_epoch"], 1),
                    xycoords=("data", "axes fraction"), xytext=(-5, -4), textcoords="offset points", ha="right",
                    va="top", fontsize=SMALL, color=MUTED)
        ax.set_title(title)
        ax.set_xlabel("epoch (20,000 windows each)")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        style(ax)
    axes[0].set_ylabel("cross-entropy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    save(fig, "loss_curves_26k.png")


def main() -> None:
    for plot in (plot_models, plot_accuracy_by_label, plot_inputs, plot_generalize, plot_learnability,
                 plot_throughput, plot_windows, plot_lookahead, plot_sizes, plot_loss, plot_loss_curves):
        plot()


if __name__ == "__main__":
    main()
