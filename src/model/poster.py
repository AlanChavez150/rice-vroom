"""Poster versions of the README figures: compact, large text, one value per model, persistence called "Naive".

    python src/model/poster.py

Reads the same runs as plot_results.py, loss_study.py, plot_throughput.py and plot_history.py, and writes to
results/figures/poster_column/ at 300 dpi:

    models.png                  one accuracy bar per model: naive rule, logistic regression, and XGBoost, 1D CNN
                                and GRU with past downlink throughput (the best inputs)
    accuracy_by_label.png       accuracy per application and resolution
    inputs.png                  which inputs matter
    generalize_gru|cnn.png      train on one dataset or a mix, test on each
    learnability.png            learnability against how closely throughput follows SINR
    throughput_per_second.png   downlink throughput per second
    throughput_per_drive.png    median downlink throughput of each drive
    windows.png                 accuracy against seconds of history
    lookahead_accuracy|auroc.png  accuracy and AUROC against how far ahead the labels look
    sizes.png                   accuracy against the number of parameters
    loss_gru|cnn.png            weighted loss against a raised threshold
    loss_curves_gru|cnn.png     learning curves of the two networks

Every figure is one panel, one poster column wide (6.4 in, a little wider for the bar charts with many bars).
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

OUT = PROJECT_ROOT / "results" / "figures" / "poster_column"
ROOT = PROJECT_ROOT / "runs" / "experiments"
RUNS = ROOT / "runs"
NAMES = {"gru": "GRU", "cnn": "1D CNN", "xgb": "XGBoost", "logreg": "Logistic regression", "persist": "Naive"}
DATASET_NAMES = {"salzburg": "Salzburg", "berlin": "Berlin", "nordicdat": "NordicDat", "irish": "Irish",
                 "vienna": "Vienna"}
SMALL = 18  # annotations; everything else uses the rcParams below

plt.rcParams.update({
    "font.size": 22, "axes.titlesize": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "legend.fontsize": 20, "axes.titlelocation": "left", "axes.titlecolor": TEXT, "axes.labelcolor": MUTED,
    "legend.frameon": False, "lines.linewidth": 3, "lines.markersize": 11,
})
# The model bar chart keeps the smaller text it was approved with.
MODELS_TEXT = {"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 16, "ytick.labelsize": 16}


SCALE = 0.8  # every figure but the model bar chart is drawn this much smaller, so the text is larger on the poster


def size(width: float, height: float) -> tuple:
    return width * SCALE, height * SCALE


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


def align_left(fig: plt.Figure) -> None:
    """Start each title, and each legend placed above a plot, at the left edge of the y-axis label rather than at
    the axis line, so they do not stick out to the right and leave empty space there."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        if not ax.get_ylabel():  # colour bars
            continue
        left = ax.transAxes.inverted().transform((ax.yaxis.get_tightbbox(renderer).x0, 0))[0]
        ax._left_title.set_x(left)  # titles use loc="left", which matplotlib keeps in its own text object
        legend = ax.get_legend()
        if legend is not None:
            anchor = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
            if anchor.y0 > 0.9:  # above the plot
                legend.set_bbox_to_anchor((left - 0.01, anchor.y0), transform=ax.transAxes)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    align_left(fig)
    fig.savefig(OUT / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def compare_runs() -> pd.DataFrame:
    return add_accuracy(existing(pd.read_csv(ROOT / "compare.csv"), RUNS), RUNS)


def table(name: str) -> pd.DataFrame:
    return add_accuracy(existing(pd.read_csv(ROOT / f"{name}.csv"), RUNS), RUNS)


# --------------------------------------------------------------------------------------------------- figures


W, H = 4.3, 3.3  # every figure is one poster column wide; small, so the text is large on the poster


def plot_models() -> None:
    with plt.rc_context(MODELS_TEXT):
        models_bars()


def models_bars() -> None:
    W, H = 6.4, 4.6  # the size it was approved at
    bars = [("persist", "persist", "Naive"), ("logreg", "logreg", "Logistic\nregression"),
            ("xgb_radio+dl", "xgb", "XGBoost"), ("cnn_radio+dl", "cnn", "1D CNN"), ("gru_radio+dl", "gru", "GRU")]
    floor = 0.80
    fig, ax = plt.subplots(figsize=(W, H))
    for i, (name, key, label) in enumerate(bars):
        value = run_scores(RUNS, name)["acc"].mean()
        ax.bar(i, value - floor, bottom=floor, width=0.7, color=COLORS[key])
        ax.annotate(f"{value:.3f}", (i, value), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontweight="bold", color=TEXT, fontsize=15)
    ax.set_xticks(range(len(bars)), [label for *_, label in bars], color=TEXT, fontsize=14)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(floor, 0.925)
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Test accuracy  (axis from {floor:.2f})")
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
    models, floor, width = ["gru", "cnn", "xgb", "persist"], 0.65, 0.21
    fig, ax = plt.subplots(figsize=(9.0, 5.0))  # many labels: kept at full size
    x = np.arange(len(LABELS))
    for k, model in enumerate(models):
        values = means.xs(model, level="model").reindex(LABELS)["accuracy"]
        ax.bar(x + (k - 1.5) * width, values - floor, bottom=floor, width=width - 0.02, color=COLORS[model],
               label=NAMES[model])
    share = means.xs("gru", level="model").reindex(LABELS)["share"]
    ax.set_xticks(x, [f"{label.split('_')[1].replace('k', 'K')}\n{s:.0%}" for label, s in zip(LABELS, share)],
                  color=TEXT, fontsize=SMALL)
    ax.tick_params(axis="x", length=0)
    for i, app in enumerate(["Streaming", "Video call", "Remote piloting"]):
        ax.annotate(app, (3 * i + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -62),
                    textcoords="offset points", ha="center", va="top", fontweight="bold", color=TEXT, fontsize=SMALL + 1)
        if i:
            ax.axvline(3 * i - 0.5, color="#c2c2c2", linewidth=1)
    ax.set_xlim(-0.55, len(LABELS) - 0.45)
    ax.set_ylim(floor, 1.0)
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0, columnspacing=1.0,
              handletextpad=0.4)
    ax.set_title("Accuracy per application", pad=50)
    ax.annotate("% = share of test windows in which it was supported", (0, 0), xycoords="axes fraction",
                xytext=(0, -104), textcoords="offset points", fontsize=SMALL, color=MUTED)
    style(ax)
    save(fig, "accuracy_by_label.png")


def plot_inputs() -> None:
    """Square, with vertical bars; the two reference lines are named in the legend."""
    runs = table("inputs")
    runs = runs.assign(inputs=runs["name"].str.split("_", n=1).str[1].fillna("radio"))
    settings = {"radio": "all radio", "radio-RSRP": "no RSRP", "radio-RSRQ": "no RSRQ", "radio-SINR": "no SINR",
                "radio-RSSI": "no RSSI", "dl": "past DL", "radio+dl": "radio + DL"}
    references = compare_runs().groupby("name")["test_accuracy"].mean()
    floor, width = 0.82, 0.4
    fig, ax = plt.subplots(figsize=size(7.3, 5.6))
    x = np.arange(len(settings))
    for offset, model in ((-width / 2, "gru"), (width / 2, "cnn")):
        values = runs[runs["model"] == model].groupby("inputs")["test_accuracy"].mean().reindex(list(settings))
        ax.bar(x + offset, values - floor, bottom=floor, width=width - 0.03, color=COLORS[model], label=NAMES[model])
    ax.axhline(references["xgb"], color=COLORS["xgb"], linewidth=2.5, linestyle=(0, (5, 3)),
               label=f"XGBoost, radio ({references['xgb']:.3f})")
    ax.axhline(references["persist"], color=COLORS["persist"], linewidth=2.5, linestyle=(0, (1.5, 2)),
               label=f"Naive ({references['persist']:.3f})")
    ax.set_xticks(x, list(settings.values()), color=TEXT, fontsize=SMALL, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(settings) - 0.4)
    ax.set_ylim(floor, 0.912)
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.6, columnspacing=1.0,
              fontsize=SMALL)
    ax.set_title("Which inputs matter", pad=78)
    style(ax)
    save(fig, "inputs.png")


def plot_generalize() -> None:
    runs = existing(pd.read_csv(ROOT / "generalize.csv"), RUNS)
    for model in ("gru", "cnn"):
        fig, ax = plt.subplots(figsize=(W + 0.6, 1.25 * W))  # many numbers: kept at full size
        own = runs[runs["model"] == model].copy()
        own["train"] = own["name"].str.split("_", n=1).str[1].fillna("salzburg+berlin")
        matrix = own.groupby("train", sort=False)[[f"{d}_stream_auroc" for d in DATASETS]].mean()
        image = ax.imshow(matrix.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=SMALL,
                    color="white" if value > 0.8 else TEXT)
        ax.set_xticks(range(len(DATASETS)), [DATASET_NAMES[d] for d in DATASETS], rotation=40, ha="right")
        names = []
        for t in matrix.index:
            for key, value in DATASET_NAMES.items():
                t = t.replace(key, value)
            names.append(t.replace("all-", "all but ").replace("all", "All", 1) if t.startswith("all") else t)
        ax.set_yticks(range(len(matrix)), names)
        ax.set_xlabel("tested on")
        ax.set_ylabel("trained on")
        ax.tick_params(length=0, colors=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{NAMES[model]}: streaming AUROC")
        bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.03)
        bar.set_label("0.5 = guessing", color=MUTED)
        bar.ax.tick_params(colors=MUTED)
        bar.outline.set_visible(False)
        save(fig, f"generalize_{model}.png")


def plot_learnability() -> None:
    runs = existing(pd.read_csv(ROOT / "generalize.csv"), RUNS)
    stats = describe(LABELLED_ROOT).set_index("dataset").loc[DATASETS]
    fig, ax = plt.subplots(figsize=size(W + 2.6, H + 1.3))
    for model, marker in (("cnn", "s"), ("gru", "o")):
        own = runs[runs["model"] == model]
        x = [stats.loc[d, "sinr_tput_corr"] for d in stats.index]
        y = [own.loc[own["name"] == f"{model}_{d}", f"{d}_stream_auroc"].mean() for d in stats.index]
        ax.plot(x, y, marker, color=COLORS[model], markeredgecolor="white", markeredgewidth=1.5, label=NAMES[model],
                linestyle="none", markersize=11)
        if model == "gru":
            for d, xi, yi in zip(stats.index, x, y):
                offset, ha, va = {"salzburg": ((12, 0), "left", "center"), "irish": ((0, 14), "center", "bottom"),
                                  "berlin": ((-12, 0), "right", "center")}.get(d, ((12, 0), "left", "center"))
                ax.annotate(DATASET_NAMES[d], (xi, yi), xytext=offset, textcoords="offset points", ha=ha, va=va,
                            color=TEXT, fontsize=SMALL + 1)
    ax.axhline(0.5, color="#c2c2c2", linewidth=1.2, linestyle=(0, (3, 3)))
    ax.annotate("guessing", (0.99, 0.5), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=SMALL, color=MUTED)
    ax.set_xlim(-0.08, 1.2)
    ax.set_ylim(0.42, 1.0)
    ax.set_xticks([0, 0.4, 0.8], ["0", "0.4", "0.8"])
    ax.set_xlabel("SINR–throughput correlation")
    ax.set_ylabel("streaming AUROC")
    ax.legend(loc="center right")
    ax.set_title("Learnable when throughput follows SINR", fontsize=SMALL + 1)
    style(ax)
    save(fig, "learnability.png")


def plot_throughput() -> None:
    drives = tput.load(LABELLED_ROOT)
    colors, floor = tput.COLORS, tput.FLOOR
    fig, ax = plt.subplots(figsize=size(W + 0.9, H + 0.6))
    for i, name in enumerate(tput.DATASETS):
        seconds = np.sort(np.clip(np.concatenate(drives[name]), floor, None))
        ax.plot(seconds, np.arange(1, len(seconds) + 1) / len(seconds), color=colors[i], label=DATASET_NAMES[name])
    ax.set_xscale("log")
    ax.set_xlabel("throughput in 1 s (Mbps)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0, 1.01)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0, columnspacing=0.9,
              handletextpad=0.4, fontsize=SMALL)
    ax.set_title("Throughput per second", pad=78)
    ax.annotate(f"idle seconds drawn at {floor} Mbps", (0, 0), xycoords="axes fraction", xytext=(0, -84),
                textcoords="offset points", fontsize=SMALL - 1, color=MUTED)
    style(ax, "both")
    save(fig, "throughput_per_second.png")

    fig, ax = plt.subplots(figsize=size(W + 1.2, H + 0.6))
    rng = np.random.default_rng(0)
    ticks = []
    for i, name in enumerate(tput.DATASETS):
        per_drive = np.clip([np.median(d) for d in drives[name] if len(d)], floor, None)
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(per_drive)), per_drive, s=18, color=colors[i], alpha=0.55,
                   linewidths=0)
        ax.hlines(np.median(per_drive), i - 0.38, i + 0.38, color=TEXT, linewidth=2.2)
        ticks.append(f"{DATASET_NAMES[name]} ({len(per_drive)})")
    ax.set_yscale("log")
    ax.set_xticks(range(len(ticks)), ticks, color=TEXT, fontsize=SMALL, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("median (Mbps)")
    ax.set_title("Throughput per drive")
    ax.annotate("bar = median; (drives);\nBerlin: 17 of 58 drives have downlink", (0, 0), xycoords="axes fraction",
                xytext=(0, -118), va="top", textcoords="offset points", fontsize=SMALL - 1, color=MUTED)
    style(ax)
    save(fig, "throughput_per_drive.png")


def plot_windows() -> None:
    runs = table("windows")
    runs = runs.assign(window=runs["name"].str.extract(r"window(\d+)", expand=False).astype(float).fillna(40))
    naive = compare_runs().groupby("name")["test_accuracy"].mean()["persist"]
    fig, ax = plt.subplots(figsize=size(W, H))
    for model in ("gru", "cnn", "xgb"):
        own = runs[runs["model"] == model].groupby("window")["test_accuracy"].mean()
        line(ax, own.index, own.to_numpy(), model)
    reference(ax, naive, f"Naive  {naive:.3f}")
    ax.set_xticks([5, 20, 40, 60])
    ax.set_xlabel("seconds of history")
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.04, 0.98), handlelength=1.0, columnspacing=0.8,
              handletextpad=0.4, fontsize=SMALL)
    ax.set_title("How much history is needed", pad=44)
    style(ax)
    save(fig, "windows.png")


def plot_lookahead() -> None:
    runs = table("lookahead")
    runs = runs.assign(ahead=runs["name"].str.extract(r"ahead(\d+)s", expand=False).astype(float).fillna(20))
    for column, title, name, where in [("test_accuracy", "Accuracy", "lookahead_accuracy", "above"),
                                       ("test_auroc", "AUROC", "lookahead_auroc", "above")]:
        fig, ax = plt.subplots(figsize=size(W, H))
        for model in ("gru", "cnn", "xgb", "persist"):
            own = runs[runs["model"] == model].groupby("ahead")[column].mean()
            line(ax, own.index, own.to_numpy(), model)
        ax.set_xticks(sorted(runs["ahead"].unique()))
        ax.set_xlabel("look-ahead time (s)")
        ax.set_ylabel(f"test {title.lower() if title == 'Accuracy' else title}")
        if where == "above":
            ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.4, columnspacing=1.0)
            ax.set_title(f"{title} against look-ahead", pad=84)
        else:
            ax.legend(loc=where)
            ax.set_title(f"{title} against look-ahead")
        style(ax)
        save(fig, f"{name}.png")


def plot_sizes() -> None:
    runs = existing(pd.concat([pd.read_csv(ROOT / f"{t}.csv") for t in ("size_sweep", "size_match", "compare")])
                    .drop_duplicates(["name", "seed"]), RUNS)
    runs = add_accuracy(runs.reset_index(drop=True), RUNS)
    runs = runs[runs["model"].isin(["gru", "cnn"]) & ~runs["name"].str.contains("radio")].copy()
    runs["parameters"] = [json.loads((RUNS / f"{n}_s{s}" / "summary.json").read_text())["parameters"]
                          for n, s in zip(runs["name"], runs["seed"])]
    references = compare_runs().groupby("name")["test_accuracy"].mean()
    fig, ax = plt.subplots(figsize=size(W, H))
    for model in ("gru", "cnn"):
        own = runs[runs["model"] == model].groupby("parameters")["test_accuracy"].mean()
        line(ax, own.index, own.to_numpy(), model)
    reference(ax, references["xgb"], "XGBoost", where="left")
    reference(ax, references["logreg"], "Logistic regression", where="right")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("test accuracy")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.04, 0.98), handlelength=1.0, columnspacing=0.8,
              handletextpad=0.4, fontsize=SMALL)
    ax.set_title("How small the networks can be", fontsize=SMALL + 2, pad=44)
    style(ax)
    save(fig, "sizes.png")


def plot_loss() -> None:
    for model in ("gru", "cnn"):
        fig, ax = plt.subplots(figsize=size(W + 1.0, H + 0.8))
        plain = loss_study.load(RUNS, model)
        curve = [loss_study.mean_rates(plain, t) for t in np.linspace(0.02, 0.98, 97)]
        ax.plot([c["missed"] for c in curve], [c["fpr"] for c in curve], color=COLORS[model],
                label="plain loss")
        for cost in loss_study.COSTS:
            raised = loss_study.mean_rates(plain, cost / (cost + 1))
            ax.plot(raised["missed"], raised["fpr"], loss_study.MARKERS[cost], color=COLORS[model], markersize=10,
                    markeredgecolor="white", markeredgewidth=1.5)
            if cost > 1:
                weighted = loss_study.mean_rates(loss_study.load(RUNS, f"{model}_fpcost{cost}"), 0.5)
                ax.plot(weighted["missed"], weighted["fpr"], loss_study.MARKERS[cost], color=TEXT, markersize=12,
                        markerfacecolor="none", markeredgewidth=1.8)
            ax.annotate(f"k = {cost}", (raised["missed"], raised["fpr"]), xytext={5: (-14, -6), 10: (14, 6)}.get(cost, (11, 7)),
                        ha="right" if cost == 5 else "left", va="center" if cost == 5 else "baseline",
                        textcoords="offset points",
                        fontsize=SMALL, color=MUTED)
        ax.plot([], [], "o", color=COLORS[model], label="plain, threshold k/(k+1)")
        ax.plot([], [], "o", color=TEXT, markerfacecolor="none", label="weighted loss, cost k")
        ax.set_title(f"{NAMES[model]}: weighted loss vs threshold", pad=110)
        ax.set_xlabel("missed (1s answered \"no\")")
        ax.set_ylabel("false \"supported\"\n(0s answered \"yes\")")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.05), fontsize=SMALL, handlelength=1.4, labelspacing=0.3)
        style(ax, "both")
        save(fig, f"loss_{model}.png")


def plot_loss_curves() -> None:
    short = PROJECT_ROOT / "runs" / "short_epochs"
    curves = [("train_eval_loss", "train", COLORS["gru"]), ("val_loss", "validation", COLORS["cnn"]),
              ("test_loss", "test", COLORS["xgb"])]
    for run, model in [("cnn_3blocks_16", "cnn"), ("gru_48units", "gru")]:
        fig, ax = plt.subplots(figsize=size(W, H))
        history = pd.read_csv(short / run / "history.csv")
        summary = json.loads((short / run / "summary.json").read_text())
        if (short / run / "first_epoch.csv").exists():
            first = pd.read_csv(short / run / "first_epoch.csv")
            history = pd.concat([first[first["epoch"] < 1], history], ignore_index=True)
        for column, label, color in curves:
            points = history[["epoch", column]].dropna()
            ax.plot(points["epoch"], points[column], color=color, linewidth=2, label=label)
        ax.axvline(summary["best_epoch"], color=MUTED, linewidth=1.2, linestyle=":")
        ax.annotate(f"saved\n(epoch {summary['best_epoch']})", (summary["best_epoch"], 0.62),
                    xycoords=("data", "axes fraction"), xytext=(6, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=SMALL, color=MUTED)
        ax.set_title(f"{NAMES[model]}: learning curves", pad=44)
        ax.set_xlabel("epoch (20k windows)")
        ax.set_ylabel("cross-entropy")
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.04, 0.98), handlelength=1.0, columnspacing=0.8,
                  handletextpad=0.4, fontsize=SMALL)
        style(ax)
        save(fig, f"loss_curves_{model}.png")


def main() -> None:
    for old in OUT.glob("*.png"):  # names change when a figure is split; do not leave stale ones behind
        if not old.name.startswith("arch_"):
            old.unlink()
    for plot in (plot_models, plot_accuracy_by_label, plot_inputs, plot_generalize, plot_learnability,
                 plot_throughput, plot_windows, plot_lookahead, plot_sizes, plot_loss, plot_loss_curves):
        plot()


if __name__ == "__main__":
    main()
