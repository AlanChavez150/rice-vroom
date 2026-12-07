"""Learning curves: loss per epoch of one or more runs, side by side.

    python src/model/plot_history.py runs/cnn runs/gru -o runs/loss_curves.png

Each panel shows, for one run:

    train     loss on (a sample of) the training windows, measured after the epoch like the others
    train, during epoch   loss averaged while the weights changed, with dropout and RSSI masking on
    validation            the loss that picks the saved epoch (marked with a vertical line)
    test                  only if the run was trained with --track-test; never used to choose anything
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots 1-3 of the reference palette; the same measurement keeps its colour in every panel.
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CURVES = [  # column, label, colour, line style
    ("train_eval_loss", "train", COLORS["train"], "-"),
    ("train_loss", "train, during epoch", COLORS["train"], (0, (3, 2))),
    ("val_loss", "validation", COLORS["val"], "-"),
    ("test_loss", "test", COLORS["test"], "-"),
]


def plot(run_dirs: list[Path], output: Path, titles: list[str] | None = None, columns: int = 4) -> None:
    columns = min(columns, len(run_dirs))
    rows = -(-len(run_dirs) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.2 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(run_dirs):]:
        ax.set_visible(False)
    for i, (ax, run_dir) in enumerate(zip(axes.flat, run_dirs)):
        history = pd.read_csv(run_dir / "history.csv")
        summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        config = json.loads((run_dir / "config.json").read_text())

        if (run_dir / "first_epoch.csv").exists():
            # Losses recorded during epoch 1 (train.py --first-epoch-steps), drawn in front of the per-epoch ones.
            first = pd.read_csv(run_dir / "first_epoch.csv")
            history = pd.concat([first[first["epoch"] < 1], history], ignore_index=True)
        for column, label, color, style in CURVES:
            if column in history:
                points = history[["epoch", column]].dropna()  # train_loss has no value within epoch 1
                ax.plot(points["epoch"], points[column], color=color, linestyle=style, linewidth=2, label=label)
        if "best_epoch" in summary:
            ax.axvline(summary["best_epoch"], color=MUTED, linewidth=1, linestyle=":")
            ax.annotate(
                f"saved (epoch {summary['best_epoch']})",
                (summary["best_epoch"], 0),
                xycoords=("data", "axes fraction"),
                xytext=(4, 4),
                textcoords="offset points",
                color=MUTED,
                fontsize=8,
            )
        if "constant_val_loss" in summary:
            ax.axhline(summary["constant_val_loss"], color=MUTED, linewidth=1, linestyle=(0, (1, 3)))
            ax.annotate(
                "validation, predicting base rates",
                (1, summary["constant_val_loss"]),
                xycoords=("axes fraction", "data"),
                xytext=(-4, 4),
                textcoords="offset points",
                ha="right",
                color=MUTED,
                fontsize=8,
            )

        name = {"cnn": "1D CNN", "gru": "GRU", "logreg": "Logistic regression"}.get(config["model"], config["model"])
        params = f", {summary['parameters']:,} parameters" if "parameters" in summary else ""
        if titles:
            name = titles[i]
        ax.set_title(f"{name}{params}", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("epoch", color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(min(0.5, history["epoch"].min() - 0.2), history["epoch"].max() + 0.5)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)

    for row in axes:
        row[0].set_ylabel("binary cross-entropy (known labels)", color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run folders written by train.py")
    parser.add_argument("-o", "--output", type=Path, default=Path("runs/loss_curves.png"))
    parser.add_argument("--titles", nargs="+", help="one panel title per run (default: the model name)")
    parser.add_argument("--columns", type=int, default=4, help="panels per row (default: 4)")
    args = parser.parse_args()
    if args.titles and len(args.titles) != len(args.runs):
        parser.error("give one title per run")
    plot(args.runs, args.output, args.titles, args.columns)


if __name__ == "__main__":
    main()
