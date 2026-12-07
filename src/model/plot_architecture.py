"""Diagram of the one-block 1D CNN, for the report.

    python src/model/plot_architecture.py -o results/figures/cnn_1block.png

Shapes are for the default 40 s window with radio inputs (4 values + 4 "was logged" flags).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

TEXT, MUTED = "#191919", "#666666"
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#7b61c9"
HEAD = 4.45  # y of the step titles
LABELS = ["stream 720p", "stream 1080p", "stream 4K", "call 720p", "call 1080p", "call 4K",
          "pilot 720p", "pilot 1080p", "pilot 4K"]


def stack(ax, x, y, w, h, n, dx, dy, color, alpha=0.18):
    """n offset rectangles, the front one at (x, y)."""
    for i in reversed(range(n)):
        ax.add_patch(Rectangle((x + i * dx, y + i * dy), w, h, facecolor=color, edgecolor=color, alpha=alpha + 0.05,
                               linewidth=1.2))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=color, linewidth=1.5))


def neurons(ax, x, ys, color, r=0.11):
    for y in ys:
        ax.add_patch(plt.Circle((x, y), r, facecolor="white", edgecolor=color, linewidth=1.5))


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=MUTED, linewidth=1.3))


def label(ax, x, y, title, detail, color=TEXT):
    ax.text(x, y, title, ha="center", va="bottom", fontsize=10.5, color=color, weight="bold")
    ax.text(x, y - 0.12, detail, ha="center", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=Path("results/figures/cnn_1block.png"))
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-0.9, 5.3)
    ax.axis("off")

    # Input: 8 channels x 40 s, drawn as a heat map of a smooth made-up signal.
    rng = np.random.default_rng(3)
    values = np.cumsum(rng.normal(size=(4, 40)), axis=1)
    values = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
    flags = (rng.random((4, 40)) > 0.12).astype(float) * 2 - 1
    flags[3, 10:18] = -1  # RSSI not logged for a while
    ax.imshow(np.vstack([values, flags]), extent=(0.3, 2.5, 1.0, 3.4), cmap="Blues", aspect="auto", vmin=-3, vmax=3)
    for i, name in enumerate(["RSRP", "RSRQ", "SINR", "RSSI"]):
        ax.text(0.25, 3.4 - (i + 0.5) * 0.3, name, ha="right", va="center", fontsize=7.5, color=MUTED)
    ax.text(0.25, 1.6, "logged?\n(1 per\nvalue)", ha="right", va="center", fontsize=7.5, color=MUTED)
    # One filter: 8 channels x 5 s.
    ax.add_patch(Rectangle((1.2, 1.0), 2.2 * 5 / 40, 2.4, facecolor="none", edgecolor=ORANGE, linewidth=2))
    label(ax, 1.4, HEAD, "Input", "8 channels × 40 s\n(4 radio values + 4 \"was logged\" flags)")

    # Convolution + BatchNorm + ReLU: 64 maps of 40 steps.
    stack(ax, 3.4, 1.0, 1.6, 2.2, 7, 0.08, 0.06, ORANGE)
    ax.text(4.2, 2.1, "64 × 40", ha="center", va="center", fontsize=9, color=TEXT)
    label(ax, 4.4, HEAD, "Conv1d → BatchNorm → ReLU", "64 filters, each 8 × 5\n(slides along time)", ORANGE)
    arrow(ax, (2.6, 2.2), (3.35, 2.1))
    ax.plot([1.2 + 0.275, 3.4 + 0.6], [3.4, 3.2], color=ORANGE, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.plot([1.2 + 0.275, 3.4 + 0.6], [1.0, 1.0], color=ORANGE, linewidth=0.9, linestyle=(0, (3, 2)))

    # MaxPool: 64 maps of 20 steps.
    stack(ax, 6.2, 1.4, 0.8, 1.4, 7, 0.06, 0.05, BLUE)
    ax.text(6.6, 2.1, "64 × 20", ha="center", va="center", fontsize=9, color=TEXT)
    label(ax, 6.75, HEAD, "MaxPool", "size 2: keeps the larger\nof each pair of steps", BLUE)
    arrow(ax, (5.65, 2.1), (6.15, 2.1))

    # Pooling over time: mean, max, last step -> 192.
    for i, (name, y) in enumerate([("mean", 2.85), ("max", 2.1), ("last step", 1.35)]):
        ax.add_patch(Rectangle((9.0, y - 0.28), 0.35, 0.56, facecolor=BLUE, alpha=0.25, edgecolor=BLUE))
        ax.text(8.9, y, f"{name} (64)", ha="right", va="center", fontsize=8.5, color=TEXT)
    label(ax, 8.75, HEAD, "Pool over time", "per filter → 192 values", BLUE)
    arrow(ax, (7.5, 2.1), (7.95, 2.1))

    # Fully connected: 192 -> 64 -> 9.
    hidden = np.linspace(0.8, 3.2, 7)
    output = np.linspace(0.0, 3.7, 9)
    neurons(ax, 11.0, hidden, PURPLE)
    neurons(ax, 12.9, output, GREEN)
    for y1 in hidden:
        for y2 in output:
            ax.plot([11.11, 12.79], [y1, y2], color=MUTED, linewidth=0.35, alpha=0.5)
    for y1 in (2.85, 2.1, 1.35):
        for y2 in hidden:
            ax.plot([9.36, 10.89], [y1, y2], color=MUTED, linewidth=0.35, alpha=0.4)
    ax.text(11.0, 0.5, "⋮", ha="center", va="top", fontsize=12, color=MUTED)
    label(ax, 11.0, HEAD, "Fully connected", "192 → 64, ReLU,\ndropout 0.3", PURPLE)
    for y, name in zip(output[::-1], LABELS):
        ax.text(13.1, y, f"P({name})", ha="left", va="center", fontsize=8.5, color=TEXT)
    label(ax, 13.4, HEAD, "Output", "64 → 9, sigmoid:\none probability per label", GREEN)

    # Braces: feature extraction and classification.
    for x0, x1, text in [(0.3, 10.0, "feature extraction"), (10.6, 14.9, "classification")]:
        ax.annotate("", xy=(x0, -0.45), xytext=(x1, -0.45),
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.2))
        for x in (x0, x1):
            ax.plot([x, x], [-0.45, -0.32], color=MUTED, linewidth=1.2)
        ax.text((x0 + x1) / 2, -0.55, text, ha="center", va="top", fontsize=10, color=TEXT)

    ax.text(0.3, 5.25, "One-block 1D CNN (15,625 parameters), 40 s window", fontsize=12, color=TEXT, va="top")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
