"""Diagrams of the two networks, for the poster.

    python src/model/plot_networks.py

Shapes are for the defaults: 40 s window, radio inputs (RSRP, RSRQ, SINR, RSSI and a "was logged" flag for each,
8 channels). Layer sizes and parameter counts are read from the models built with those defaults, not typed in.
Writes results/figures/arch_cnn, arch_gru and arch_both, each as .png and .pdf, and poster versions of the three
(fewer labels, large text, each network on two rows) to results/figures/poster_column/.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from dataset import PROJECT_ROOT  # noqa: E402
from models import CNN1D, GRUNet, count_parameters  # noqa: E402
from train import TUNED  # noqa: E402

TEXT, MUTED, HEAD = "#191919", "#666666", "#7b61c9"
BLUE, ORANGE = "#257de0", "#f47230"
WINDOW, CHANNELS = 40, 8
OUTPUTS = ["stream 720p", "stream 1080p", "stream 4K", "call 720p", "call 1080p", "call 4K",
           "pilot 720p", "pilot 1080p", "pilot 4K"]


def arrow(ax, start, end, text=None, color=MUTED, above=0.12):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.2,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((start[0] + end[0]) / 2, max(start[1], end[1]) + above, text, ha="center", va="bottom", fontsize=8,
                color=TEXT, linespacing=1.2)


def block(ax, x, y, w, h, color, alpha=0.18):
    """A tensor drawn as a box centred on (x, y)."""
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, alpha=alpha, linewidth=0))
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor="none", edgecolor=color, linewidth=1.4))


def dims(ax, x, y, text, sub=None, ha="center"):
    ax.text(x, y, text, ha=ha, va="top", fontsize=9, color=TEXT, fontweight="bold")
    if sub:
        ax.text(x, y - 0.27, sub, ha=ha, va="top", fontsize=7.5, color=MUTED, linespacing=1.15)


def head(ax, x, in_size, fc_hidden, dropout, color):
    """Shared classifier head: in_size -> FC fc_hidden, ReLU, dropout -> FC 9 -> sigmoid. Starts at x."""
    block(ax, x + 1.5, 0, 0.22, 2.0, HEAD)
    dims(ax, x + 1.5, -1.15, str(fc_hidden))
    arrow(ax, (x, 0), (x + 1.33, 0), f"FC\nReLU\ndropout {dropout}")
    arrow(ax, (x + 1.67, 0), (x + 2.6, 0), "FC")
    ys = [1.6 - i * 0.4 for i in range(len(OUTPUTS))]
    for y, name in zip(ys, OUTPUTS):
        ax.add_patch(plt.Circle((x + 2.8, y), 0.12, facecolor="white", edgecolor=HEAD, linewidth=1.4))
        ax.text(x + 3.03, y, name, va="center", fontsize=8, color=TEXT)
    ax.text(x + 2.8, 1.95, "sigmoid: P(supported)\nover the next 20 s", ha="left", va="bottom", fontsize=8,
            color=MUTED, linespacing=1.15)
    return x + 4.35


def sheets(ax, x0, steps, filters, cell, color, highlight=None, h=0.36, dx=0.07, dy=0.11):
    """A feature map: a stack of sheets, one row of `steps` cells each, for `filters` filters (a few drawn)."""
    n_draw = {16: 3, 32: 4, 64: 6}.get(filters, 4)
    y0 = -h / 2 - (n_draw - 1) * dy / 2
    for i in reversed(range(n_draw)):
        x, y = x0 + i * dx, y0 + i * dy
        front = i == 0
        ax.add_patch(Rectangle((x, y), steps * cell, h, facecolor="white" if front else "#fde3d4",
                               edgecolor=color, linewidth=1.3 if front else 0.9))
    for k in range(1, steps):
        ax.plot([x0 + k * cell] * 2, [y0, y0 + h], color=color, linewidth=0.5, alpha=0.6)
    if highlight is not None:
        ax.add_patch(Rectangle((x0 + highlight * cell, y0), cell, h, facecolor=color, alpha=0.55, linewidth=0))
    top = y0 + (n_draw - 1) * dy + h
    return x0 + steps * cell + (n_draw - 1) * dx, y0, top


def draw_cnn(ax, model: CNN1D, dropout):
    convs = [m for m in model.features if isinstance(m, torch.nn.Conv1d)]
    kernel = convs[0].kernel_size[0]
    assert model.features(torch.zeros(1, CHANNELS, WINDOW)).shape[2] == 5
    cell, row = 0.1, 0.2  # one second wide, one input channel high

    # Input: 8 channels x 40 s, with one kernel window highlighted.
    x0 = 0.5
    names = ["RSRP", "RSRQ", "SINR", "RSSI"]
    y_top = CHANNELS * row / 2
    ax.add_patch(Rectangle((x0, -y_top), WINDOW * cell, 2 * y_top, facecolor="#efefef", edgecolor=MUTED, linewidth=1.3))
    for k in range(1, WINDOW):
        ax.plot([x0 + k * cell] * 2, [-y_top, y_top], color="white", linewidth=0.6)
    for r in range(1, CHANNELS):
        ax.plot([x0, x0 + WINDOW * cell], [y_top - r * row] * 2, color="white" if r != 4 else MUTED,
                linewidth=0.6 if r != 4 else 0.8)
    ax.add_patch(Rectangle((x0, -y_top), WINDOW * cell, 2 * y_top, facecolor="none", edgecolor=MUTED, linewidth=1.3, zorder=3))
    for r, name in enumerate(names):
        ax.text(x0 - 0.08, y_top - (r + 0.5) * row, name, ha="right", va="center", fontsize=7, color=TEXT)
    ax.text(x0 - 0.08, y_top - 6 * row, "logged?\n(1 flag each)", ha="right", va="center", fontsize=7, color=MUTED,
            linespacing=1.1)
    k0 = 30
    ax.add_patch(Rectangle((x0 + k0 * cell, -y_top), kernel * cell, 2 * y_top, facecolor=ORANGE, alpha=0.35,
                           edgecolor=ORANGE, linewidth=1.8))
    ax.annotate(f"kernel: {kernel} s × all {CHANNELS} inputs,\nslides along time", (x0 + (k0 + 2.5) * cell, y_top),
                xytext=(x0 + 2.2 * WINDOW * cell / 4, y_top + 0.55), ha="center", va="bottom", fontsize=7.5,
                color=TEXT, arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.1, mutation_scale=9))
    dims(ax, x0 + WINDOW * cell / 2, -y_top - 0.12, f"{CHANNELS} × {WINDOW}", "inputs × seconds")
    right = x0 + WINDOW * cell

    # Three conv blocks; every map is drawn on the same time scale, so the halving is visible.
    # Inside each block panel, its layers are listed top to bottom; the last one feeds the map it produces.
    steps, first = WINDOW, True
    for number, conv in enumerate(convs, start=1):
        steps = -(-steps // 2)
        bw, cx = 1.8, right + 0.75 + 0.9
        start = cx + bw / 2 + 0.55
        layers = [(f"Conv1d\n{conv.out_channels} filters · {kernel} s", 0.5), ("BatchNorm", 0.3), ("ReLU", 0.3),
                  ("MaxPool ÷2", 0.3)]
        y, boxes = 0.25, []  # the Conv1d box is centred on the flow line (y = 0)
        for text, h in layers:
            ax.add_patch(FancyBboxPatch((cx - bw / 2, y - h), bw, h, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor="white", edgecolor=ORANGE, linewidth=1.1))
            ax.text(cx, y - h / 2, text, ha="center", va="center", fontsize=7.5, color=TEXT, linespacing=1.1)
            boxes.append((y, y - h))
            y -= h + 0.18
        for (_, low), (high, _) in zip(boxes, boxes[1:]):
            arrow(ax, (cx, low - 0.01), (cx, high + 0.01))
        top_y = (boxes[0][0] + boxes[0][1]) / 2
        arrow(ax, (right + 0.1, top_y), (cx - bw / 2 - 0.03, top_y))
        pool_y = (boxes[-1][0] + boxes[-1][1]) / 2
        end, bottom, top = sheets(ax, start, steps, conv.out_channels, cell, ORANGE,
                                  highlight=16 if first else None)
        end = max(end, start + 1.45)  # room for the size label under a narrow map
        ax.add_patch(FancyArrowPatch((cx + bw / 2 + 0.03, pool_y), (start - 0.06, bottom + 0.18), arrowstyle="-|>",
                                     mutation_scale=12, color=MUTED, linewidth=1.2, connectionstyle="arc3,rad=0.25"))
        dims(ax, start + 0.05, bottom - 0.12, f"{conv.out_channels} × {steps}",
             "filters × seconds" if first else None, ha="left")
        ax.add_patch(FancyBboxPatch((right + 0.35, -1.9), end - right - 0.2, 2.75,
                                    boxstyle="round,pad=0,rounding_size=0.12", facecolor="#fff4ee",
                                    edgecolor=ORANGE, linewidth=1.0, linestyle=(0, (4, 2)), zorder=0))
        ax.text(right + 0.45, 0.78, f"Block {number}", ha="left", va="top", fontsize=9.5, color=ORANGE,
                fontweight="bold")
        right, first = end, False
    ax.text((x0 + WINDOW * cell + right) / 2 + 0.6, 0.98,
            f"{len(convs)} conv blocks; each halves the time steps and doubles the filters",
            ha="center", va="bottom", fontsize=8.5, color=TEXT)

    # Pooling over time: average, max and last step of each of the 64 maps, concatenated.
    n = convs[-1].out_channels
    vx, vh = right + 2.1, 2.4
    arrow(ax, (right + 0.3, 0), (vx - 0.2, 0), "per filter:\nmean, max,\nlast second")
    for i, name in enumerate(["mean", "max", "last"]):
        y0 = vh / 2 - (i + 1) * vh / 3
        ax.add_patch(Rectangle((vx - 0.11, y0 + 0.03), 0.22, vh / 3 - 0.06, facecolor="#fde3d4", edgecolor=ORANGE,
                               linewidth=1.3))
        ax.text(vx + 0.18, y0 + vh / 6, f"{name}\n{n}", va="center", fontsize=7, color=MUTED, linespacing=1.1)
    dims(ax, vx, -vh / 2 - 0.12, str(3 * n))
    fc = model.head[0]
    assert fc.in_features == 3 * n
    return head(ax, vx + 0.9, fc.in_features, fc.out_features, dropout, ORANGE)


def draw_gru(ax, model: GRUNet, dropout):
    hidden, layers = model.gru.hidden_size, model.gru.num_layers
    assert layers == 2
    xs = [0.9, 2.2, 3.5, 5.6]
    steps = ["1", "2", "3", str(WINDOW)]
    rows = {"input": -1.5, 1: -0.2, 2: 1.1}
    cw, ch = 0.8, 0.55
    ax.text(0.05, rows[1], "layer 1", ha="right", va="center", fontsize=8.5, color=TEXT)
    ax.text(0.05, rows[2], "layer 2", ha="right", va="center", fontsize=8.5, color=TEXT)
    ax.text(0.05, rows["input"], "input\n(1 s)", ha="right", va="center", fontsize=8.5, color=TEXT, linespacing=1.1)
    for x, step in zip(xs, steps):
        block(ax, x, rows["input"], 0.14, 0.6, MUTED, alpha=0.12)
        ax.text(x, rows["input"] - 0.45, f"t = {step} s", ha="center", va="top", fontsize=8, color=MUTED)
        for layer in (1, 2):
            ax.add_patch(FancyBboxPatch((x - cw / 2, rows[layer] - ch / 2), cw, ch,
                                        boxstyle="round,pad=0,rounding_size=0.08", facecolor="#e9f2fc",
                                        edgecolor=BLUE, linewidth=1.4))
            ax.text(x, rows[layer], "GRU", ha="center", va="center", fontsize=8, color=TEXT)
        arrow(ax, (x, rows["input"] + 0.32), (x, rows[1] - ch / 2 - 0.02))
        arrow(ax, (x, rows[1] + ch / 2 + 0.02), (x, rows[2] - ch / 2 - 0.02))
    ax.text(xs[0] - 0.12, rows["input"] + 0.55, str(CHANNELS), ha="right", fontsize=7.5, color=MUTED)
    ax.text(xs[0] - 0.12, (rows[1] + rows[2]) / 2 - 0.05, f"{hidden}\ndropout {dropout}", ha="right", va="center",
            fontsize=7.5, color=MUTED, linespacing=1.1)
    for layer in (1, 2):
        y = rows[layer]
        ax.text(xs[0] - cw / 2 - 0.08, y + 0.2, "h₀ = 0", ha="right", fontsize=7, color=MUTED)
        for a, b in zip(xs[:2], xs[1:3]):
            arrow(ax, (a + cw / 2 + 0.02, y), (b - cw / 2 - 0.02, y), str(hidden), above=0.02)
        gap_l, gap_r = xs[2] + cw / 2, xs[3] - cw / 2
        arrow(ax, (gap_l + 0.02, y), (gap_l + 0.35, y))
        ax.text((gap_l + gap_r) / 2, y, "· · ·", ha="center", va="center", fontsize=10, color=MUTED)
        arrow(ax, (gap_r - 0.35, y), (gap_r - 0.02, y))
    ax.text((xs[0] + xs[3]) / 2, rows[2] + 0.62, f"hidden state ({hidden} values) carried through all {WINDOW} seconds",
            ha="center", va="bottom", fontsize=8.5, color=TEXT)

    # Only the last step of the top layer goes to the head.
    vx = xs[3] + 1.25
    ax.add_patch(FancyArrowPatch((xs[3] + cw / 2 + 0.02, rows[2]), (vx - 0.13, 0.4), arrowstyle="-|>",
                                 mutation_scale=12, color=MUTED, linewidth=1.2, connectionstyle="arc3,rad=-0.25"))
    ax.text(xs[3] + 0.95, rows[2] + 0.12, f"last step\nh{WINDOW}", ha="left", va="bottom", fontsize=8, color=TEXT,
            linespacing=1.1)
    block(ax, vx, 0, 0.22, 1.5, BLUE)
    dims(ax, vx, -0.87, str(hidden))
    fc = model.head[0]
    assert fc.in_features == hidden
    return head(ax, vx + 0.55, fc.in_features, fc.out_features, dropout, BLUE)


def finish(ax, title, color, right):
    ax.set_xlim(-1.0, right)
    ax.set_ylim(-2.45, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-1.0, 2.7, title, ha="left", va="top", fontsize=12, color=color, fontweight="bold")


# ------------------------------------------------------------------------------------------- poster versions
# One data unit is one inch of the saved figure, so the font sizes below are what the poster shows. Each network is
# drawn on two rows (body on top, head below, joined like a wrapped line), about 9 inches wide.
BIG, MID, LOW = 17, 15, 13
ROW2 = {"cnn": -3.7, "gru": -4.1}  # height of the second row


def wrap(ax, start, end_x, mid_y, end_y, color=MUTED):
    """Line from the end of the first row, down, back to the left, and down to the second row."""
    (x, y) = start
    ax.plot([x, x + 0.25, x + 0.25, end_x, end_x], [y, y, mid_y, mid_y, end_y], color=color, linewidth=1.4,
            solid_joinstyle="round")


def poster_head(ax, x, y, fc_hidden, dropout):
    """FC fc_hidden (ReLU, dropout) -> FC 9 -> sigmoid, from (x, y), with the outputs grouped by application."""
    arrow(ax, (x, y), (x + 1.25, y))
    ax.text(x + 0.62, y + 0.12, f"FC, ReLU\ndropout {dropout}", ha="center", va="bottom", fontsize=LOW, color=TEXT,
            linespacing=1.15)
    bx = x + 1.45
    block(ax, bx, y, 0.28, 2.0, HEAD)
    ax.text(bx, y - 1.12, str(fc_hidden), ha="center", va="top", fontsize=MID, color=TEXT, fontweight="bold")
    arrow(ax, (bx + 0.2, y), (bx + 0.9, y))
    ax.text(bx + 0.55, y + 0.12, "FC", ha="center", va="bottom", fontsize=LOW, color=TEXT)
    cx, gap, r = bx + 1.15, 0.27, 0.1
    for g, name in enumerate(["streaming", "video call", "remote piloting"]):
        ys = [y + 1.2 - (3 * g + i) * gap - g * 0.12 for i in range(3)]
        for yy in ys:
            ax.add_patch(plt.Circle((cx, yy), r, facecolor="white", edgecolor=HEAD, linewidth=1.8))
        ax.text(cx + 0.25, ys[1], name, va="center", fontsize=MID, color=TEXT)
    ax.text(cx - 0.15, y + 1.45, "9 outputs: P(supported) in the\nnext 20 s, at 720p, 1080p, 4K",
            ha="left", va="bottom", fontsize=LOW, color=MUTED, linespacing=1.2)


def poster_cnn(ax, model: CNN1D, dropout):
    convs = [m for m in model.features if isinstance(m, torch.nn.Conv1d)]
    kernel = convs[0].kernel_size[0]
    cell, row = 0.05, 0.16
    x0, y_top = 1.05, CHANNELS * row / 2
    ax.add_patch(Rectangle((x0, -y_top), WINDOW * cell, 2 * y_top, facecolor="#efefef", edgecolor=MUTED, linewidth=1.5))
    for k in range(1, WINDOW):
        ax.plot([x0 + k * cell] * 2, [-y_top, y_top], color="white", linewidth=0.6)
    for r in range(1, CHANNELS):
        ax.plot([x0, x0 + WINDOW * cell], [y_top - r * row] * 2, color=MUTED if r == 4 else "white",
                linewidth=1.0 if r == 4 else 0.6)
    ax.add_patch(Rectangle((x0, -y_top), WINDOW * cell, 2 * y_top, facecolor="none", edgecolor=MUTED, linewidth=1.5,
                           zorder=3))
    ax.text(x0 - 0.1, y_top / 2, "radio", ha="right", va="center", fontsize=LOW, color=TEXT)
    ax.text(x0 - 0.1, -y_top / 2, "logged?", ha="right", va="center", fontsize=LOW, color=MUTED)
    k0 = 30
    ax.add_patch(Rectangle((x0 + k0 * cell, -y_top), kernel * cell, 2 * y_top, facecolor=ORANGE, alpha=0.35,
                           edgecolor=ORANGE, linewidth=2))
    ax.text(x0 + (k0 + kernel) * cell, y_top + 0.08, f"{kernel} s kernel", ha="right", va="bottom",
            fontsize=LOW, color=ORANGE, fontweight="bold")
    right = x0 + WINDOW * cell
    ax.text((x0 + right) / 2, -y_top - 0.12, f"{CHANNELS} × {WINDOW}", ha="center", va="top", fontsize=MID,
            color=TEXT, fontweight="bold")
    ax.text((x0 + right) / 2, -y_top - 0.45, "inputs × seconds", ha="center", va="top", fontsize=LOW, color=MUTED)

    panel_left, steps = right + 0.12, WINDOW
    for number, conv in enumerate(convs, start=1):
        steps = -(-steps // 2)
        arrow(ax, (right + 0.1, 0), (right + 0.8, 0), color=ORANGE)
        ax.text(right + 0.45, 0.36, f"block {number}", ha="center", va="bottom", fontsize=LOW, color=ORANGE,
                fontweight="bold")
        end, bottom, top = sheets(ax, right + 0.9, steps, conv.out_channels, cell, ORANGE, h=0.5, dx=0.08, dy=0.12)
        mid = (right + 0.9 + end) / 2
        ax.text(mid, bottom - 0.12, f"{conv.out_channels} × {steps}", ha="center", va="top", fontsize=MID,
                color=TEXT, fontweight="bold")
        last_end, right = end, max(end, mid + 0.42)
    ax.add_patch(FancyBboxPatch((panel_left, -1.2), right - panel_left + 0.12, 2.3,
                                boxstyle="round,pad=0,rounding_size=0.12", facecolor="#fff4ee", edgecolor=ORANGE,
                                linewidth=1.2, linestyle=(0, (4, 2)), zorder=0))
    ax.text((panel_left + right + 0.12) / 2, 1.18, f"each block: Conv1d ({kernel} s) → BatchNorm → ReLU → MaxPool ÷2",
            ha="center", va="bottom", fontsize=LOW, color=TEXT)
    ax.text(right + 0.04, -1.12, "filters × seconds", ha="right", va="bottom", fontsize=LOW, color=MUTED)

    # Second row: pooling over time, then the head.
    n = convs[-1].out_channels
    row2 = ROW2["cnn"]
    wrap(ax, (last_end + 0.05, 0), 0.5, -1.5, row2)
    vx, vh = 2.6, 2.1
    arrow(ax, (0.5, row2), (vx - 0.2, row2))
    ax.text((0.5 + vx) / 2 - 0.1, row2 + 0.12, "per filter:\nmean, max,\nlast step", ha="center", va="bottom",
            fontsize=LOW, color=TEXT, linespacing=1.15)
    for i in range(3):
        y0 = row2 + vh / 2 - (i + 1) * vh / 3
        ax.add_patch(Rectangle((vx - 0.14, y0 + 0.03), 0.28, vh / 3 - 0.06, facecolor="#fde3d4", edgecolor=ORANGE,
                               linewidth=1.5))
    ax.text(vx, row2 - vh / 2 - 0.1, str(3 * n), ha="center", va="top", fontsize=MID, color=TEXT, fontweight="bold")
    fc = model.head[0]
    assert fc.in_features == 3 * n
    poster_head(ax, vx + 0.25, row2, fc.out_features, dropout)
    return right + 0.35


def poster_gru(ax, model: GRUNet, dropout):
    hidden, layers = model.gru.hidden_size, model.gru.num_layers
    assert layers == 2
    xs, steps = [1.75, 3.25, 5.55], ["1", "2", str(WINDOW)]
    rows = {"input": -1.05, 1: -0.05, 2: 0.95}
    cw, ch = 0.95, 0.52
    for key, text in ((2, "layer 2"), (1, "layer 1"), ("input", "input")):
        ax.text(0.95, rows[key], text, ha="right", va="center", fontsize=MID, color=TEXT)
    for x, step in zip(xs, steps):
        block(ax, x, rows["input"], 0.16, 0.5, MUTED, alpha=0.12)
        ax.text(x, rows["input"] - 0.33, f"t = {step} s", ha="center", va="top", fontsize=LOW, color=MUTED)
        for layer in (1, 2):
            ax.add_patch(FancyBboxPatch((x - cw / 2, rows[layer] - ch / 2), cw, ch,
                                        boxstyle="round,pad=0,rounding_size=0.08", facecolor="#e9f2fc",
                                        edgecolor=BLUE, linewidth=1.6))
            ax.text(x, rows[layer], "GRU", ha="center", va="center", fontsize=MID, color=TEXT)
        arrow(ax, (x, rows["input"] + 0.27), (x, rows[1] - ch / 2 - 0.02))
        arrow(ax, (x, rows[1] + ch / 2 + 0.02), (x, rows[2] - ch / 2 - 0.02))
    ax.text(xs[0] + 0.1, (rows["input"] + rows[1]) / 2 - 0.12, str(CHANNELS), ha="left", va="center",
            fontsize=LOW, color=MUTED)
    for layer in (1, 2):
        y = rows[layer]
        arrow(ax, (xs[0] + cw / 2 + 0.02, y), (xs[1] - cw / 2 - 0.02, y))
        ax.text((xs[0] + xs[1]) / 2, y + 0.06, str(hidden), ha="center", va="bottom", fontsize=LOW, color=TEXT)
        gap_l, gap_r = xs[1] + cw / 2, xs[2] - cw / 2
        arrow(ax, (gap_l + 0.02, y), (gap_l + 0.3, y))
        ax.text((gap_l + gap_r) / 2, y, "· · ·", ha="center", va="center", fontsize=MID, color=MUTED)
        arrow(ax, (gap_r - 0.3, y), (gap_r - 0.02, y))
    ax.text((xs[0] + xs[2]) / 2, rows[2] + 0.42, f"hidden state ({hidden} values) carried through all {WINDOW} s",
            ha="center", va="bottom", fontsize=LOW, color=TEXT)
    ax.text(xs[0] - 0.1, (rows[1] + rows[2]) / 2, f"dropout\n{dropout}", ha="right", va="center", fontsize=LOW,
            color=MUTED, linespacing=1.1)

    vx = xs[2] + 1.45
    ax.add_patch(FancyArrowPatch((xs[2] + cw / 2 + 0.02, rows[2]), (vx - 0.18, 0.45), arrowstyle="-|>",
                                 mutation_scale=14, color=MUTED, linewidth=1.4, connectionstyle="arc3,rad=-0.3"))
    ax.text(xs[2] + cw / 2 + 0.2, rows[2] + 0.12, "last step", ha="left", va="bottom", fontsize=LOW, color=TEXT)
    block(ax, vx, 0, 0.28, 1.5, BLUE)
    ax.text(vx + 0.22, -0.5, str(hidden), ha="left", va="center", fontsize=MID, color=TEXT, fontweight="bold")
    fc = model.head[0]
    assert fc.in_features == hidden

    # Second row: the head.
    wrap(ax, (vx + 0.14, 0), 0.5, -1.95, ROW2["gru"])
    poster_head(ax, 0.5, ROW2["gru"], fc.out_features, dropout)
    return vx + 0.75


def poster(output: Path, cnn: CNN1D, gru: GRUNet, titles: dict) -> None:
    """Each network in its own figure, and both stacked; one data unit is one inch."""
    top = 2.3
    drawn = []
    for name, draw, model, color in [("gru", poster_gru, gru, BLUE), ("cnn", poster_cnn, cnn, ORANGE)]:
        fig = plt.figure()
        ax = fig.add_axes((0, 0, 1, 1))
        right, bottom = max(draw(ax, model, TUNED[name]["dropout"]), 7.8), ROW2[name] - 1.55
        ax.text(0.05, top - 0.05, titles[name], ha="left", va="top", fontsize=BIG + 3, color=color, fontweight="bold")
        ax.set_xlim(0, right)
        ax.set_ylim(bottom, top)
        ax.axis("off")
        fig.set_size_inches(right, top - bottom)
        drawn.append((name, draw, model, color, right))
        for ext in ("png", "pdf"):
            fig.savefig(output / f"arch_{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
    width, gap = max(d[-1] for d in drawn), 0.3
    heights = [top - ROW2[d[0]] + 1.55 for d in drawn]
    total = sum(heights) + gap
    fig = plt.figure(figsize=(width, total))
    for i, (name, draw, model, color, right) in enumerate(drawn):
        bottom, below = ROW2[name] - 1.55, sum(heights[i + 1:]) + (gap if i == 0 else 0)
        ax = fig.add_axes((0, below / total, 1, heights[i] / total))
        draw(ax, model, TUNED[name]["dropout"])
        ax.text(0.05, top - 0.05, titles[name], ha="left", va="top", fontsize=BIG + 3, color=color, fontweight="bold")
        ax.set_xlim(0, width)
        ax.set_ylim(bottom, top)
        ax.axis("off")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"arch_both.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"wrote arch_cnn, arch_gru and arch_both (.png, .pdf) to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "results" / "figures")
    args = parser.parse_args()

    cnn = CNN1D(CHANNELS, dropout=TUNED["cnn"]["dropout"]).eval()
    gru = GRUNet(CHANNELS, dropout=TUNED["gru"]["dropout"]).eval()
    titles = {"cnn": f"1D CNN  ·  {count_parameters(cnn):,} parameters",
              "gru": f"GRU  ·  {count_parameters(gru):,} parameters"}
    note = (f"Training only: Gaussian noise on the scaled inputs (σ = {TUNED['cnn']['input_noise']} CNN, "
            f"{TUNED['gru']['input_noise']} GRU); RSSI hidden in 30% of windows. "
            "Loss: binary cross-entropy on each of the 9 outputs.")
    width = 15.2

    def single(name, draw, model, color):
        fig, ax = plt.subplots(figsize=(13, 4.0) if name == "cnn" else (11, 4.0))
        right = draw(ax, model, TUNED[name]["dropout"])
        finish(ax, titles[name], color, max(right, width - 1.0))
        fig.tight_layout(pad=0.3)
        return fig

    args.output.mkdir(parents=True, exist_ok=True)
    for name, draw, model, color in [("cnn", draw_cnn, cnn, ORANGE), ("gru", draw_gru, gru, BLUE)]:
        fig = single(name, draw, model, color)
        for ext in ("png", "pdf"):
            fig.savefig(args.output / f"arch_{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.0))
    for ax, (name, draw, model, color) in zip(axes, [("gru", draw_gru, gru, BLUE), ("cnn", draw_cnn, cnn, ORANGE)]):
        right = draw(ax, model, TUNED[name]["dropout"])
        finish(ax, titles[name], color, max(right, width - 1.0))
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"arch_both.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    print(f"wrote arch_cnn, arch_gru and arch_both (.png, .pdf) to {args.output}")
    poster_column = PROJECT_ROOT / "results" / "figures" / "poster_column"
    poster_column.mkdir(parents=True, exist_ok=True)
    poster(poster_column, cnn, gru, titles)


if __name__ == "__main__":
    main()
