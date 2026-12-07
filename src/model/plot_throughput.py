"""How downlink throughput is distributed in each dataset, per second and per drive.

    python src/model/plot_throughput.py

Writes results/figures/throughput.png:
    left    share of seconds below each throughput (log scale): how often the link was actually loaded
    right   median throughput of every drive: how much drives differ from each other, and how many there are
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataset import LABELLED_ROOT, PROJECT_ROOT  # noqa: E402
from plot_results import MUTED, TEXT, style  # noqa: E402

# Learnable datasets first. Categorical slots of the reference palette, in order.
DATASETS = {"salzburg": "Salzburg", "berlin": "Berlin", "nordicdat": "NordicDat", "irish": "Irish", "vienna": "Vienna"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
FLOOR = 0.05  # Mbps; seconds below it (idle) are drawn at the floor of the log axis


def load(root: Path) -> dict[str, list[np.ndarray]]:
    """Downlink throughput of every drive, per dataset."""
    return {name: [pd.read_csv(f, usecols=["dl_tput"])["dl_tput"].dropna().to_numpy()  # empty: not measured
                   for f in sorted((root / name).glob("*.csv"))]
            for name in DATASETS}


def plot(drives: dict[str, list[np.ndarray]], output: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    rng = np.random.default_rng(0)
    for i, (name, label) in enumerate(DATASETS.items()):
        color = COLORS[i]
        seconds = np.sort(np.clip(np.concatenate(drives[name]), FLOOR, None))
        share = np.arange(1, len(seconds) + 1) / len(seconds)
        left.plot(seconds, share, color=color, linewidth=2, label=label)
        median = np.median(seconds)
        left.plot(median, 0.5, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5)

        per_drive = np.clip([np.median(d) for d in drives[name] if len(d)], FLOOR, None)
        x = i + rng.uniform(-0.28, 0.28, len(per_drive))
        right.scatter(x, per_drive, s=12, color=color, alpha=0.55, linewidths=0)
        right.hlines(np.median(per_drive), i - 0.36, i + 0.36, color=TEXT, linewidth=1.5)
        total = len(drives[name])
        counted = f"{len(per_drive)} drives" if len(per_drive) == total else f"{len(per_drive)} of {total} drives"
        right.annotate(counted, (i, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                       textcoords="offset points", ha="center", va="bottom", fontsize=8, color=MUTED)

    left.set_xscale("log")
    left.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    left.set_xlabel("downlink throughput in one second (Mbps)", color=MUTED)
    left.set_ylabel("share of seconds at or below", color=MUTED)
    left.set_title("Per second: how often the link was loaded  (dots = median)", loc="left", fontsize=11, color=TEXT)
    left.set_ylim(0, 1.01)
    left.legend(frameon=False, fontsize=9, loc="upper left")
    style(left, "both")

    right.set_yscale("log")
    right.set_xticks(range(len(DATASETS)), DATASETS.values())
    right.set_ylabel("median downlink throughput of the drive (Mbps)", color=MUTED)
    right.set_title("Per drive: how much drives differ  (bar = median)", loc="left", fontsize=11, color=TEXT, pad=16)
    style(right, "y")

    fig.text(0.01, 0.005, f"Idle seconds (below {FLOOR} Mbps) are drawn at {FLOOR} Mbps. Drives without a downlink "
             "measurement (41 of Berlin's 58) are left out.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=LABELLED_ROOT)
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "results" / "figures" / "throughput.png")
    args = parser.parse_args()
    plot(load(args.input), args.output)


if __name__ == "__main__":
    main()
