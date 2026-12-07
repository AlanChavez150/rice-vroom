"""Result tables for the README and poster, from the runs of experiments.py. Accuracy is the main metric.

    python src/model/tables.py

Writes to results/tables/:

    models.md           every model and baseline on the Salzburg + Berlin test drives
    size_match.md       GRU and CNN of about the same number of parameters, from 0.5 k to 93 k
    hyperparameters.md  one setting changed at a time from the defaults, and bigger or smaller networks

Accuracy is the share of (window, label) answers that are right when the probability is cut at 0.5, averaged over the
nine labels; the mean over the two seeds, with the range over the seeds in brackets.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import PROJECT_ROOT
from plot_results import accuracy

MODELS = [  # (run name, model, inputs)
    ("gru", "GRU", "radio"),
    ("cnn", "1D CNN", "radio"),
    ("xgb", "XGBoost", "radio"),
    ("logreg", "Logistic regression", "radio"),
    ("gru_radio+dl", "GRU", "radio + past throughput"),
    ("cnn_radio+dl", "1D CNN", "radio + past throughput"),
    ("xgb_radio+dl", "XGBoost", "radio + past throughput"),
    ("persist", "Persistence", "past throughput"),
]

SIZE_PAIRS = [  # (GRU run, CNN run) of about the same size
    ("gru_4units", "cnn_2_4_8"),
    ("gru_8units", "cnn_4_8_16"),
    ("gru_16units", "cnn_6_12_24"),
    ("gru_24units", "cnn_8_16_32"),
    ("gru_32units", "cnn_12_24_48"),
    ("gru", "cnn"),
    ("gru_96units", "cnn_36_72_144"),
]

# (section, run name, what changed). The first run of each section is its default.
HYPER = [
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_kernel3", "kernel length: 3 s"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "kernel length: 5 s (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_kernel7", "kernel length: 7 s"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_kernel9", "kernel length: 9 s"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_kernel15", "kernel length: 15 s"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_dropout0", "dropout: 0"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_dropout0.1", "dropout: 0.1"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "dropout: 0.3 (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_dropout0.5", "dropout: 0.5"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_lr1e-4", "learning rate: 1e-4"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "learning rate: 3e-4 (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_lr1e-3", "learning rate: 1e-3"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_lr3e-3", "learning rate: 3e-3"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_noise0", "input noise: 0"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "input noise: 0.15 (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_noise0.3", "input noise: 0.3"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_wd1e-4", "weight decay: 1e-4"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "weight decay: 1e-3 (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_wd1e-2", "weight decay: 1e-2"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn", "BatchNorm: yes (default)"),
    ("1D CNN: one setting changed (default: 3 blocks 16-32-64)", "cnn_nobatchnorm", "BatchNorm: no"),
    ("1D CNN: size and depth", "cnn", "3 blocks, 16-32-64 filters (default)"),
    ("1D CNN: size and depth", "cnn_2_4_8", "3 blocks, 2-4-8"),
    ("1D CNN: size and depth", "cnn_8_16_32", "3 blocks, 8-16-32"),
    ("1D CNN: size and depth", "cnn_36_72_144", "3 blocks, 36-72-144"),
    ("1D CNN: size and depth", "cnn_1block", "1 block, 64 filters"),
    ("1D CNN: size and depth", "cnn_1block_last", "1 block, 64 filters, last step only (no mean/max over time)"),
    ("1D CNN: size and depth", "cnn_2blocks_32", "2 blocks, 32-64"),
    ("1D CNN: size and depth", "cnn_4blocks_16", "4 blocks, 16-32-64-64"),
    ("1D CNN: size and depth", "cnn_4blocks", "4 blocks, 32-64-128-128 (old default)"),
    ("1D CNN: size and depth", "cnn_vgg", "VGG layout: 2 convs per block, flattened"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_dropout0", "dropout: 0"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_dropout0.1", "dropout: 0.1"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_dropout0.3", "dropout: 0.3"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "dropout: 0.5 (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_lr3e-4", "learning rate: 3e-4"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "learning rate: 1e-3 (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_lr3e-3", "learning rate: 3e-3"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_1layer", "layers: 1"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "layers: 2 (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_3layers", "layers: 3"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_noise0", "input noise: 0"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_noise0.15", "input noise: 0.15"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "input noise: 0.3 (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_noise0.5", "input noise: 0.5"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_wd1e-4", "weight decay: 1e-4"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "weight decay: 1e-3 (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_wd1e-2", "weight decay: 1e-2"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru", "output of the sequence: last step (default)"),
    ("GRU: one setting changed (default: 2 layers x 48 units)", "gru_poolmean", "output of the sequence: mean over time"),
    ("GRU: size", "gru", "2 layers x 48 units (default)"),
    ("GRU: size", "gru_96units", "2 x 96 units (old default)"),
    ("GRU: size", "gru_16units", "2 x 16 units"),
    ("GRU: size", "gru_4units", "2 x 4 units"),
    ("Training (both networks, GRU / CNN)", "{m}", "defaults: batch 512, every window, 40 s of history"),
    ("Training (both networks, GRU / CNN)", "{m}_batch128", "batch 128"),
    ("Training (both networks, GRU / CNN)", "{m}_batch2048", "batch 2048"),
    ("Training (both networks, GRU / CNN)", "{m}_stride5", "every 5th training window"),
    ("Training (both networks, GRU / CNN)", "{m}_window20", "20 s of history"),
    ("Training (both networks, GRU / CNN)", "{m}_window60", "60 s of history"),
]


def run_scores(run_root: Path, name: str) -> dict | None:
    """Accuracy and AUROC per seed, and the parameter count, of one setting; None if it has not been run."""
    dirs = sorted(run_root.glob(f"{name}_s[0-9]"))
    dirs = [d for d in dirs if (d / "test_predictions.npz").exists()]
    if not dirs:
        return None
    accs, aurocs = [], []
    for d in dirs:
        f = np.load(d / "test_predictions.npz")
        accs.append(accuracy(f["labels"], f["probs"]))
        metrics = pd.read_csv(d / "test_metrics.csv")
        aurocs.append(metrics.loc[(metrics["dataset"] == "all") & (metrics["output"] == "macro"), "auroc"].iloc[0])
    summaries = [json.loads((d / "summary.json").read_text()) for d in dirs]
    return {"acc": np.array(accs), "auroc": float(np.mean(aurocs)), "parameters": summaries[0].get("parameters"),
            "val_loss": float(np.mean([summary.get("best_val_loss", np.nan) for summary in summaries]))}


def acc_cell(acc: np.ndarray) -> str:
    return f"{acc.mean():.3f} [{acc.min():.3f}, {acc.max():.3f}]" if len(acc) > 1 else f"{acc.mean():.3f}"


def params_cell(parameters: int | None) -> str:
    if not parameters:
        return "–"
    return f"{parameters / 1000:.1f} k" if parameters < 10000 else f"{parameters / 1000:.0f} k"


def models_table(run_root: Path) -> str:
    rows = ["| Model | Inputs | Parameters | Accuracy [seed range] | AUROC |", "|---|---|---|---|---|"]
    for name, model, inputs in MODELS:
        scores = run_scores(run_root, name)
        if scores is None:
            continue
        rows.append(f"| {model} | {inputs} | {params_cell(scores['parameters'])} | {acc_cell(scores['acc'])} | "
                    f"{scores['auroc']:.3f} |")
    return "\n".join(rows)


def size_table(run_root: Path) -> str:
    rows = ["| Size | GRU | Parameters | Accuracy | CNN filters | Parameters | Accuracy | CNN − GRU |",
            "|---|---|---|---|---|---|---|---|"]
    for gru_name, cnn_name in SIZE_PAIRS:
        gru, cnn = run_scores(run_root, gru_name), run_scores(run_root, cnn_name)
        if gru is None or cnn is None:
            continue
        units = gru_name.removeprefix("gru_").removesuffix("units") if gru_name != "gru" else "48"
        filters = cnn_name.removeprefix("cnn_").replace("_", "-") if cnn_name != "cnn" else "16-32-64"
        size = params_cell(round((gru["parameters"] + cnn["parameters"]) / 2, -2))
        rows.append(f"| ~{size} | 2 × {units} units | {params_cell(gru['parameters'])} | {acc_cell(gru['acc'])} | "
                    f"{filters} | {params_cell(cnn['parameters'])} | {acc_cell(cnn['acc'])} | "
                    f"{cnn['acc'].mean() - gru['acc'].mean():+.3f} |")
    return "\n".join(rows)


def hyper_table(run_root: Path) -> str:
    out, section = [], None
    for title, name, change in HYPER:
        if title != section:
            section = title
            out += ["", f"**{title}**", "", "| Setting | Parameters | Accuracy [seed range] | vs default | "
                    "Validation loss | AUROC |", "|---|---|---|---|---|---|"]
        names = [name.format(m=m) for m in ("gru", "cnn")] if "{m}" in name else [name]
        cells = [run_scores(run_root, n) for n in names]
        if any(c is None for c in cells):
            continue
        default = [run_scores(run_root, n.split("_")[0]) for n in names]  # "cnn" or "gru"
        acc = " / ".join(acc_cell(c["acc"]) for c in cells)
        diff = " / ".join("–" if n in ("cnn", "gru") else f"{c['acc'].mean() - d['acc'].mean():+.3f}"
                          for n, c, d in zip(names, cells, default))
        params = " / ".join(params_cell(c["parameters"]) for c in cells)
        val = " / ".join(f"{c['val_loss']:.4f}" for c in cells)
        auroc = " / ".join(f"{c['auroc']:.3f}" for c in cells)
        if all(n in ("cnn", "gru") for n in names):
            change = f"**{change}**"
        out.append(f"| {change} | {params} | {acc} | {diff} | {val} | {auroc} |")
    return "\n".join(out).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=PROJECT_ROOT / "runs" / "experiments" / "runs")
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "results" / "tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"models": models_table(args.input), "size_match": size_table(args.input),
              "hyperparameters": hyper_table(args.input)}
    for name, table in tables.items():
        (args.output / f"{name}.md").write_text(table + "\n")
        print(f"== {name}\n{table}\n")


if __name__ == "__main__":
    main()
