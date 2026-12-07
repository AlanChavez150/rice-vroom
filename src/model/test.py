"""Evaluate one or more trained models on the test drives of data/labelled/.

    python src/model/test.py runs/cnn runs/gru

Writes to each run folder (with --prefix, other names, so that tests on other datasets do not overwrite these):

    test_metrics.csv       metrics per output, for all tested datasets together ("all") and for each one
    test_predictions.npz   probabilities, labels, dataset and drive group of every test window
    test_reliability.png   reliability diagrams

and prints the models side by side.
"""

import argparse
import logging
from pathlib import Path

import coloredlogs
import numpy as np
import pandas as pd

from baselines import ensure_openmp
from dataset import Drive, LABELLED_ROOT, LOG_FORMAT, load_drives
from engine import load_run, pick_device, predict_run
from metrics import evaluate, plot_reliability
from schema import DATASETS

SUMMARY_COLS = ["auroc", "brier", "brier_skill", "accuracy", "precision", "ece"]

log = logging.getLogger("test")


def test(
    run_dir: Path,
    input_dir: Path,
    device_name: str,
    batch_size: int,
    threshold: float,
    datasets: list[str] | None = None,
    drives: list[Drive] | None = None,
    prefix: str = "test",
) -> pd.DataFrame:
    """Evaluate the model in run_dir. Returns its metrics, indexed by (dataset, output).

    datasets: test on these instead of the training datasets. drives: the test cases, if already in memory.
    """
    device = pick_device(device_name)
    _, config = load_run(run_dir, device)
    if drives is None:
        drives = load_drives(input_dir, "test", config["features"], datasets or config["datasets"])
    probs, test_set, config = predict_run(run_dir, drives, device, batch_size)
    log.info(f"{run_dir.name}: {len(drives)} drives, {len(test_set):,} windows")
    labels, ids = test_set.target_labels(), test_set.dataset_ids

    tables = {"all": evaluate(labels, probs, threshold)}
    for i, dataset in enumerate(DATASETS):
        if (ids == i).any():
            tables[dataset] = evaluate(labels[ids == i], probs[ids == i], threshold)
    table = pd.concat(tables, names=["dataset", "output"])

    table.round(5).to_csv(run_dir / f"{prefix}_metrics.csv")
    np.savez_compressed(
        run_dir / f"{prefix}_predictions.npz",
        probs=probs,
        labels=labels,
        dataset=np.array(DATASETS)[ids],
        group=test_set.group_ids,
    )
    title = f"{config['model'].upper()}, T = {config['window']} s"
    plot_reliability(labels, probs, title, run_dir / f"{prefix}_reliability.png")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", type=Path, nargs="+", help="run folders written by train.py")
    parser.add_argument("-i", "--input", type=Path, default=LABELLED_ROOT, help="labelled data folder")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, help="test on these (default: as trained)")
    parser.add_argument("--prefix", default="test", help="start of the output file names (default: test)")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability counted as supportable")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = parser.parse_args()
    if any((run_dir / "best.json").exists() for run_dir in args.runs):
        ensure_openmp()
    coloredlogs.install(level="INFO", fmt=LOG_FORMAT)

    results = {
        run_dir.name: test(run_dir, args.input, args.device, args.batch_size, args.threshold, args.datasets,
                            prefix=args.prefix)
        for run_dir in args.runs
    }
    for name, table in results.items():
        print(f"\n{name}: all test data")
        print(table.loc["all", SUMMARY_COLS].round(3).to_string())
    print("\nMacro average per dataset")
    macro = pd.concat({name: table.xs("macro", level="output") for name, table in results.items()}, names=["run"])
    print(macro[SUMMARY_COLS].round(3).to_string())


if __name__ == "__main__":
    main()
