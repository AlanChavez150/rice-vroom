"""Experiments of the project. Each run is train.py followed by test.py, on the Salzburg + Berlin test drives unless
said otherwise.

    python src/model/experiments.py compare      CNN, GRU and the baselines, with and without past throughput
    python src/model/experiments.py inputs       input ablation: each radio indicator left out, throughput alone
    python src/model/experiments.py datasets     which datasets to train on, and pre-training on all five
    python src/model/experiments.py generalize   train on each dataset, all five, and all but one; test on each
    python src/model/experiments.py windows      how many seconds of history the models see (5 to 60 s)
    python src/model/experiments.py procedure    batch size, window stride, nested outputs
    python src/model/experiments.py lookahead    labels that cover 5, 10 or 20 s (relabels into runs/labels/)
    python src/model/experiments.py tune         random search over SPACE (the defaults of train.py came from it)

Runs go to runs/experiments/runs/<name>_s<seed>/ and are shared between experiments. Finished runs are skipped,
so an interrupted experiment resumes with the same command. Each experiment writes runs/experiments/<name>.csv,
one row per run, and prints the mean over the seeds. Settings are compared on validation loss only; the test
results are for the report. Two runs train at a time: the GRU runs, and all the others.
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from dataset import PROJECT_ROOT
from schema import DATASETS, FEATURE_SETS, MAIN_DATASETS
from train import TUNED

SRC = Path(__file__).resolve().parent
SEEDS = [1, 2]
NETWORKS = ["cnn", "gru"]
TRAIN_SETS = {
    "salzburg": ["salzburg"],
    "berlin": ["berlin"],
    "all": DATASETS,
}
LOOK_AHEADS = [5, 10]  # 20 s is data/labelled/ itself
WINDOWS = [5, 10, 20, 30, 40, 60]  # 40 s is the default
SPACE = {
    "cnn": {
        "--filters": ["16 32 64", "32 64 128", "64 128", "32 64 128 128", "64 128 256"],
        "--kernel-size": ["3", "5", "7"],
        "--pool": ["avgmax", "avgmaxlast"],
    },
    "gru": {
        "--hidden-size": ["32", "64", "96", "128"],
        "--num-layers": ["1", "2"],
        "--pool": ["last", "mean"],
    },
    "shared": {
        "--window": ["20", "40", "60"],
        "--lr": ["3e-4", "1e-3", "3e-3"],
        "--dropout": ["0.1", "0.3", "0.5"],
        "--weight-decay": ["1e-4", "1e-3", "1e-2"],
        "--input-noise": ["0", "0.15", "0.3", "0.5"],
        "--fc-hidden": ["32", "64", "128"],
    },
}


@dataclass
class Job:
    """One setting. In argv, "{name}" stands for the run folder of job `name` with the same seed."""

    name: str
    model: str
    argv: list[str] = field(default_factory=list)
    test_on: list[str] = field(default_factory=lambda: MAIN_DATASETS)
    prefix: str = "test"  # test.py's file names; a run shared by experiments keeps one set per test set


# ---------------------------------------------------------------- experiments


def compare(args: argparse.Namespace) -> list[Job]:
    jobs = [Job(model, model) for model in [*NETWORKS, "logreg", "xgb", "persist"]]
    jobs += [Job(f"{model}_radio+dl", model, ["--features", "radio+dl"]) for model in [*NETWORKS, "xgb"]]
    return jobs


def inputs(args: argparse.Namespace) -> list[Job]:
    """Which inputs matter: all radio indicators, each one left out, and past throughput alone or added."""
    jobs = []
    for model in NETWORKS:
        jobs.append(Job(model, model))
        jobs += [Job(f"{model}_{features}", model, ["--features", features])
                 for features in FEATURE_SETS if features != "radio"]
    return jobs


def generalize(args: argparse.Namespace) -> list[Job]:
    """Train on each dataset alone, on all five and on all but one; test on the test drives of every dataset."""
    sets = {name: [name] for name in DATASETS}
    sets["salzburg+berlin"] = MAIN_DATASETS
    sets["all"] = DATASETS
    sets.update({f"all-{name}": [other for other in DATASETS if other != name] for name in DATASETS})
    jobs = []
    for model in NETWORKS:
        for name, train_on in sets.items():
            job_name = model if name == "salzburg+berlin" else f"{model}_{name}"
            jobs.append(Job(job_name, model, ["--datasets", *train_on], test_on=DATASETS, prefix="test_all"))
    return jobs


def datasets(args: argparse.Namespace) -> list[Job]:
    jobs = [Job(model, model) for model in NETWORKS]  # salzburg + berlin
    for model in NETWORKS:
        jobs += [Job(f"{model}_{name}", model, ["--datasets", *sets]) for name, sets in TRAIN_SETS.items()]
        # Pre-train on all five datasets, then fine-tune on Salzburg + Berlin at a third of the learning rate.
        lr = str(TUNED[model]["lr"] / 3)
        jobs.append(Job(f"{model}_all_then_main", model, ["--init", f"{{{model}_all}}", "--lr", lr]))
    return jobs


def windows(args: argparse.Namespace) -> list[Job]:
    """Observation windows of 5 to 60 s. The warmup stays 60 s, so every window is tested on the same seconds."""
    jobs = []
    for model in NETWORKS:
        jobs += [Job(model if window == 40 else f"{model}_window{window}", model, ["--window", str(window)])
                 for window in WINDOWS]
    return jobs


def procedure(args: argparse.Namespace) -> list[Job]:
    jobs = []
    for model in NETWORKS:
        lr = TUNED[model]["lr"]
        jobs.append(Job(model, model))
        # Batch size, with the learning rate scaled by its square root (the usual rule for Adam).
        for batch in (128, 2048):
            scaled_lr = f"{lr * (batch / 512) ** 0.5:.2g}"
            jobs.append(Job(f"{model}_batch{batch}", model, ["--batch-size", str(batch), "--lr", scaled_lr]))
        # Every k-th window only. An epoch is then k times shorter, so epochs and patience are k times larger.
        for stride in (2, 5):
            jobs.append(Job(f"{model}_stride{stride}", model, [
                "--stride", str(stride), "--epochs", str(40 * stride), "--patience", str(8 * stride)
            ]))
        jobs.append(Job(f"{model}_nested", model, ["--nested"]))
    return jobs


def lookahead(args: argparse.Namespace) -> list[Job]:
    jobs = [Job(model, model) for model in [*NETWORKS, "persist"]]
    for seconds in LOOK_AHEADS:
        folder = PROJECT_ROOT / "runs" / "labels" / f"after{seconds}s"
        if not (folder / "params.json").exists() and not args.dry_run:
            command = [sys.executable, str(SRC.parent / "label" / "label_engine.py"), "-o", str(folder),
                       "--after-s", str(seconds)]
            subprocess.run(command, check=True)
        jobs += [Job(f"{model}_ahead{seconds}s", model, ["-i", str(folder)]) for model in [*NETWORKS, "persist"]]
    return jobs


def tune(args: argparse.Namespace) -> list[Job]:
    """Random settings. Trial 0 of each model is train.py's defaults, i.e. the compare runs."""
    jobs = []
    for model in NETWORKS:
        rng = random.Random(f"{model}-{args.trials}")
        jobs.append(Job(model, model))
        for trial in range(1, args.trials):
            space = {**SPACE[model], **SPACE["shared"]}
            argv = [part for flag, values in space.items() for part in [flag, *rng.choice(values).split()]]
            jobs.append(Job(f"{model}_t{trial:02d}", model, argv))
    return jobs


EXPERIMENTS = {
    "compare": compare,
    "inputs": inputs,
    "datasets": datasets,
    "generalize": generalize,
    "windows": windows,
    "procedure": procedure,
    "lookahead": lookahead,
    "tune": tune,
}


# ---------------------------------------------------------------- running


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.runs = args.output / "runs"

    def run(self, job: Job, seed: int) -> dict | None:
        """Train and test one job with one seed (unless that was done before). Returns its results."""
        run_dir = self.runs / f"{job.name}_s{seed}"
        argv = [part.format(**{other: self.runs / f"{other}_s{seed}" for other in self.names}) for part in job.argv]
        data = argv[argv.index("-i"): argv.index("-i") + 2] if "-i" in argv else []
        train = [sys.executable, str(SRC / "train.py"), "-m", job.model, *argv, "--seed", str(seed), "--track-test",
                 "-o", str(run_dir)]
        test = [sys.executable, str(SRC / "test.py"), str(run_dir), *data, "--datasets", *job.test_on,
                "--prefix", job.prefix]
        if self.args.dry_run:
            print(" ".join(train))
            return None

        commands = []
        if not (run_dir / "summary.json").exists():
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True)
            commands.append(train)
        if not (run_dir / f"{job.prefix}_metrics.csv").exists():
            commands.append(test)
        with open(run_dir.with_suffix(".log"), "a") as log:
            for command in commands:
                if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
                    print(f"{run_dir.name}: FAILED, see {run_dir.with_suffix('.log')}", flush=True)
                    return None
        return self.results(job, seed, run_dir)

    def results(self, job: Job, seed: int, run_dir: Path) -> dict:
        summary = json.loads((run_dir / "summary.json").read_text())
        row = {"name": job.name, "model": job.model, "seed": seed, "val_loss": summary["best_val_loss"]}
        if (run_dir / "history.csv").exists():
            best = pd.read_csv(run_dir / "history.csv").iloc[summary["best_epoch"] - 1]
            row.update(best_epoch=summary["best_epoch"], test_loss=best.get("test_loss"))
        metrics = pd.read_csv(run_dir / f"{job.prefix}_metrics.csv")
        for _, macro in metrics[metrics["output"] == "macro"].iterrows():
            prefix = "test" if macro["dataset"] == "all" else macro["dataset"]
            row.update({f"{prefix}_{metric}": macro[metric] for metric in ("auroc", "brier", "brier_skill")})
        # Streaming is the one application with labels in every dataset, so it compares datasets like for like.
        stream = metrics[metrics["output"].str.startswith("stream_")].groupby("dataset")["auroc"].mean()
        row.update({f"{'test' if dataset == 'all' else dataset}_stream_auroc": value for dataset, value in stream.items()})
        print(f"{run_dir.name}: val {row['val_loss']:.4f}  test auroc {row['test_auroc']:.3f}", flush=True)
        return row

    def experiment(self, name: str) -> None:
        jobs = EXPERIMENTS[name](self.args)
        self.names = [job.name for job in jobs]

        def work(queue: list[Job]) -> list[dict]:
            return [row for job in queue for seed in self.args.seeds if (row := self.run(job, seed))]

        queues = [[job for job in jobs if job.model == "gru"], [job for job in jobs if job.model != "gru"]]
        with ThreadPoolExecutor(len(queues)) as pool:
            rows = [row for queue_rows in pool.map(work, queues) for row in queue_rows]
        if not rows:
            return

        runs = pd.DataFrame(rows)
        runs.to_csv(self.args.output / f"{name}.csv", index=False)
        columns = ["val_loss", "test_auroc", "test_brier"] + [f"{d}_auroc" for d in DATASETS if f"{d}_auroc" in runs]
        means = runs.groupby("name", sort=False)[columns].mean()
        means["seeds"] = runs.groupby("name", sort=False).size()
        print(f"\n{name}: mean over seeds")
        print(means.loc[[job.name for job in jobs if job.name in means.index]].round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", choices=list(EXPERIMENTS))
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "runs" / "experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="weight seeds (default: 1 2)")
    parser.add_argument("--trials", type=int, default=16, help="tune: settings per model (default: 16)")
    parser.add_argument("--dry-run", action="store_true", help="print the train.py commands without running them")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runner = Runner(args)
    for name in args.experiments:
        runner.experiment(name)


if __name__ == "__main__":
    main()
