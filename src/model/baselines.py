"""Baselines that are not trained like the networks (logistic regression is models.LogReg, which is).

XGBoost        one gradient-boosted tree classifier per output, on the same flattened windows as the networks
Persistence    "the next seconds will be like the last ones": the label of the window's own last seconds,
               turned into a probability on the training windows. It uses past throughput, which the radio-only
               models do not see.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset import WindowDataset
from schema import LABELS


def ensure_openmp() -> None:
    """Restart the script with torch's OpenMP library if XGBoost finds none (macOS without Homebrew's libomp).

    Call it first in main(). Sharing torch's copy also avoids loading two OpenMP runtimes.
    """
    if sys.platform != "darwin" or os.environ.get("VROOM_OPENMP"):
        return
    if subprocess.run([sys.executable, "-c", "import xgboost"], capture_output=True).returncode == 0:
        return
    env = dict(os.environ, VROOM_OPENMP="1", DYLD_LIBRARY_PATH=str(Path(torch.__file__).parent / "lib"))
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


def all_windows(data: WindowDataset, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Flattened inputs and labels of every window. Applies the RSSI masking once."""
    starts = range(0, len(data), batch_size)
    batches = [data.__getitems__(list(range(i, min(i + batch_size, len(data))))) for i in starts]
    return torch.cat([x.flatten(1) for x, _ in batches]).numpy(), torch.cat([y for _, y in batches]).numpy()


class XGBBaseline:
    """Nine gradient-boosted tree classifiers with early stopping on the validation windows."""

    def __init__(self, max_depth: int = 6, rounds: int = 500, learning_rate: float = 0.1, seed: int = 0) -> None:
        self.rounds = rounds
        self.params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": max_depth,
            "eta": learning_rate,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "seed": seed,
        }
        self.boosters: list[Any] = []      # a Booster, or a constant probability

    def fit(self, train: WindowDataset, val: WindowDataset) -> float:
        """Fit one booster per output. Returns the validation loss over all known labels."""
        import xgboost as xgb

        (x, y), (x_val, y_val) = all_windows(train), all_windows(val)
        for i in range(len(LABELS)):
            known, known_val = ~np.isnan(y[:, i]), ~np.isnan(y_val[:, i])
            if len(np.unique(y[known, i])) < 2 or not known_val.any():
                # Nothing to learn, or nothing to stop on: predict the (smoothed) base rate.
                self.boosters.append(float((y[known, i].sum() + 1) / (known.sum() + 2)))
                continue
            dtrain = xgb.QuantileDMatrix(x[known], y[known, i])
            dval = xgb.QuantileDMatrix(x_val[known_val], y_val[known_val, i], ref=dtrain)
            booster = xgb.train(
                self.params,
                dtrain,
                self.rounds,
                evals=[(dval, "val")],
                early_stopping_rounds=20,
                verbose_eval=False
            )
            self.boosters.append(booster[: booster.best_iteration + 1])

        known = ~np.isnan(y_val)
        p = np.clip(self.predict_array(x_val)[known], 1e-7, 1 - 1e-7).astype(np.float64)
        t = y_val[known]
        return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))

    def predict_array(self, x: np.ndarray) -> np.ndarray:
        columns = [
            np.full(len(x), booster, np.float32) if isinstance(booster, float) else booster.inplace_predict(x)
            for booster in self.boosters
        ]
        return np.stack(columns, axis=1)

    def predict(self, data: WindowDataset) -> np.ndarray:
        return self.predict_array(all_windows(data)[0])

    def save(self, run_dir: Path) -> None:
        constants = {}
        for name, booster in zip(LABELS, self.boosters):
            if isinstance(booster, float):
                constants[name] = booster
            else:
                booster.save_model(run_dir / f"{name}.ubj")
        (run_dir / "best.json").write_text(json.dumps({"constants": constants}))

    @classmethod
    def load(cls, run_dir: Path, kwargs: dict) -> "XGBBaseline":
        import xgboost as xgb

        constants = json.loads((run_dir / "best.json").read_text())["constants"]
        model = cls(**kwargs)
        for name in LABELS:
            model.boosters.append(
                constants[name] if name in constants else xgb.Booster(model_file=run_dir / f"{name}.ubj")
            )
        return model


class Persistence:
    """P(label = 1 | the same label computed on the window's last `after_s` seconds), per output.

    A row's label covers the `after_s` seconds after it, so the label of the row `after_s` seconds before the end
    of the window covers the end of the window itself. The probabilities are counted on the training windows
    (with one pseudo-count of each class); a past label that is unknown gets the plain training rate.
    """

    def __init__(self, after_s: int) -> None:
        self.after_s = after_s
        self.table: list[list[float]] = []  # per output: P(1 | past 0), P(1 | past 1), P(1 | past unknown)

    def fit(self, train: WindowDataset, val: WindowDataset) -> float:
        """Count the probabilities on train. Returns the validation loss over all known labels."""
        y, past = train.target_labels(), train.past_labels(self.after_s)
        for i in range(len(LABELS)):
            known = ~np.isnan(y[:, i])
            rate = lambda rows: float((y[rows, i].sum() + 1) / (rows.sum() + 2))  # noqa: E731
            self.table.append([rate(known & (past[:, i] == 0)), rate(known & (past[:, i] == 1)), rate(known)])
        y_val = val.target_labels()
        known = ~np.isnan(y_val)
        p, t = self.predict(val)[known].astype(np.float64), y_val[known]
        return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))

    def predict(self, data: WindowDataset) -> np.ndarray:
        past = data.past_labels(self.after_s)
        table = np.array(self.table, np.float32)  # (outputs, 3)
        index = np.where(np.isnan(past), 2, np.nan_to_num(past)).astype(int)
        return np.take_along_axis(table.T, index, axis=0)

    def save(self, run_dir: Path) -> None:
        (run_dir / "persistence.json").write_text(json.dumps({"after_s": self.after_s, "table": self.table}))

    @classmethod
    def load(cls, run_dir: Path) -> "Persistence":
        saved = json.loads((run_dir / "persistence.json").read_text())
        model = cls(saved["after_s"])
        model.table = saved["table"]
        return model
