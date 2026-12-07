"""Labelled drives -> fixed-length input windows for the models.

Source: data/labelled/<dataset>/NNNN_<drive>.csv, written by src/label/label_engine.py. Each CSV has the columns
of data/unlabelled/ plus the nine label columns in schema.LABELS. A label is 1, 0, or empty when it is unknown;
the labels in schema.UNRELIABLE_LABELS are read as unknown.

- The folder has no train/test split, so a fixed TEST_FRACTION of each dataset's seconds is the test set, in
  whole groups of parallel drives (see split_test). Validation drives are held out of the rest the same way.
- Each drive is put on an unbroken 1 Hz grid, so a window of T steps always covers T seconds. Missing
  seconds and missing values are 0 after scaling, and a second set of channels marks what was observed.
- The window that ends at second t (inclusive) is paired with the labels of row t.

Run this file to check a labelled folder and print its statistics.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import coloredlogs
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from schema import (
    DATASETS, DRIVE_GLOB, FEATURE_SETS, LABELS, MIN_RSRP_DBM, RADIO_FEATURES, TEST_FRACTION, TEST_SPLIT_SEED,
    TPUT_FEATURES, UNRELIABLE_LABELS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELLED_ROOT = PROJECT_ROOT / "data" / "labelled"
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"

SPLITS = ["train", "test"]

log = logging.getLogger("dataset")


@dataclass
class Drive:
    """One labelled drive on a 1 Hz grid. Missing values and unknown labels are NaN."""

    dataset: str
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    features: np.ndarray  # (seconds, features)
    labels: np.ndarray    # (seconds, 9)
    has_radio: np.ndarray  # (seconds,) any radio indicator was observed
    has_tput: bool = True  # any throughput was logged, i.e. the drive can be labelled at all


# ------------------------------------------------------------------ loading


def read_drive(path: Path, dataset: str, features: list[str]) -> Drive:
    """Read one labelled CSV and put it on an unbroken 1 Hz grid."""
    rows = pd.read_csv(path)
    missing = [col for col in ["timestamp"] + RADIO_FEATURES + features + LABELS if col not in rows.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (label names are set in src/model/schema.py)")
    if rows.empty:
        raise ValueError(f"{path}: no rows")

    labels = rows[LABELS].apply(pd.to_numeric)  # also accepts True/False
    if not (labels.isna() | labels.isin([0, 1])).all(axis=None):
        raise ValueError(f"{path}: labels must be 0, 1 or empty")

    rows[LABELS] = labels.astype(float)
    rows[UNRELIABLE_LABELS.get(dataset, [])] = np.nan
    rows["RSRP"] = rows["RSRP"].where(rows["RSRP"] >= MIN_RSRP_DBM)
    rows.index = pd.DatetimeIndex(pd.to_datetime(rows["timestamp"], utc=True))
    if not rows.index.is_monotonic_increasing or rows.index.has_duplicates:
        raise ValueError(f"{path}: timestamps are not strictly increasing")

    grid = pd.date_range(rows.index[0], rows.index[-1], freq="s")
    if not rows.index.isin(grid).all():
        raise ValueError(f"{path}: timestamps are not whole seconds apart")
    has_tput = bool(rows[[col for col in TPUT_FEATURES if col in rows]].notna().any(axis=None))
    rows = rows[list(dict.fromkeys(RADIO_FEATURES + features)) + LABELS].reindex(grid)

    values = rows[features].to_numpy(np.float32, copy=True)
    for col, feature in enumerate(features):
        if feature in TPUT_FEATURES:
            values[:, col] = np.log1p(values[:, col])  # throughput spans several orders of magnitude

    return Drive(
        dataset=dataset,
        name=path.stem,
        start=grid[0],
        end=grid[-1],
        features=values,
        labels=rows[LABELS].to_numpy(np.float32, copy=True),
        has_radio=rows[RADIO_FEATURES].notna().any(axis=1).to_numpy(),
        has_tput=has_tput,
    )


def load_drives(root: Path, split: str, features: list[str], datasets: list[str] | None = None) -> list[Drive]:
    """Read every drive of one split ("train" or "test") of the chosen datasets (default: all)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    paths = sorted(root.glob(f"*/{DRIVE_GLOB}"))
    unknown = {path.parent.name for path in paths} - set(DATASETS)
    if unknown:
        raise ValueError(f"{root}: unknown dataset folders {sorted(unknown)}; expected some of {DATASETS}")

    drives = [
        read_drive(path, path.parent.name, features)
        for path in paths
        if datasets is None or path.parent.name in datasets
    ]
    train, test = split_test(drives)
    drives = train if split == "train" else test
    if not drives:
        raise FileNotFoundError(f"no labelled {split} drives in {root}")
    return drives


def split_test(drives: list[Drive]) -> tuple[list[Drive], list[Drive]]:
    """Fixed train/test split: TEST_FRACTION of each dataset's seconds.

    Each dataset is split on its own with its own seed, so the test drives of a dataset do not depend on
    which other datasets are loaded.
    """
    train, test = [], []
    for dataset in sorted({drive.dataset for drive in drives}):
        own = [drive for drive in drives if drive.dataset == dataset]
        rng = np.random.default_rng([TEST_SPLIT_SEED, DATASETS.index(dataset)])
        kept, held = hold_out_groups(group_parallel_drives(own), TEST_FRACTION, rng)
        train += kept
        test += held
    return train, test


def hold_out_groups(
    groups: list[list[Drive]], fraction: float, rng: np.random.Generator
) -> tuple[list[Drive], list[Drive]]:
    """Move random whole groups into the held-out set until it has about `fraction` of the seconds.

    Sizes count every second of a group, and groups without any throughput (which cannot be labelled) are never
    held out. Neither depends on the labels, so relabelling the same drives (e.g. with another look-ahead)
    keeps the same split.
    """
    sizes = [sum(len(d.labels) for d in group) if any(d.has_tput for d in group) else 0 for group in groups]
    budget = fraction * sum(sizes)
    kept, held = [], []
    for i in rng.permutation(len(groups)):
        if 0 < sizes[i] <= budget:
            held += groups[i]
            budget -= sizes[i]
        else:
            kept += groups[i]
    return kept, held


def group_parallel_drives(drives: list[Drive]) -> list[list[Drive]]:
    """Group the drives of each dataset that overlap in time.

    Berlin's cars and Vienna's phones logged in parallel, so their drives share conditions and must not be
    split between train and validation.
    """
    groups, group_end = [], None
    for drive in sorted(drives, key=lambda d: (d.dataset, d.start)):
        if groups and groups[-1][0].dataset == drive.dataset and drive.start <= group_end:
            groups[-1].append(drive)
            group_end = max(group_end, drive.end)
        else:
            groups.append([drive])
            group_end = drive.end
    return groups


def split_validation(drives: list[Drive], fraction: float, seed: int) -> tuple[list[Drive], list[Drive]]:
    """Hold out about `fraction` of each dataset's labelled seconds for validation, without splitting a group."""
    groups = group_parallel_drives(drives)
    train, val = [], []
    for dataset in sorted({drive.dataset for drive in drives}):
        own = [group for group in groups if group[0].dataset == dataset]
        rng = np.random.default_rng([seed, DATASETS.index(dataset)])
        kept, held = hold_out_groups(own, fraction, rng)
        train += kept
        val += held
        if not held:
            log.warning(f"{dataset}: no group of drives is small enough to hold out, so it has no validation data")
    return train, val


# ------------------------------------------------------------------ scaling


@dataclass
class Scaler:
    """Standardises the features. Fitted on training drives only."""

    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, drives: list[Drive]) -> "Scaler":
        stacked = np.concatenate([drive.features for drive in drives]).astype(np.float64)
        if np.isnan(stacked).all(axis=0).any():
            raise ValueError("a feature has no values in the training drives")
        std = np.nanstd(stacked, axis=0)
        std[std == 0] = 1.0
        return cls(np.nanmean(stacked, axis=0).tolist(), std.tolist())

    def transform(self, features: np.ndarray) -> np.ndarray:
        """(seconds, F) with NaN -> (seconds, 2F): scaled values with gaps as 0, then 1/0 observed flags."""
        scaled = (features - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
        observed = ~np.isnan(features)
        return np.concatenate([np.where(observed, scaled, 0), observed], axis=1).astype(np.float32)


# ------------------------------------------------------------------ windows


class WindowDataset(Dataset):
    """Every usable window of a list of drives, cut on the fly to avoid copying the overlaps.

    Second t of a drive is used if at least one of its labels is known, and the `warmup` seconds up to t exist
    and have radio measurements in at least `min_observed` of them. With the same warmup, models with different
    window lengths are trained and tested on exactly the same seconds.

    rssi_mask_prob: chance of hiding RSSI for a whole window (training augmentation).
    input_noise: std of Gaussian noise added to the observed scaled values (training augmentation).
    """

    def __init__(
        self,
        drives: list[Drive],
        scaler: Scaler,
        features: list[str],
        window: int,
        warmup: int,
        stride: int = 1,
        min_observed: float = 0.5,
        rssi_mask_prob: float = 0.0,
        input_noise: float = 0.0,
    ) -> None:
        if not 1 <= window <= warmup:
            raise ValueError(f"window ({window}) must be between 1 and warmup ({warmup})")
        self.warmup = warmup
        self.rssi_mask_prob = rssi_mask_prob
        self.input_noise = input_noise
        self.n_features = len(features)
        self.rssi_cols = [features.index("RSSI"), features.index("RSSI") + len(features)] if "RSSI" in features else []
        self.offsets = torch.arange(-window + 1, 1)

        groups = group_parallel_drives(drives)
        group_of = {id(drive): i for i, group in enumerate(groups) for drive in group}

        inputs, labels, ends, dataset_ids, group_ids = [], [], [], [], []
        offset = 0
        for drive in drives:
            seen = np.concatenate([[0], np.cumsum(drive.has_radio)])
            known = ~np.isnan(drive.labels).all(axis=1)
            t = np.arange(warmup - 1, len(known))
            enough = seen[t + 1] - seen[t + 1 - warmup] >= min_observed * warmup
            t = t[known[t] & enough][::stride]

            inputs.append(scaler.transform(drive.features))
            labels.append(drive.labels)
            ends.append(t + offset)
            dataset_ids.append(np.full(len(t), DATASETS.index(drive.dataset)))
            group_ids.append(np.full(len(t), group_of[id(drive)]))
            offset += len(known)

        self.inputs = torch.from_numpy(np.concatenate(inputs))
        self.labels = torch.from_numpy(np.concatenate(labels))
        self.ends = torch.from_numpy(np.concatenate(ends))
        self.dataset_ids = np.concatenate(dataset_ids)
        self.group_ids = np.concatenate(group_ids)  # drives logged at the same time share one (for bootstrap.py)
        if len(self.ends) == 0:
            raise ValueError("no usable windows: check the labels, --window and --warmup")

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.__getitems__([index])
        return x[0], y[0]

    def __getitems__(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Cut a whole batch at once: inputs (batch, window, 2F) and labels (batch, 9)."""
        ends = self.ends[indices]
        x = self.inputs[ends[:, None] + self.offsets]
        if self.input_noise > 0:
            values, observed = x[..., : self.n_features], x[..., self.n_features :]
            values += self.input_noise * torch.randn_like(values) * observed  # gaps stay 0
        if self.rssi_mask_prob > 0:
            hide = torch.rand(len(ends)) < self.rssi_mask_prob
            for col in self.rssi_cols:
                x[hide, :, col] = 0.0
        return x, self.labels[ends]

    def target_labels(self) -> np.ndarray:
        """Labels of every window, in order."""
        return self.labels[self.ends].numpy()

    def past_labels(self, seconds: int) -> np.ndarray:
        """Labels of the row `seconds` before each window's end. With a look-ahead of that many seconds, they
        describe the throughput of the window's own last seconds (used by the persistence baseline)."""
        if not 0 < seconds < self.warmup:
            raise ValueError(f"{seconds} s must be shorter than the warmup ({self.warmup} s)")
        return self.labels[self.ends - seconds].numpy()

    def base_rates(self) -> list[float]:
        """Share of known labels that are 1, for each output (0.5 if none are known)."""
        labels = self.target_labels()
        known = ~np.isnan(labels)
        positives = np.where(known, labels, 0).sum(axis=0)
        total = known.sum(axis=0)
        return np.where(total > 0, positives / np.maximum(total, 1), 0.5).tolist()


def make_loader(
    dataset: WindowDataset, batch_size: int, shuffle: bool = False, seed: int = 0, samples: int | None = None
) -> DataLoader:
    """samples: draw only this many random windows per pass (a new draw each pass) instead of all of them."""
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if samples and samples < len(dataset):
        sampler, shuffle = RandomSampler(dataset, num_samples=samples, generator=generator), False
    # WindowDataset already returns whole batches, so there is nothing left to collate.
    return DataLoader(dataset, batch_size, shuffle=shuffle, sampler=sampler, collate_fn=lambda batch: batch,
                      generator=None if sampler else generator)


# ---------------------------------------------------------------------- CLI


def describe(root: Path) -> pd.DataFrame:
    """Measured properties of each dataset, used in the README to explain the results.

    sinr_tput_corr     Spearman rank correlation of SINR and downlink throughput over all seconds; _4g and _5g on
                       the seconds of that technology only. The signal columns are always the LTE anchor's
                       (data/unlabelled/README.md), while 5G throughput includes the NR link.
    sinr_autocorr_10s  Pearson correlation of SINR with itself 10 s later, within drives, averaged over drives:
                       how much the current signal says about the signal 10 s ahead.
    Irish download drives, documented as saturating the link, are also described on their own.
    """
    rows = []
    for dataset in DATASETS:
        paths = sorted((root / dataset).glob(DRIVE_GLOB))
        if not paths:
            continue
        drives = [pd.read_csv(path) for path in paths]
        rows.append(describe_drives(dataset, drives))
        if dataset == "irish":
            rows.append(describe_drives("irish (download)", [d for p, d in zip(paths, drives) if "download" in p.stem.lower()]))
    return pd.DataFrame(rows)


def describe_drives(name: str, drives: list[pd.DataFrame]) -> dict:
    data = pd.concat(drives)
    data[UNRELIABLE_LABELS.get(name, [])] = np.nan

    def corr(rows: pd.DataFrame) -> float:
        both = rows[["SINR", "dl_tput"]].dropna()
        return round(both["SINR"].corr(both["dl_tput"], method="spearman"), 2) if len(both) > 100 else np.nan

    lagged = []
    for drive in drives:
        sinr = drive["SINR"].to_numpy(float)
        now, later = sinr[:-10], sinr[10:]
        ok = ~np.isnan(now) & ~np.isnan(later)
        if ok.sum() > 30 and now[ok].std() > 0 and later[ok].std() > 0:
            lagged.append(np.corrcoef(now[ok], later[ok])[0, 1])
    return {
        "dataset": name,
        "drives": len(drives),
        "hours": round(len(data) / 3600, 1),
        "5g_share": round((data["rat"] == "5G").mean(), 2),
        "rssi_logged": round(data["RSSI"].notna().mean(), 2),
        "median_dl_mbps": round(data["dl_tput"].median(), 1),
        "sinr_tput_corr": corr(data),
        "sinr_tput_corr_4g": corr(data[data["rat"] == "4G"]),
        "sinr_tput_corr_5g": corr(data[data["rat"] == "5G"]),
        "sinr_autocorr_10s": round(float(np.mean(lagged)), 2),
        "stream_4k_rate": round(data["stream_4k"].mean(), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=LABELLED_ROOT,
        help="labelled data folder (default: data/labelled/)"
    )
    args = parser.parse_args()
    coloredlogs.install(level="INFO", fmt=LOG_FORMAT)

    rows = []
    for split in SPLITS:
        drives = load_drives(args.input, split, FEATURE_SETS["radio"])
        for dataset in DATASETS:
            own = [drive for drive in drives if drive.dataset == dataset]
            if not own:
                log.warning(f"{split}: no {dataset} drives")
                continue
            labels = pd.DataFrame(np.concatenate([drive.labels for drive in own]), columns=LABELS)
            rows.append({
                "split": split,
                "dataset": dataset,
                "drives": len(own),
                "labelled_s": int(labels.notna().any(axis=1).sum()),
                **labels.mean().round(3),
            })
    print("Share of known labels that are 1 (NaN = no known labels):")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nMeasured properties of the datasets (see describe()):")
    print(describe(args.input).to_string(index=False))


if __name__ == "__main__":
    main()
