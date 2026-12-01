"""Base class for the dataset intake scripts in ``src/intake/``.

Each intake script defines a derived subclass that reads a raw dataset and parses it into a common format.
Output files have the form:

    data/unlabelled/<name>/NNNN_<drive>.csv

Output columns:

    timestamp  UTC, except Berlin, which is in Berlin local time with its UTC offset
    rat       "4G" or "5G"
    RSRP       dBm
    RSRQ       dB
    SINR       dB
    RSSI       dBm
    dl_tput    Mbps
    ul_tput    Mbps

Data is rounded down to the nearest second and duplicate measurements in the same second are averaged.
No filler rows are inserted, no interpolation is done, and missing values are left empty.

"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

DB_COLS = ["RSRP", "RSRQ", "SINR", "RSSI"]
TPUT_COLS = ["dl_tput", "ul_tput"]
METRICS = DB_COLS + TPUT_COLS
OUT_COLS = ["timestamp", "rat"] + METRICS
RATS = ("4G", "5G")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw_data"
OUTPUT_GLOB = "[0-9][0-9][0-9][0-9]_*.csv"
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


class DriveIntake:
    """Turn one raw dataset into per-drive CSVs.

    Subclasses pass their name and raw data folder to __init__ and implement load_drives().
    """

    def __init__(self, name: str, raw_subdir: str, raw_dir: Path | None, out_dir: Path | None) -> None:
        self.raw_dir = RAW_ROOT / raw_subdir
        if raw_dir is not None:
            self.raw_dir = Path(raw_dir)

        self.out_dir = PROJECT_ROOT / "data" / "unlabelled" / name
        if out_dir is not None:
            self.out_dir = Path(out_dir)

        self.log = logging.getLogger(f"intake.{name}")

    # ------------------------------------------------------------------ CLI

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        """Add the --input, --output and --debug options."""
        parser.add_argument(
            "-i",
            "--input",
            type=Path,
            help="raw dataset folder (default: the dataset's folder in data/raw_data/)"
        )
        parser.add_argument(
            "-o",
            "--output",
            type=Path,
            help="output folder (default: data/unlabelled/<dataset>/)"
        )
        parser.add_argument(
            "--debug",
            action="store_true",
            help="show debug logs"
        )

    # -------------------------------------------------------- subclass hook

    def load_drives(self) -> list[tuple[str, pd.DataFrame]]:
        """Return a list of (drive_name, rows) pairs.

        rows has a timezone-aware timestamp, rat and the six metrics in output units.
        """
        raise NotImplementedError

    # ------------------------------------------------------------- pipeline

    def run(self) -> list[Path]:
        """Load, bin, number and write every drive. Returns the files written."""
        self.check_out_dir()
        self.log.info(f"reading {self.raw_dir}")
        drives, names, raw_rows = [], set(), 0
        for drive_name, rows in self.load_drives():
            if drive_name in names:
                raise ValueError(f"duplicate drive name {drive_name!r}")
            names.add(drive_name)
            bad_time = rows["timestamp"].isna()
            if bad_time.any():
                n_bad = int(bad_time.sum())
                self.log.warning(f"{drive_name}: dropping {n_bad} rows whose local time is ambiguous (daylight saving)")
                rows = rows[~bad_time]
            if rows.empty:
                self.log.warning(f"{drive_name}: no rows left, skipping drive")
                continue
            raw_rows += len(rows)
            drives.append((drive_name, self.bin_1hz(rows)))

        if not drives:
            raise RuntimeError(f"no drives were produced; {self.out_dir} was left unchanged")

        # Number the drives by start time; ties (parallel cars) are broken by name.
        drives.sort(key=lambda d: (d[1]["timestamp"].iloc[0], d[0]))

        self.reset_out_dir()
        paths, out_rows = [], 0
        for index, (drive_name, binned) in enumerate(drives):
            path = self.out_dir / f"{index:04d}_{drive_name}.csv"
            self.write_drive(binned, path)
            self.log.debug(f"wrote {path.name} ({len(binned)} rows)")
            paths.append(path)
            out_rows += len(binned)

        self.log.info(f"wrote {len(paths)} drive CSVs to {self.out_dir}")
        self.log.info(f"binned {raw_rows:,} raw rows into {out_rows:,} 1 Hz rows")
        return paths

    def bin_1hz(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Average one drive's rows into one row per second."""
        ts = rows["timestamp"]
        if ts.dt.tz is None:
            raise ValueError("timestamp must be timezone-aware")
        unknown = set(rows["rat"].unique()) - set(RATS)
        if unknown:
            raise ValueError(f"unexpected rat values: {unknown}")

        second = ts.dt.floor("s").rename("timestamp")
        binned = rows[METRICS].astype(float).groupby(second).mean()
        is_5g = rows["rat"].eq("5G").groupby(second).any()
        binned["rat"] = np.where(is_5g, "5G", "4G")
        return binned.reset_index()[OUT_COLS]

    def check_out_dir(self) -> None:
        """Raise an error if the output folder is inside the raw data."""
        out = self.out_dir.resolve()
        for protected in {RAW_ROOT.resolve(), self.raw_dir.resolve()}:
            if out == protected or out.is_relative_to(protected):
                raise ValueError(f"--output {self.out_dir} is inside the raw data folder {protected}")

    def reset_out_dir(self) -> None:
        """Create the output folder and delete the NNNN_*.csv files from earlier runs."""
        self.check_out_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stale = list(self.out_dir.glob(OUTPUT_GLOB))
        for old in stale:
            old.unlink()
        if stale:
            self.log.debug(f"removed {len(stale)} old CSVs from {self.out_dir}")

    def write_drive(self, binned: pd.DataFrame, path: Path) -> None:
        """Write one binned drive to a CSV, with rounded values.

        UTC timestamps end in Z (2024-02-12T08:27:43Z), others in their UTC offset (2021-06-22T09:49:00+02:00).
        """
        ts = binned["timestamp"]
        if not ts.is_monotonic_increasing or ts.duplicated().any():
            raise ValueError(f"{path.name}: timestamps are not strictly increasing")
        out = binned[OUT_COLS].copy()
        if str(ts.dt.tz) == "UTC":
            out["timestamp"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            out["timestamp"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%S%:z")
        out[DB_COLS] = out[DB_COLS].round(2)
        out[TPUT_COLS] = out[TPUT_COLS].round(3)
        out.to_csv(path, index=False)

    # -------------------------------------------------------------- helpers

    @staticmethod
    def to_utc(ts: pd.Series, assume_tz: str = "UTC") -> pd.Series:
        """Convert ts to UTC. Times without a time zone are read as assume_tz.

        Local times that are ambiguous because of a daylight-saving change become NaT.
        """
        ts = pd.to_datetime(ts)
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(assume_tz, ambiguous="NaT", nonexistent="NaT")
        return ts.dt.tz_convert("UTC")

    @staticmethod
    def drive_time(ts: pd.Timestamp) -> str:
        """Format a drive start time for use in a file name."""
        return ts.strftime("%Y-%m-%d_%H-%M-%S")

    @staticmethod
    def split_on_gap(ts: pd.Series, key: pd.Series | None = None, gap_s: float = 60) -> pd.Series:
        """Number the drives in rows that are already sorted.

        A new drive starts after a gap of more than gap_s seconds, a step back in time, or a change in key.
        """
        dt = ts.diff().dt.total_seconds()
        new = dt.isna() | (dt > gap_s) | (dt < 0)
        if key is not None:
            new |= key.ne(key.shift())
        return new.cumsum().rename("drive")
