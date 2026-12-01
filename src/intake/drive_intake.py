"""Central base class for the per-dataset intake scripts in ``src/intake/``.

Each ``<name>.py`` script defines a :class:`DriveIntake` subclass that reads
one raw dataset and yields its drives. The base class bins every drive to 1 Hz,
numbers the drives in order of start time, and writes::

    data/unlabelled/<name>/NNNN_<drive>.csv

Output columns, in order::

    timestamp  UTC, ISO 8601, whole seconds (e.g. 2024-02-12T08:27:43Z)
    rat        "4G" or "5G": "5G" if the UE was in 5G-NSA mode (NR attached) in
               any row of that second
    RSRP       dBm  \
    RSRQ       dB    | LTE (anchor) cell values, also on 5G-NSA rows
    SINR       dB    |
    RSSI       dBm  /
    dl_tput    Mbps  total UE throughput (on 5G-NSA rows: LTE leg + NR leg)
    ul_tput    Mbps

1 Hz binning: timestamps are floored to the second and each metric is averaged
over the rows in that second, ignoring NaNs. There is exactly one row per
second. Seconds without rows are skipped, with no filler rows and no
interpolation. Metrics a dataset does not have are left empty.
"""

import argparse
import logging
from collections.abc import Iterator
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
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class DriveIntake:
    """Turn one raw dataset into per-drive CSVs.

    Subclasses set :attr:`name` and :attr:`raw_subdir` and implement
    :meth:`load_drives`. Calling :meth:`run` does the rest.
    """

    #: Output folder name under data/unlabelled/ and logger name.
    name: str = ""
    #: Raw dataset folder under data/raw_data/.
    raw_subdir: str = ""

    def __init__(self, raw_dir: Path, out_dir: Path) -> None:
        self.raw_dir = Path(raw_dir)
        self.out_dir = Path(out_dir)
        self.log = logging.getLogger(f"intake.{self.name}")

    # ------------------------------------------------------------------ CLI

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Add the ``--raw``, ``--out`` and ``--log-level`` options every intake script shares."""
        parser.add_argument(
            "--raw",
            type=Path,
            default=RAW_ROOT / cls.raw_subdir,
            help="raw dataset folder (default: %(default)s)",
        )
        parser.add_argument(
            "--out",
            type=Path,
            default=PROJECT_ROOT / "data" / "unlabelled" / cls.name,
            help="output folder for the per-drive CSVs (default: %(default)s)",
        )
        parser.add_argument(
            "--log-level", default="INFO", choices=LOG_LEVELS, help="logging level (default: %(default)s)"
        )

    # -------------------------------------------------------- subclass hook

    def load_drives(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield ``(drive_name, rows)`` pairs.

        ``rows`` has a tz-aware UTC ``timestamp`` column, ``rat`` and the six
        metrics in output units. Rows may be at any rate; :meth:`run` bins them.
        """
        raise NotImplementedError

    # ------------------------------------------------------------- pipeline

    def run(self) -> list[Path]:
        """Load, bin, number and write every drive. Returns the files written."""
        self.check_out_dir()
        self.log.info("reading %s", self.raw_dir)
        drives, names, raw_rows = [], set(), 0
        for drive_name, rows in self.load_drives():
            if drive_name in names:
                raise ValueError(f"duplicate drive name {drive_name!r}")
            names.add(drive_name)
            bad_time = rows["timestamp"].isna()
            if bad_time.any():
                self.log.warning(
                    "%s: dropping %d rows whose local time does not map to UTC (daylight-saving change)",
                    drive_name,
                    int(bad_time.sum()),
                )
                rows = rows[~bad_time]
            if rows.empty:
                self.log.warning("%s: no rows left, skipping drive", drive_name)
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
            self.log.debug("wrote %s (%d rows)", path.name, len(binned))
            paths.append(path)
            out_rows += len(binned)

        self.log.info(
            "wrote %d drive CSVs to %s (%s raw rows -> %s 1 Hz rows)",
            len(paths),
            self.out_dir,
            f"{raw_rows:,}",
            f"{out_rows:,}",
        )
        return paths

    def bin_1hz(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Average one drive's rows into whole-second bins (see the module docstring)."""
        ts = rows["timestamp"]
        if ts.dt.tz is None or str(ts.dt.tz) != "UTC":
            raise ValueError("timestamp must be tz-aware UTC")
        unknown = set(rows["rat"].unique()) - set(RATS)
        if unknown:
            raise ValueError(f"unexpected rat values: {unknown}")

        second = ts.dt.floor("s").rename("timestamp")
        binned = rows[METRICS].astype(float).groupby(second).mean()
        is_5g = rows["rat"].eq("5G").groupby(second).any()
        binned["rat"] = np.where(is_5g, "5G", "4G")
        return binned.reset_index()[OUT_COLS]

    def check_out_dir(self) -> None:
        """Refuse an output folder that could overwrite or delete raw data."""
        out = self.out_dir.resolve()
        for protected in {RAW_ROOT.resolve(), self.raw_dir.resolve()}:
            if out == protected or out.is_relative_to(protected):
                raise ValueError(f"--out {self.out_dir} is inside the raw data folder {protected}")

    def reset_out_dir(self) -> None:
        """Create the output folder and delete the drive CSVs a previous run left in it.

        Only numbered drive files (NNNN_*.csv) are removed; other files are kept.
        """
        self.check_out_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stale = list(self.out_dir.glob(OUTPUT_GLOB))
        for old in stale:
            old.unlink()
        if stale:
            self.log.debug("removed %d old CSVs from %s", len(stale), self.out_dir)

    def write_drive(self, binned: pd.DataFrame, path: Path) -> None:
        """Write one binned drive with fixed columns, ISO-Z timestamps and rounding."""
        ts = binned["timestamp"]
        if not ts.is_monotonic_increasing or ts.duplicated().any():
            raise ValueError(f"{path.name}: timestamps are not strictly increasing")
        out = binned[OUT_COLS].copy()
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        out[DB_COLS] = out[DB_COLS].round(2)
        out[TPUT_COLS] = out[TPUT_COLS].round(3)
        out.to_csv(path, index=False)

    # -------------------------------------------------------------- helpers

    @staticmethod
    def to_utc(ts: pd.Series, assume_tz: str = "UTC") -> pd.Series:
        """Return ``ts`` as tz-aware UTC. Naive values are read as ``assume_tz``.

        Local times that are repeated or skipped by a daylight-saving change
        become NaT; :meth:`run` drops those rows with a warning.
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
        """Number drives along the rows in their current order.

        A new drive starts when the time step from the previous row is more than
        ``gap_s`` seconds (or negative), or when ``key`` changes value. The
        caller sorts first: by time for one device, or by (operator, time) for
        parallel devices.
        """
        dt = ts.diff().dt.total_seconds()
        new = dt.isna() | (dt > gap_s) | (dt < 0)
        if key is not None:
            new |= key.ne(key.shift())
        return new.cumsum().rename("drive")
