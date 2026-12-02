"""Unlabelled drives -> labelled drives in data/labelled/

Source: data/unlabelled/<dataset>/NNNN_<drive>.csv, written by the scripts in src/intake/
Output: data/labelled/<dataset>/NNNN_<drive>.csv, with the same rows and columns plus 9 label columns,
and data/labelled/params.json, which records the options used.

Each row at second t gets one label per application and resolution:
1 if the link supports it for t+1 ... t+after_s, 0 if it doesn't, empty if that can't be told.
Empty ul_tput is filled with 0.2 x dl_tput. See data/labelled/README.md for the rules.
"""

import argparse
import json
import logging
from pathlib import Path

import coloredlogs
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNLABELLED_ROOT = PROJECT_ROOT / "data" / "unlabelled"
LABELLED_ROOT = PROJECT_ROOT / "data" / "labelled"
DRIVE_GLOB = "[0-9][0-9][0-9][0-9]_*.csv"
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"

# Application -> (throughput columns that must each reach the rate, required Mbps per resolution).
APPS = {
    "stream": (["dl_tput"], {"720p": 2.5, "1080p": 5.0, "4k": 20.0}),
    "call": (["dl_tput", "ul_tput"], {"720p": 1.2, "1080p": 3.8, "4k": 14.0}),
    "pilot": (["ul_tput"], {"720p": 2.5, "1080p": 5.0, "4k": 20.0}),
}
UL_FRACTION = 0.2  # an empty ul_tput is taken to be this fraction of dl_tput


class LabelEngine:
    """Label every drive CSV in in_dir and write the labelled copies to out_dir."""

    def __init__(
        self,
        in_dir: Path | None = None,
        out_dir: Path | None = None,
        before_s: int = 60,
        after_s: int = 20,
        buffer_s: float = 3,
        fill_s: int = 2,
        min_good: float = 1.0,
    ) -> None:
        self.in_dir = UNLABELLED_ROOT
        if in_dir is not None:
            self.in_dir = Path(in_dir)

        self.out_dir = LABELLED_ROOT
        if out_dir is not None:
            self.out_dir = Path(out_dir)

        self.before_s = before_s
        self.after_s = after_s
        self.buffer_s = buffer_s
        self.fill_s = fill_s
        self.min_good = min_good
        self.log = logging.getLogger("label")

    def run(self) -> list[Path]:
        """Label the drives in in_dir and write them to out_dir. Returns the files written."""
        src, dst = self.in_dir.resolve(), self.out_dir.resolve()
        if src == dst or dst.is_relative_to(src) or src.is_relative_to(dst):
            raise ValueError(f"--output {self.out_dir} must not overlap --input {self.in_dir}")
        if self.buffer_s >= self.after_s:
            self.log.warning(f"buffer ({self.buffer_s} s) >= look-ahead ({self.after_s} s): every stream label will be 1")

        self.log.info(f"reading {self.in_dir}")
        drives = sorted(self.in_dir.glob(f"*/{DRIVE_GLOB}"))
        if not drives:
            raise RuntimeError(f"no drive CSVs in {self.in_dir}; {self.out_dir} was left unchanged")

        for dataset in sorted({path.parent.name for path in drives}):
            folder = self.out_dir / dataset
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob(DRIVE_GLOB):
                old.unlink()

        paths, n_rows, n_labelled = [], 0, 0
        for path in drives:
            labelled = self.label_drive(pd.read_csv(path))
            out = self.out_dir / path.parent.name / path.name
            labelled.to_csv(out, index=False)
            self.log.debug(f"wrote {out.relative_to(self.out_dir)} ({len(labelled)} rows)")
            paths.append(out)
            n_rows += len(labelled)
            n_labelled += int(labelled[self.label_columns()].notna().any(axis=1).sum())

        params = {key: getattr(self, key) for key in ("before_s", "after_s", "buffer_s", "fill_s", "min_good")}
        params["ul_fraction"] = UL_FRACTION
        params["apps"] = {app: {"links": links, "mbps": rates} for app, (links, rates) in APPS.items()}
        (self.out_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")

        self.log.info(f"wrote {len(paths)} labelled drive CSVs to {self.out_dir}")
        self.log.info(f"{n_labelled:,} of {n_rows:,} rows have at least one label")
        return paths

    @staticmethod
    def label_columns() -> list[str]:
        return [f"{app}_{res}" for app, (_, rates) in APPS.items() for res in rates]

    def label_drive(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with ul_tput filled in and the label columns added."""
        df = df.copy()
        ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        sec = (ts - ts.iloc[0]).dt.total_seconds().astype(int).to_numpy()
        df["ul_tput"] = df["ul_tput"].fillna((UL_FRACTION * df["dl_tput"]).round(3))

        # 1 Hz grid: a gap of up to fill_s missing seconds copies the row before it; a longer gap stays NaN.
        seconds = np.arange(sec[-1] + 1)
        prev = np.searchsorted(sec, seconds, side="right") - 1
        gap_after = np.diff(sec, append=sec[-1] + 1)[prev] - 1
        keep = (sec[prev] == seconds) | (gap_after <= self.fill_s)
        # Look-ahead windows t+1 ... t+after_s, one per row; windows past the drive end hold NaN.
        ahead = {}
        for col in ("dl_tput", "ul_tput"):
            grid = np.where(keep, df[col].to_numpy(float)[prev], np.nan)
            padded = np.concatenate([grid, np.full(self.after_s, np.nan)])
            ahead[col] = sliding_window_view(padded[1:], self.after_s)[sec]

        # A full look-back needs before_s seconds since the drive start or the last gap longer than fill_s.
        long_gap = np.diff(sec, prepend=-np.inf) > self.fill_s + 1
        segment_start = np.maximum.accumulate(np.where(long_gap, sec, 0))
        lookback_ok = sec - segment_start >= self.before_s - 1

        for app, (links, rates) in APPS.items():
            known = lookback_ok & ~np.logical_or.reduce([np.isnan(ahead[col]).any(axis=1) for col in links])
            for res, rate in rates.items():
                if app == "stream":
                    ok = self.no_stall(ahead["dl_tput"], rate)
                else:
                    good = np.logical_and.reduce([ahead[col] >= rate for col in links])
                    ok = good.mean(axis=1) >= self.min_good
                df[f"{app}_{res}"] = pd.Series(np.where(known, ok, np.nan), index=df.index).astype("Int8")
        return df

    def no_stall(self, dl: np.ndarray, rate: float) -> np.ndarray:
        """True where a buffer that starts full never runs dry.

        Each second it gains dl/rate seconds of video, plays 1 s, and holds at most buffer_s seconds.
        """
        buffer = np.full(len(dl), float(self.buffer_s))
        ok = np.ones(len(dl), dtype=bool)
        for column in dl.T:
            buffer = np.minimum(buffer + column / rate - 1, self.buffer_s)
            ok &= buffer >= 0
        return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="unlabelled data folder (default: data/unlabelled/)"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output folder (default: data/labelled/)"
    )
    parser.add_argument(
        "--before-s",
        type=int,
        default=60,
        help="look-back in seconds; rows with less data behind them get no labels (default: 60)"
    )
    parser.add_argument(
        "--after-s",
        type=int,
        default=20,
        help="look-ahead in seconds that each label covers (default: 20)"
    )
    parser.add_argument(
        "--buffer-s",
        type=float,
        default=3,
        help="streaming buffer in seconds of video, full at the start of the look-ahead (default: 3)"
    )
    parser.add_argument(
        "--fill-s",
        type=int,
        default=2,
        help="missing seconds in a row that are filled from the previous second (default: 2)"
    )
    parser.add_argument(
        "--min-good",
        type=float,
        default=1.0,
        help="fraction of look-ahead seconds that must meet the rate for call and pilot (default: 1.0)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="show debug logs"
    )
    args = parser.parse_args()
    if args.before_s < 1 or args.after_s < 1 or args.fill_s < 0 or args.buffer_s < 0:
        parser.error("--before-s and --after-s must be >= 1; --fill-s and --buffer-s must be >= 0")
    if not 0 < args.min_good <= 1:
        parser.error("--min-good must be in (0, 1]")
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    label_engine = LabelEngine(
        args.input, args.output, args.before_s, args.after_s, args.buffer_s, args.fill_s, args.min_good
    )
    label_engine.run()


if __name__ == "__main__":
    main()
