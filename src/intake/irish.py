"""Irish 5G production dataset (Cork) -> data/unlabelled/irish/NNNN_<app>_<start>.csv

Source: data/raw_data/5Gdataset/5G-production-dataset/{Download,Netflix,Amazon_Prime}/Driving/
https://github.com/uccmisl/5Gdataset

- One drive per Driving trace file. Static traces are not used.
- Only LTE and 5G rows are kept.
- Throughput is left empty while the app is idle.
- Timestamps are converted from Irish local time to UTC.
"""

import argparse
from datetime import datetime

import coloredlogs
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake

APPS = {"Download": "download", "Netflix": "netflix", "Amazon_Prime": "amazon"}
RAT = {"LTE": "4G", "5G": "5G"}


class IrishIntake(DriveIntake):
    def __init__(self, raw_dir=None, out_dir=None) -> None:
        super().__init__("irish", "5Gdataset", raw_dir, out_dir)

    def load_drives(self):
        root = self.raw_dir / "5G-production-dataset"
        files = sorted(root.glob("*/Driving/**/*.csv"))
        if not files:
            raise FileNotFoundError(f"no Driving traces found under {root}")
        self.log.info(f"found {len(files)} Driving trace files")

        drives = []
        idle_rows = 0
        for path in files:
            rows, n_idle = self.load_trace(path)
            if rows.empty:
                self.log.info(f"skipping {path.relative_to(root)}: no LTE/5G rows")
                continue
            idle_rows += n_idle
            app = APPS[path.relative_to(root).parts[0]]
            start = datetime.strptime(path.stem, "B_%Y.%m.%d_%H.%M.%S")
            drives.append((f"{app}_{self.drive_time(start)}", rows))
        self.log.info(f"throughput left empty on {idle_rows:,} idle (State=I) rows")
        return drives

    def load_trace(self, path):
        """Return one trace's LTE/5G rows in output units and its idle-row count."""
        raw = pd.read_csv(path, na_values="-")
        raw = raw[raw["NetworkMode"].isin(list(RAT))]
        idle = raw["State"].eq("I")
        timestamp = pd.to_datetime(raw["Timestamp"], format="%Y.%m.%d_%H.%M.%S")
        rows = pd.DataFrame(
            {
                "timestamp": self.to_utc(timestamp, assume_tz="Europe/Dublin"),
                "rat": raw["NetworkMode"].map(RAT),
                "RSRP": raw["RSRP"],
                "RSRQ": raw["RSRQ"],
                "SINR": raw["SNR"],
                "RSSI": raw["RSSI"],
                "dl_tput": (raw["DL_bitrate"] / 1e3).mask(idle),
                "ul_tput": (raw["UL_bitrate"] / 1e3).mask(idle),
            }
        )
        return rows, int(idle.sum())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    IrishIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    intake_engine = IrishIntake(args.input, args.output)
    intake_engine.run()


if __name__ == "__main__":
    main()
