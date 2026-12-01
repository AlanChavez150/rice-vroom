"""Irish 5G production dataset (Cork) -> data/unlabelled/irish/NNNN_<app>_<start>.csv

Source: data/raw_data/5Gdataset/5G-production-dataset/{Download,Netflix,Amazon_Prime}/Driving/**.csv
(``extracted/5G-production-dataset`` is an identical copy and is not read).
https://github.com/uccmisl/5Gdataset

- One drive per Driving trace file. Static traces are skipped, and so is any
  trace with no LTE/5G rows.
- Only NetworkMode LTE (rat 4G) and 5G (rat 5G, NSA) rows are kept; 3G/2G rows
  are dropped. On 5G rows the signal metrics are the LTE-anchor values.
- SNR becomes SINR. In the source, "-" means missing.
- DL_bitrate / UL_bitrate are kbps and become Mbps.
- When the app is idle (State == "I"), dl_tput and ul_tput are left empty,
  because a buffered video player that is not downloading says nothing about
  the link. This is applied before 1 Hz binning, so a second averages only its
  non-idle rows.
- Timestamps are Irish local time (Europe/Dublin) and are converted to UTC.
"""

import argparse
from datetime import datetime

import coloredlogs
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake

APPS = {"Download": "download", "Netflix": "netflix", "Amazon_Prime": "amazon"}
RAT = {"LTE": "4G", "5G": "5G"}


class IrishIntake(DriveIntake):
    name = "irish"
    raw_subdir = "5Gdataset"

    def load_drives(self):
        root = self.raw_dir / "5G-production-dataset"
        files = sorted(root.glob("*/Driving/**/*.csv"))
        if not files:
            raise FileNotFoundError(f"no Driving traces found under {root}")
        self.log.info("found %d Driving trace files", len(files))

        idle_rows = 0
        for path in files:
            rows, n_idle = self.load_trace(path)
            if rows.empty:
                self.log.info("skipping %s: no LTE/5G rows", path.relative_to(root))
                continue
            idle_rows += n_idle
            app = APPS[path.relative_to(root).parts[0]]
            start = datetime.strptime(path.stem, "B_%Y.%m.%d_%H.%M.%S")
            yield f"{app}_{self.drive_time(start)}", rows
        self.log.info("throughput left empty on %s idle (State=I) rows", f"{idle_rows:,}")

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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    IrishIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level=args.log_level, fmt=LOG_FORMAT)
    IrishIntake(args.raw, args.out).run()


if __name__ == "__main__":
    main()
