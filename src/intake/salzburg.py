"""Salzburg (SRFG) LTE drive-test dataset -> data/unlabelled/salzburg/NNNN_<trip>.csv

Source: data/raw_data/wireless-data-set/SRFG-v1.fth (same content as SRFG-v1.csv)
https://github.com/mherlich/wireless-data-set

- One drive per ``trip``. The authors already joined contiguous ``file`` pieces
  into trips.
- LTE only, so rat = 4G.
- ``datarate`` is the downlink rate in bit/s and becomes dl_tput in Mbps. The
  dataset has no uplink rate, so ul_tput is empty.
- ``time`` is UTC.
"""

import argparse

import coloredlogs
import numpy as np
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake


class SalzburgIntake(DriveIntake):
    name = "salzburg"
    raw_subdir = "wireless-data-set"

    def load_drives(self):
        raw = pd.read_feather(
            self.raw_dir / "SRFG-v1.fth",
            columns=["time", "trip", "rsrp", "rsrq", "sinr", "rssi", "datarate"],
        )
        self.log.info("read %s rows from SRFG-v1.fth", f"{len(raw):,}")

        rows = pd.DataFrame(
            {
                "timestamp": self.to_utc(raw["time"]),
                "rat": "4G",
                "RSRP": raw["rsrp"],
                "RSRQ": raw["rsrq"],
                "SINR": raw["sinr"],
                "RSSI": raw["rssi"],
                "dl_tput": raw["datarate"] / 1e6,
                "ul_tput": np.nan,
            }
        )
        self.log.info("ul_tput is left empty: the dataset has no uplink rate")
        yield from rows.groupby(raw["trip"], sort=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SalzburgIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level=args.log_level, fmt=LOG_FORMAT)
    SalzburgIntake(args.raw, args.out).run()


if __name__ == "__main__":
    main()
