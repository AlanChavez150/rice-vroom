"""Salzburg (SRFG) dataset -> data/unlabelled/salzburg/NNNN_<trip>.csv

Source: data/raw_data/wireless-data-set/SRFG-v1.fth
https://github.com/mherlich/wireless-data-set

- One drive per trip.
- LTE only, with downlink throughput only.
- Timestamps are already UTC.
"""

import argparse

import coloredlogs
import numpy as np
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake


class SalzburgIntake(DriveIntake):
    def __init__(self, raw_dir=None, out_dir=None) -> None:
        super().__init__("salzburg", "wireless-data-set", raw_dir, out_dir)

    def load_drives(self):
        raw = pd.read_feather(
            self.raw_dir / "SRFG-v1.fth",
            columns=["time", "trip", "rsrp", "rsrq", "sinr", "rssi", "datarate"],
        )
        self.log.info(f"read {len(raw):,} rows from SRFG-v1.fth")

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
        drives = []
        for trip, trip_rows in rows.groupby(raw["trip"], sort=True):
            drives.append((trip, trip_rows))
        return drives


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    SalzburgIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    intake_engine = SalzburgIntake(args.input, args.output)
    intake_engine.run()


if __name__ == "__main__":
    main()
