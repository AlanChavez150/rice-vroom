"""Berlin V2X dataset -> data/unlabelled/berlin/NNNN_meas<NN>_<pcN>.csv

Source: data/raw_data/BerlinV2X/data/cellular_dataframe.parquet
https://ieee-dataport.org/open-access/berlin-v2x

- One drive per measurement and car.
- LTE only. Signal metrics come from the primary cell, using the stronger of the two antennas.
- Throughput is kept only for throughput tests. Latency tests are left empty.
- Timestamps are kept in Berlin local time, written with their UTC offset (e.g. 2021-06-22T09:49:00+02:00).
"""

import argparse

import coloredlogs
import numpy as np
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake

COLUMNS = [
    "device",
    "measurement",
    "direction",
    "measured_qos",
    "datarate",
    "PCell_RSRP_max",
    "PCell_RSRQ_max",
    "PCell_RSSI_1",
    "PCell_RSSI_2",
    "PCell_SNR_1",
    "PCell_SNR_2",
]
EXPECTED = {"direction": {"downlink", "uplink"}, "measured_qos": {"datarate", "delay"}}


class BerlinIntake(DriveIntake):
    def __init__(self, raw_dir=None, out_dir=None) -> None:
        super().__init__("berlin", "BerlinV2X", raw_dir, out_dir)

    def load_drives(self):
        raw = pd.read_parquet(self.raw_dir / "data" / "cellular_dataframe.parquet", columns=COLUMNS)
        raw = raw.reset_index()
        self.log.info(f"read {len(raw):,} rows from cellular_dataframe.parquet")

        for col, allowed in EXPECTED.items():
            unknown = set(raw[col].unique()) - allowed
            if unknown:
                raise ValueError(f"unexpected {col} values: {unknown}")

        rows_by_drive = {}  # (measurement, device) -> list of output rows
        latency_drives = set()
        for row in raw.itertuples(index=False):
            drive = (row.measurement, row.device)

            # The berlin dataset tested throughput and latency as seperate test cases
            # We are only intersted in throughput "datarate" tests. everything else is ignored.
            if row.measured_qos == "datarate":
                tput = row.datarate / 1e6
            else:
                tput = np.nan
                latency_drives.add(drive)

            rows_by_drive.setdefault(drive, []).append(
                {
                    "timestamp": row.timestamp,
                    "rat": "4G",
                    "RSRP": row.PCell_RSRP_max,
                    "RSRQ": row.PCell_RSRQ_max,
                    # No usable _max column: SNR has none, and PCell_RSSI_max is a copy of PCell_RSSI_2.
                    # np.fmax takes the larger antenna value and ignores a missing (NaN) one.
                    "SINR": np.fmax(row.PCell_SNR_1, row.PCell_SNR_2),
                    "RSSI": np.fmax(row.PCell_RSSI_1, row.PCell_RSSI_2),
                    "dl_tput": tput if row.direction == "downlink" else np.nan,
                    "ul_tput": tput if row.direction == "uplink" else np.nan,
                }
            )
        self.log.info(f"{len(latency_drives)} latency test drives get empty throughput")

        drives = []
        for (measurement, device), drive_rows in sorted(rows_by_drive.items()):
            drive_rows = pd.DataFrame(drive_rows).sort_values("timestamp")
            drives.append((f"meas{measurement:02d}_{device}", drive_rows))
        return drives


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    BerlinIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    intake_engine = BerlinIntake(args.input, args.output)
    intake_engine.run()


if __name__ == "__main__":
    main()
