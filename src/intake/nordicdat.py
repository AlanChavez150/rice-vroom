"""NordicDat dataset (Finnish Lapland) -> data/unlabelled/nordicdat/NNNN_op<N>_<start>.csv

Source: data/raw_data/NordicDat/nordicdat.csv
https://zenodo.org/records/10964584

- There is no drive ID. A new drive starts after a pause of more than --gap-s seconds or an operator change.
- Throughput is converted from kilobytes per second to Mbps.
- Timestamps are already UTC.
"""

import argparse

import coloredlogs
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake

RAT = {"LTE": "4G", "5G-NSA": "5G"}
KBYTES_PER_S_TO_MBPS = 8 / 1000


class NordicDatIntake(DriveIntake):
    def __init__(self, raw_dir=None, out_dir=None, gap_s: float = 60) -> None:
        super().__init__("nordicdat", "NordicDat", raw_dir, out_dir)
        self.gap_s = gap_s

    def load_drives(self):
        raw = pd.read_csv(self.raw_dir / "nordicdat.csv")
        raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
        self.log.info(f"read {len(raw):,} rows from nordicdat.csv")

        unknown = set(raw["ran"].unique()) - set(RAT)
        if unknown:
            raise ValueError(f"unexpected ran values: {unknown}")

        rows = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(raw["timestamp"], unit="s", utc=True),
                "rat": raw["ran"].map(RAT),
                "RSRP": raw["rsrp"],
                "RSRQ": raw["rsrq"],
                "SINR": raw["sinr"],
                "RSSI": raw["rssi"],
                "dl_tput": raw["throughput_downlink"] * KBYTES_PER_S_TO_MBPS,
                "ul_tput": raw["throughput_uplink"] * KBYTES_PER_S_TO_MBPS,
            }
        )
        drive = self.split_on_gap(rows["timestamp"], raw["operator"], gap_s=self.gap_s)
        self.log.info(f"split into {drive.nunique()} drives on gaps > {self.gap_s:g} s or operator change")

        drives = []
        for _, drive_rows in rows.groupby(drive, sort=True):
            operator = raw.loc[drive_rows.index[0], "operator"]
            drives.append((f"op{operator}_{self.drive_time(drive_rows['timestamp'].iloc[0])}", drive_rows))
        return drives


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    NordicDatIntake.add_arguments(parser)
    parser.add_argument(
        "--gap-s",
        type=float,
        default=60,
        help="pause that starts a new drive, in s (default: %(default)s)"
    )
    args = parser.parse_args()
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    intake_engine = NordicDatIntake(args.input, args.output, gap_s=args.gap_s)
    intake_engine.run()

if __name__ == "__main__":
    main()
