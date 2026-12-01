"""NordicDat LTE/5G-NSA drive-test dataset -> data/unlabelled/nordicdat/NNNN_op<N>_<start>.csv

Source: data/raw_data/NordicDat/nordicdat.csv
https://zenodo.org/records/10964584
Recorded in Finnish Lapland, around Kilpisjarvi and the Muonio-Kittila area.

- The dataset has no drive ID. It is one modem that switches SIMs between
  operators 1-4. A new drive starts when logging pauses for more than --gap-s
  seconds (default 60) or the operator changes.
- ran LTE -> 4G and 5G-NSA -> 5G. Signal metrics are always LTE-anchor values:
  ``band`` is LTE_Bx on every row.
- throughput_downlink / throughput_uplink are kilobytes per second (``ifstat``
  output, per the dataset documentation) and become Mbps (x 8 / 1000).
- ``timestamp`` is Unix seconds (UTC).
"""

import argparse

import coloredlogs
import pandas as pd

from drive_intake import LOG_FORMAT, DriveIntake

RAT = {"LTE": "4G", "5G-NSA": "5G"}
KBYTES_PER_S_TO_MBPS = 8 / 1000


class NordicDatIntake(DriveIntake):
    name = "nordicdat"
    raw_subdir = "NordicDat"

    def __init__(self, raw_dir, out_dir, gap_s: float = 60) -> None:
        super().__init__(raw_dir, out_dir)
        self.gap_s = gap_s

    def load_drives(self):
        raw = pd.read_csv(self.raw_dir / "nordicdat.csv")
        raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
        self.log.info("read %s rows from nordicdat.csv", f"{len(raw):,}")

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
        self.log.info("split into %d drives on gaps > %g s or operator change", drive.nunique(), self.gap_s)

        for _, drive_rows in rows.groupby(drive, sort=True):
            operator = raw.loc[drive_rows.index[0], "operator"]
            yield f"op{operator}_{self.drive_time(drive_rows['timestamp'].iloc[0])}", drive_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    NordicDatIntake.add_arguments(parser)
    parser.add_argument("--gap-s", type=float, default=60, help="pause that starts a new drive, in s (default: %(default)s)")
    args = parser.parse_args()
    coloredlogs.install(level=args.log_level, fmt=LOG_FORMAT)
    NordicDatIntake(args.raw, args.out, gap_s=args.gap_s).run()


if __name__ == "__main__":
    main()
