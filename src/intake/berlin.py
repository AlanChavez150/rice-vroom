"""Berlin V2X cellular dataset -> data/unlabelled/berlin/NNNN_meas<NN>_<pcN>.csv

Source: data/raw_data/BerlinV2X/data/cellular_dataframe.parquet (already merged and resampled to 1 s)
https://ieee-dataport.org/open-access/berlin-v2x

- One drive per (measurement, device): 17 measurement blocks, each with up to
  4 cars (pc1-pc4). metadata/berlin_protocol.csv gives each drive's scenario.
- LTE only, so rat = 4G. Signal metrics come from the primary cell (PCell)
  only; secondary-cell (SCell, carrier aggregation) columns are ignored. Where a
  metric is reported per receive antenna, the higher antenna is used:
    RSRP = PCell_RSRP_max, RSRQ = PCell_RSRQ_max,
    RSSI = max(PCell_RSSI_1, PCell_RSSI_2), because the dataset's PCell_RSSI_max
           is a copy of PCell_RSSI_2,
    SINR = max(PCell_SNR_1, PCell_SNR_2), because there is no _max column.
- Each car measures one direction only. ``datarate`` (bit/s -> Mbps) goes to
  dl_tput or ul_tput according to ``direction``, and only for full-rate
  throughput tests (measured_qos == "datarate", A3 scenarios). A2 latency tests
  carry only a fixed 400 kbps probe, so their throughput is left empty.
- The timestamp index is Europe/Berlin and is converted to UTC.
"""

import argparse

import coloredlogs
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
    name = "berlin"
    raw_subdir = "BerlinV2X"

    def load_drives(self):
        raw = pd.read_parquet(self.raw_dir / "data" / "cellular_dataframe.parquet", columns=COLUMNS)
        raw = raw.reset_index()
        self.log.info("read %s rows from cellular_dataframe.parquet", f"{len(raw):,}")

        for col, allowed in EXPECTED.items():
            unknown = set(raw[col].unique()) - allowed
            if unknown:
                raise ValueError(f"unexpected {col} values: {unknown}")

        tput = raw["datarate"] / 1e6
        is_rate_test = raw["measured_qos"].eq("datarate")
        rows = pd.DataFrame(
            {
                "timestamp": self.to_utc(raw["timestamp"]),
                "rat": "4G",
                "RSRP": raw["PCell_RSRP_max"],
                "RSRQ": raw["PCell_RSRQ_max"],
                "SINR": raw[["PCell_SNR_1", "PCell_SNR_2"]].max(axis=1),
                "RSSI": raw[["PCell_RSSI_1", "PCell_RSSI_2"]].max(axis=1),
                "dl_tput": tput.where(is_rate_test & raw["direction"].eq("downlink")),
                "ul_tput": tput.where(is_rate_test & raw["direction"].eq("uplink")),
            }
        )
        n_latency = raw.loc[~is_rate_test].groupby(["measurement", "device"]).ngroups
        self.log.info("%d A2 latency-test drives get empty throughput", n_latency)

        for (measurement, device), drive_rows in rows.groupby([raw["measurement"], raw["device"]], sort=True):
            yield f"meas{measurement:02d}_{device}", drive_rows.sort_values("timestamp")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    BerlinIntake.add_arguments(parser)
    args = parser.parse_args()
    coloredlogs.install(level=args.log_level, fmt=LOG_FORMAT)
    BerlinIntake(args.raw, args.out).run()


if __name__ == "__main__":
    main()
