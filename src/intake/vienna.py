"""Vienna 4G/5G drive-test dataset (handset logs) -> data/unlabelled/vienna/NNNN_op<X>_<start>.csv

Source: data/raw_data/Vienna-full-4G-5G-dataset-main/phone/phone_data_lte.parquet and phone_data_5g.parquet
https://doi.org/10.5281/zenodo.18322065

Vienna was logged with Nemo Outdoor, which records the two radio legs of a
5G-NSA connection separately and at the same timestamps: the LTE anchor
(phone_data_lte) and the NR leg (phone_data_5g, operator A only). Each 5G-NSA
second is treated as one 5G link, giving one row per second like every other
dataset:

- rat = 5G for seconds that have an NR serving-beam row, otherwise 4G.
- RSRP/RSRQ/SINR/RSSI are always the LTE-anchor values. NR signal values are
  not used: dB values cannot be added, and the other datasets also report
  anchor values on 5G rows.
- dl_tput / ul_tput on 5G seconds = LTE-leg + NR-leg throughput, each leg
  averaged over the second first. If one leg's throughput is missing in that
  second, the other leg's throughput is used on its own; the total is empty
  only when both legs are missing.
- The rare seconds with an NR row but no LTE row are kept the same way: rat is
  5G, throughput is the NR leg's, and the signal columns are empty because the
  LTE anchor was not logged in that second.

Drives
- The dataset has no drive ID. Operators A, B and C were logged by phones
  running in parallel, so rows are split by operator, and a new drive starts
  when an operator's LTE logging pauses for more than --gap-s seconds
  (default 60). Rows with no operator are dropped.
- Drives where two phones of the same operator were logged interleaved (more
  than --max-rows-per-slot LTE rows per 0.5 s logging slot, where a single
  phone gives ~1) are dropped, because the phones cannot be separated reliably.
  This affects two overnight operator-A drives.
- NR serving-beam rows (detected-beam rows are ignored) are assigned to the
  kept drive of the same operator whose LTE time span contains them. The rest
  are dropped.

Throughput is already in Mbps, and times are already UTC.
"""

import argparse

import coloredlogs
import pandas as pd

from drive_intake import LOG_FORMAT, OUT_COLS, TPUT_COLS, DriveIntake

LOG_PERIOD_S = 0.5  # one phone logs a row every ~0.5 s
SRC_COLS = ["rsrp_dbm", "rsrq_db", "sinr_db", "rssi_dbm", "dl_throughput_mbps", "ul_throughput_mbps"]
RENAME = dict(zip(SRC_COLS, ["RSRP", "RSRQ", "SINR", "RSSI", "dl_tput", "ul_tput"]))


class ViennaIntake(DriveIntake):
    name = "vienna"
    raw_subdir = "Vienna-full-4G-5G-dataset-main"

    def __init__(self, raw_dir, out_dir, gap_s: float = 60, max_rows_per_slot: float = 1.3) -> None:
        super().__init__(raw_dir, out_dir)
        self.gap_s = gap_s
        self.max_rows_per_slot = max_rows_per_slot
        # Totals across drives, reported at the end of run().
        self.nsa_seconds = 0
        self.one_leg_seconds = 0
        self.nr_only_seconds = 0

    def run(self):
        paths = super().run()
        self.log.info(
            "%s seconds are 5G-NSA (throughput = LTE leg + NR leg); %d of them use one leg's throughput "
            "because the other leg's was missing; %d of them have no LTE row (signal empty, NR-leg throughput)",
            f"{self.nsa_seconds:,}",
            self.one_leg_seconds,
            self.nr_only_seconds,
        )
        return paths

    def load_layer(self, filename, rat, extra=()):
        """Read one phone file, mapped to output columns, with tz-aware UTC timestamps."""
        rows = pd.read_parquet(self.raw_dir / "phone" / filename, columns=["time", "operator", *extra, *SRC_COLS])
        rows = rows.rename(columns=RENAME)
        rows["timestamp"] = self.to_utc(rows.pop("time"))
        rows["rat"] = rat
        n_no_operator = int(rows["operator"].isna().sum())
        self.log.info("read %s rows from %s (%d with no operator, dropped)", f"{len(rows):,}", filename, n_no_operator)
        return rows.dropna(subset=["operator"])

    def load_drives(self):
        lte = self.load_layer("phone_data_lte.parquet", "4G")
        lte = lte.sort_values(["operator", "timestamp"], kind="stable").reset_index(drop=True)
        lte_drive = self.split_on_gap(lte["timestamp"], lte["operator"], gap_s=self.gap_s)

        nr = self.load_layer("phone_data_5g.parquet", "5G", extra=["beam_type"])
        nr = nr[nr["beam_type"].eq("Serving beam")].drop(columns="beam_type")
        self.log.info("using %s NR serving-beam rows", f"{len(nr):,}")

        nr_used = 0
        for _, lte_rows in lte.groupby(lte_drive, sort=True):
            operator = lte_rows["operator"].iloc[0]
            start, end = lte_rows["timestamp"].iloc[0], lte_rows["timestamp"].iloc[-1]
            drive_name = f"op{operator}_{self.drive_time(start)}"

            # A single phone logging N rows every 0.5 s spans (N - 1) * 0.5 s, i.e. N slots.
            n_slots = (end - start).total_seconds() / LOG_PERIOD_S + 1
            rows_per_slot = len(lte_rows) / n_slots
            if rows_per_slot > self.max_rows_per_slot:
                self.log.info(
                    "dropping %s: %s LTE rows, %.2f rows per 0.5 s slot (two interleaved phones)",
                    drive_name,
                    f"{len(lte_rows):,}",
                    rows_per_slot,
                )
                continue

            nr_rows = nr[nr["operator"].eq(operator) & nr["timestamp"].between(start, end)]
            nr_used += len(nr_rows)
            yield drive_name, pd.concat([lte_rows, nr_rows], ignore_index=True)

        self.log.info(
            "%s of %s NR rows fall inside kept drives; the rest fall in dropped drives or outside every drive",
            f"{nr_used:,}",
            f"{len(nr):,}",
        )

    def bin_1hz(self, rows):
        """Bin the LTE and NR legs to 1 Hz separately, then merge them into one row per second.

        Signal values come from the LTE leg only. Every second with an NR row is
        5G, and its throughput is the sum of the legs whose throughput is present.
        """
        lte = super().bin_1hz(rows[rows["rat"].eq("4G")]).set_index("timestamp")
        nr_rows = rows[rows["rat"].eq("5G")]
        if nr_rows.empty:
            return lte.reset_index()[OUT_COLS]
        nr = super().bin_1hz(nr_rows).set_index("timestamp")

        seconds = lte.index.union(nr.index)
        lte_tput = lte[TPUT_COLS].reindex(seconds)
        nr_tput = nr[TPUT_COLS].reindex(seconds)
        merged = lte.reindex(seconds)
        # fill_value=0 is applied only where the other leg has a value, so a
        # missing leg adds nothing and the total is empty only if both are missing.
        merged[TPUT_COLS] = lte_tput.add(nr_tput, fill_value=0)
        merged.loc[nr.index, "rat"] = "5G"
        if merged["rat"].isna().any():
            raise AssertionError("every merged second must have a rat")

        one_leg = (lte_tput.isna() != nr_tput.isna()).loc[nr.index].any(axis=1)
        self.nsa_seconds += len(nr.index)
        self.one_leg_seconds += int(one_leg.sum())
        self.nr_only_seconds += len(nr.index.difference(lte.index))
        return merged.reset_index()[OUT_COLS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ViennaIntake.add_arguments(parser)
    parser.add_argument("--gap-s", type=float, default=60, help="pause that starts a new drive, in s (default: %(default)s)")
    parser.add_argument(
        "--max-rows-per-slot",
        type=float,
        default=1.3,
        help="drop drives with more LTE rows per 0.5 s slot than this (default: %(default)s)",
    )
    args = parser.parse_args()
    coloredlogs.install(level=args.log_level, fmt=LOG_FORMAT)
    ViennaIntake(args.raw, args.out, gap_s=args.gap_s, max_rows_per_slot=args.max_rows_per_slot).run()


if __name__ == "__main__":
    main()
