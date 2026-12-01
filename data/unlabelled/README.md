# Unlabelled per-drive data

This folder has one CSV per drive for five public cellular drive-test datasets. All five use the same columns and units, sampled at 1 Hz. The CSVs are generated from `data/raw_data/`, which is never modified, by the scripts in `src/intake/`. Don't edit them by hand: re-running a script replaces its folder's numbered `NNNN_*.csv` files. Other files, such as this README, are left alone. The scripts refuse an `--output` folder inside `data/raw_data/`. A run that produces no drives leaves the existing files untouched.

```bash
# from the project root; regenerates data/unlabelled/<name>/
.venv/bin/python src/intake/salzburg.py
.venv/bin/python src/intake/irish.py
.venv/bin/python src/intake/nordicdat.py
.venv/bin/python src/intake/berlin.py
.venv/bin/python src/intake/vienna.py
```

Each script accepts `-i`/`--input`, `-o`/`--output` and `--debug`, and `nordicdat.py`/`vienna.py` also take `--gap-s`. Run a script with `--help` for details. Dependencies are listed in `requirements.txt`: pandas, numpy, pyarrow and coloredlogs.

## Overview

| Folder | Dataset | Network | Drives | Raw rows used | CSV rows | Dates |
|---|---|---|---|---|---|---|
| `salzburg/` | Salzburg (SRFG) | LTE, highway | 501 | 267,198 | 267,198 | 2018-01-15 – 2019-12-20 |
| `irish/` | Irish 5G (Cork) | LTE + 5G-NSA, urban | 59 | 88,947 | 83,268 | 2019-11-20 – 2020-02-27 |
| `nordicdat/` | NordicDat (Finnish Lapland) | LTE + 5G-NSA, rural highway | 129 | 91,455 | 91,339 | 2024-01-08 – 2024-03-13 |
| `berlin/` | Berlin V2X | LTE, urban | 58 | 207,434 | 207,434 | 2021-06-22 – 2021-06-24 |
| `vienna/` | Vienna 4G/5G (handset) | LTE + 5G-NSA, urban/suburban | 17 | 444,125 | 203,642 | 2024-10-13 – 2025-03-08 |

"Raw rows used" counts the source rows that went into the CSVs. "CSV rows" is after 1 Hz binning.

## File naming

`<folder>/NNNN_<drive>.csv`

- `NNNN` is a 4-digit counter starting at `0000`. Drives are numbered in order of start time; when two drives start at the same moment (Berlin's parallel cars), they're ordered by name.
- `<drive>` names the source drive:

| Folder | `<drive>` | Example |
|---|---|---|
| salzburg | the dataset's `trip` id | `0000_2018-01-15-1736.csv` |
| irish | app + trace start time | `0000_netflix_2019-11-20_16-55-16.csv` |
| nordicdat | operator + drive start time (UTC) | `0000_op3_2024-01-08_16-42-13.csv` |
| berlin | measurement block + car | `0000_meas00_pc1.csv` |
| vienna | operator + drive start time (UTC) | `0000_opA_2024-10-13_14-59-59.csv` |

## Columns

| Column | Unit | Meaning |
|---|---|---|
| `timestamp` | ISO 8601, whole seconds; UTC except Berlin (local time with offset) | e.g. `2024-02-12T08:27:43Z`, Berlin `2021-06-22T09:49:00+02:00` |
| `rat` | `4G` / `5G` | radio access technology (see below) |
| `RSRP` | dBm | reference signal received power |
| `RSRQ` | dB | reference signal received quality |
| `SINR` | dB | signal to interference plus noise ratio |
| `RSSI` | dBm | received signal strength indicator |
| `dl_tput` | Mbps | downlink throughput |
| `ul_tput` | Mbps | uplink throughput |

An empty cell means the value is missing in the source, or the dataset doesn't measure it, or it was blanked by one of the per-dataset rules below.

### What `rat` means, and how 5G-NSA is handled

Every CSV has **exactly one row per second**, and `rat` means the same thing in every dataset.

- `rat = 4G`: LTE only.
- `rat = 5G`: the phone was in **5G non-standalone (NSA)** mode at some point in that second. In NSA mode it holds an LTE "anchor" link and a 5G NR link at the same time.

**Each 5G-NSA second is treated as one 5G link:**

- **Signal columns** (`RSRP`, `RSRQ`, `SINR`, `RSSI`) are always the **LTE-anchor** values. dB/dBm readings from two different links can't be added together, so they are not combined.
- **Throughput columns** (`dl_tput`, `ul_tput`) are the phone's **total** throughput, meaning the LTE link and the NR link **added together**. If one link's throughput is missing in a second, the other link's throughput is used on its own.

How the datasets get there:

- **Irish and NordicDat** record the connection this way already. Their loggers report one set of signal values (the LTE anchor's) and throughput measured for the whole device, with the row flagged as 5G. NordicDat confirms the signal values are LTE: its `band` column is `LTE_Bx` on 5G rows. Irish 5G rows almost certainly work the same way.
- **Vienna** records the two links separately: its professional drive-test tool (Nemo Outdoor) writes one file per link, at matching timestamps. The intake merges them into the same single-row form, **summing the LTE-link and NR-link throughput**. See the Vienna section below.
- **Salzburg and Berlin** are LTE only, so they are always `4G`.

## Processing applied to every dataset

1. **Drives.** A drive comes from the dataset's own ID where one exists (Salzburg `trip`, Irish file, Berlin measurement × car). NordicDat and Vienna have no drive ID, so a new drive starts when logging pauses for more than 60 s or the operator changes.
2. **Unit conversion.** Throughput is converted to Mbps. Signal metrics are already in dBm/dB.
3. **Timestamps.** Everything is converted to UTC, except Berlin, which keeps its local time (Europe/Berlin) and is written with its UTC offset.
4. **1 Hz binning.** Timestamps are floored to the whole second, and each metric is averaged over the rows in that second, ignoring empty values. Seconds with no data are skipped: there are no filler rows and no interpolation, so gaps in a drive show up as jumps in `timestamp`. Salzburg, NordicDat and Berlin were already about 1 Hz. Irish has some doubled seconds. Vienna logs every ~0.5 s per link (LTE and NR are binned separately before their throughput is summed).
5. **No filtering on values or length.** Rows are never dropped for missing values, and every drive is written however short; one NordicDat drive is 1 s long. Outliers are left as logged (see "Known quirks").
6. **Rounding.** dB/dBm values are rounded to 2 decimals and Mbps to 3.

## Per-dataset details

### `salzburg/`: Salzburg (SRFG), from `src/intake/salzburg.py`

- **Source:** `wireless-data-set/SRFG-v1.fth`, which is identical to `SRFG-v1.csv` (checked). See <https://github.com/mherlich/wireless-data-set>.
- **Drives:** one per `trip` (501 trips). The authors already joined contiguous recording files into trips. Drives are 44 s – 26 min long, with a median of 9 min.
- **Columns:** `rsrp`, `rsrq`, `sinr`, `rssi` map directly. `datarate` (bit/s) ÷ 10⁶ gives `dl_tput`. The bit/s unit is confirmed by the authors' evaluation code, which uses 1 Mbit/s = 10⁶.
- **`ul_tput` is always empty:** the dataset has only one rate column, which is downlink.
- **`rat` is always `4G`** (LTE only).
- **Time zone:** `time` is treated as UTC. The trip names look like local start times (CET), and they run about an hour ahead of the logged times.
- **Missing values:** `RSSI` is empty in 46% of rows (missing in the source). RSRP, RSRQ and SINR are each empty in about 1% of rows.

### `irish/`: Irish 5G production dataset (Cork), from `src/intake/irish.py`

- **Source:** `5Gdataset/5G-production-dataset/{Download,Netflix,Amazon_Prime}/Driving/**.csv`. See <https://github.com/uccmisl/5Gdataset>. `extracted/5G-production-dataset/` is an identical copy and is not read.
- **Drives:** one per **Driving** trace file. Static (stationary) traces are not used. There are 60 Driving traces; one (`Download/Driving/B_2019.12.16_11.49.59.csv`) has only 3G rows and is skipped, leaving 59 drives: 15 download, 23 Netflix and 21 Amazon Prime. Drives are 3 – 66 min long.
- **Rows:** only `NetworkMode` LTE (→ `4G`) and 5G (→ `5G`, NSA) rows are kept, which gives 88,947 rows, matching `raw_data/README.md`. HSPA+/UMTS/EDGE/GPRS rows are dropped. 66% of output seconds are `5G`.
- **Columns:** `RSRP`, `RSRQ` and `RSSI` map directly, and `SNR` becomes `SINR`. In the source, `-` means missing. `DL_bitrate`/`UL_bitrate` (kbps) ÷ 1000 gives Mbps. `RSSI` is empty in 7% of seconds.
- **Idle rule:** in the 44 video-streaming drives, the player stops downloading once its buffer is full (`State = I`), so throughput drops to about 0 while the link is fine. On those rows `dl_tput` and `ul_tput` are left **empty**. This is applied before binning, so a second averages only its non-idle rows, and 33% of output seconds have empty throughput. While the player *is* downloading, throughput is still limited by what the app requests; only the download drives show what the link can carry.
- **Binning:** about 7% of seconds (5,583) have more than one source row. These are averaged, which is why 88,947 rows become 83,268.
- **Time zone:** timestamps are Irish local time, converted from Europe/Dublin to UTC. For these dates (Nov–Feb) that is the same as GMT, so there is no shift. Rows whose local time falls in a daylight-saving changeover hour would be dropped with a warning; none of the current traces have any.

### `nordicdat/`: NordicDat (Finnish Lapland), from `src/intake/nordicdat.py`

- **Source:** `NordicDat/nordicdat.csv`. See <https://zenodo.org/records/10964584>. It was recorded around Kilpisjärvi on the Finland/Norway border and in the Muonio–Kittilä area.
- **Drives:** there is no drive ID. The data comes from one modem that switches SIMs between four anonymised operators (`op1`–`op4`). A new drive starts when logging pauses for **more than 60 s** or the **operator changes**, giving 129 drives. They are 1 s – 2.5 h long, with a median of 3.5 min; many are short because SIM switches are frequent on 2024-03-13.
- **Columns:** `rsrp`, `rsrq`, `sinr` and `rssi` map directly. `ran`: LTE → `4G`, 5G-NSA → `5G` (51% of seconds).
- **Throughput units:** the dataset documents `throughput_downlink`/`throughput_uplink` as **kilobytes per second** (from `ifstat`), so Mbps = value × 8 / 1000. (An earlier version of these files treated them as kilobits per second, which made them 8× too low; that is fixed.) If `ifstat` counted 1024-byte kilobytes, the true values would be 2.4% higher.
- **Binning:** 232 source rows share a second with another row and are averaged. For example, the source peak of 702 Mbps (87,759 KB/s, logged just after a 4.5 s gap) shares its second with a 158 Mbps row and appears as 430 Mbps.
- **Time zone:** `timestamp` is Unix seconds (UTC).

### `berlin/`: Berlin V2X, from `src/intake/berlin.py`

- **Source:** `BerlinV2X/data/cellular_dataframe.parquet`. The authors already merged it and resampled it to 1 s, so binning changes nothing. See <https://ieee-dataport.org/open-access/berlin-v2x>.
- **Drives:** one per (`measurement`, `device`): 17 measurement blocks of 42–81 min, each with up to 4 cars (`pc1`–`pc4`), giving 58 drives. `raw_data/BerlinV2X/metadata/berlin_protocol.csv` gives each drive's scenario and operator.
- **`rat` is always `4G`** (LTE only).
- **Signal metrics:** these come from the primary cell (PCell) only; secondary carrier-aggregation cells (SCell) are ignored. Where a metric is reported for each of the two receive antennas, the higher one is used, as phones do:
  - `RSRP` = `PCell_RSRP_max`, `RSRQ` = `PCell_RSRQ_max`
  - `RSSI` = max(`PCell_RSSI_1`, `PCell_RSSI_2`). The dataset's own `PCell_RSSI_max` is a copy of `PCell_RSSI_2` in every row, so it isn't used.
  - `SINR` = max(`PCell_SNR_1`, `PCell_SNR_2`), because there is no `_max` column.
- **Throughput:** each car runs one test per block, in one direction only. `datarate` (bit/s) ÷ 10⁶ goes to `dl_tput` for downlink tests or `ul_tput` for uplink tests, and the other column is always empty.
  - Full-rate throughput tests (scenario A3, `measured_qos = datarate`): 37 drives, with a DL target of 350 Mbps and a UL target of 75 Mbps.
  - Latency tests (scenario A2, `measured_qos = delay`): **21 drives**. These carry only a fixed 400 kbps probe, which says nothing about link capacity, so both throughput columns are **empty**. Their signal metrics are kept.
- **Missing values:** signal metrics are empty in about 5% of seconds (no modem log for that second).
- **Time zone:** timestamps are kept in Berlin local time (Europe/Berlin, UTC+2 on these dates) and written with their offset, e.g. `2021-06-22T09:49:00+02:00`. They are not converted to UTC.

### `vienna/`: Vienna 4G/5G drive test (handset logs), from `src/intake/vienna.py`

- **Source:** `Vienna-full-4G-5G-dataset-main/phone/phone_data_lte.parquet` (LTE link) and `phone_data_5g.parquet` (NR link). See <https://doi.org/10.5281/zenodo.18322065>. The separate scanner data in `scanner/` is not used.
- **5G-NSA: the LTE and NR links are merged into one row per second, and their throughput is summed.** The two source files record the two links of a 5G-NSA connection separately: `phone_data_lte` has LTE-link signal and LTE-link throughput; `phone_data_5g` has NR-link signal and NR-link throughput. Each 5G second is turned into one 5G row:
  - **Which seconds are `5G`:** those with an NR **serving-beam** row (operator A only): 24,834 of 203,642 seconds (12%). The NR file also has detected-beam rows; these are other beams the phone could see but wasn't using, and they are ignored.
  - **Signal values:** `RSRP`, `RSRQ`, `SINR` and `RSSI` are the **LTE-anchor** values, the same as in a `4G` second. NR signal values are **not** written. dB values can't be summed, and NR RSRP is measured on a different signal (SSB) and frequency, so it isn't comparable to LTE RSRP.
  - **Throughput:** `dl_tput` and `ul_tput` = **LTE-link + NR-link throughput**, each link first averaged over the second. Example (2024-10-13 15:00:00 UTC): LTE rows of 13.4 and 22.0 Mbps (mean 17.7) plus NR rows of 73.1 and 75.3 Mbps (mean 74.2) gives `dl_tput` = 91.9 Mbps. For 5G seconds the download median is 92 Mbps, versus 2.9 Mbps for 4G seconds.
  - **When one link's throughput is missing,** the other link's throughput is used on its own, so those seconds can **undercount** the true total. This applies to 474 of the 5G seconds (1.9%): in 438 the LTE link is missing (including the 3 below), so the value is NR only; in 36 the NR link is missing, so the value is LTE only. The total is empty only if both links are missing, which happens in 2 seconds.
  - **5G seconds with no LTE row:** 3 seconds have an NR row but no LTE row. They are kept as `5G` rows: throughput is the NR link's, and the signal columns are empty because the LTE anchor wasn't logged in that second.
  - Operators B and C have no NR data, so all of their rows are `4G` and their throughput is LTE only.
- **Drives:** there is no drive ID. Operators A, B and C were logged by phones running in parallel, so rows are split by operator. A new drive starts when an operator's LTE logging pauses for **more than 60 s**. Each NR row goes to the drive of the same operator whose LTE time span contains it. Drives are 16 min – 9.7 h long, many of them overnight runs.
- **Dropped data:**
  - LTE rows with no operator (276) and NR rows with no operator (3).
  - **Two operator-A drives** (`opA_2024-10-26_20-49-59` and `opA_2024-10-27_22-52-12`, 201,012 LTE rows). Two operator-A phones were logged interleaved in them with no device column. Their timestamps drift through each other, so they can't be separated reliably, and averaging them would mix two handsets. These are detected automatically, as more than 1.3 LTE rows per 0.5 s logging slot (a single phone gives about 1).
  - Of the 55,971 NR serving-beam rows, 48,870 fall inside kept drives. The rest fall inside the dropped drives or outside every LTE drive.

  That leaves 17 drives: 6 operator-A, 6 operator-B and 5 operator-C.
- **Throughput units:** already in Mbps.
- **Time zone:** times are already UTC.

## Known quirks (left as in the source)

- **Out-of-range RSRP:** Irish has 3 rows with RSRP = −200 dBm, which looks like a "no value" placeholder. Berlin has 23 seconds with `PCell_RSRP_max` below −140 dBm, down to −177, which is below what phones normally report (about −140 to −44 dBm). These were not removed.
- **Throughput doesn't always show link capacity.** Only Salzburg, the Irish download drives and Berlin's A3 drives are documented as saturating tests. Irish streaming drives (even with idle seconds blanked), NordicDat and Vienna show whatever traffic was running, so a low value can mean light traffic rather than a poor link.
- **Gaps inside drives:** binning never fills missing seconds. Check `timestamp` differences before treating a drive as an unbroken 1 Hz sequence.
