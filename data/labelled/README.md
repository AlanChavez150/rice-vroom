# Labelled per-drive data

This folder has one CSV per drive. Each has the same name, the same rows and the same 8 columns as its file in `data/unlabelled/`, plus 9 label columns. A label says whether the wireless link could support an application, at a given resolution, for the next 20 seconds. The files are generated from `data/unlabelled/` by `src/label/label_engine.py`; don't edit them by hand. Re-running the script replaces the numbered `NNNN_*.csv` files in each dataset folder and rewrites `params.json`, which records the options of the last run. Other files, such as this README, are left alone.

```bash
# from the project root; regenerates data/labelled/
.venv/bin/python src/label/label_engine.py
```

| Option | Default | Meaning |
|---|---|---|
| `-i`/`--input` | `data/unlabelled/` | folder of unlabelled `<dataset>/NNNN_*.csv` files |
| `-o`/`--output` | `data/labelled/` | output folder; it must not overlap the input |
| `--before-s` | 60 | look-back: a row is labelled only if it has this many seconds of data behind it |
| `--after-s` | 20 | look-ahead that each label covers |
| `--buffer-s` | 3 | streaming buffer, in seconds of video, full at the start of the look-ahead |
| `--fill-s` | 2 | a gap of up to this many missing seconds is filled from the row before it |
| `--min-good` | 1.0 | fraction of look-ahead seconds that must meet the rate, for call and pilot |
| `--debug` | off | show debug logs |

The required rates and the 20% uplink rule are constants at the top of the script (`APPS`, `UL_FRACTION`).

## Columns

The 8 original columns (`timestamp`, `rat`, `RSRP`, `RSRQ`, `SINR`, `RSSI`, `dl_tput`, `ul_tput`) are copied unchanged, with one exception: **where `ul_tput` is empty and `dl_tput` isn't, `ul_tput` is filled with 0.2 × `dl_tput`** (rounded to 3 decimals). See `data/unlabelled/README.md` for what the original columns mean.

The 9 label columns are named `<app>_<resolution>`:

| | 720p | 1080p | 4K |
|---|---|---|---|
| Video streaming | `stream_720p` | `stream_1080p` | `stream_4k` |
| Video calling | `call_720p` | `call_1080p` | `call_4k` |
| Remote piloting (driving) | `pilot_720p` | `pilot_1080p` | `pilot_4k` |

Each one is **1** (supported), **0** (not supported) or **empty** (can't be told; see below).

## What a label means

For a row at second *t*:

- the **look-back** is the 60 s ending at *t* (*t*−59 … *t*), which is what a model will see;
- the **look-ahead** is *t*+1 … *t*+20, which the label covers.

Only throughput is used, never latency or ping. Each application needs this throughput, in Mbps:

| Application | Link | 720p | 1080p | 4K |
|---|---|---|---|---|
| Video streaming | DL | 2.5 | 5 | 20 |
| Video calling | DL and UL | 1.2 | 3.8 | 14 |
| Remote piloting | UL | 2.5 | 5 | 20 |

- **Streaming** has a buffer. At *t* it holds 3 s of video (full). Each second it gains `dl_tput ÷ rate` seconds of video and plays 1 s, and it never holds more than 3 s. The label is **0 if the buffer ever runs dry** (a stall) during the look-ahead, else 1. For example, at 10 Mbps a 4K stream (20 Mbps) drains 0.5 s per second and stalls in the 7th second. If the buffer is set as long as the look-ahead or longer, it can't run dry, so the script warns that every stream label would be 1.
- **Calling and piloting** have no buffer. A second is good if `dl_tput` and `ul_tput` both reach the rate (calling) or `ul_tput` reaches it (piloting). The label is **1 only if every second of the look-ahead is good**; `--min-good` loosens this to a fraction.

Because the rates rise with resolution, a 1 at 4K always comes with a 1 at 1080p and 720p.

## When a label is empty

1. **Short look-back.** The row has less than 60 s of data behind it since the drive start or since the last gap longer than 2 s. The first 59 rows of every drive are empty for this reason. All 9 labels are empty.
2. **Short look-ahead.** The look-ahead runs past the end of the drive or crosses a gap longer than 2 s. The last 20 s of every drive are empty for this reason.
3. **Empty throughput in the look-ahead.** A second in the look-ahead has an empty value in a column the application needs: `dl_tput` for streaming, both for calling, `ul_tput` for piloting. Only those applications' labels are empty.

How missing data is handled:

- **Missing seconds** (no row at all; see "Gaps inside drives" in `data/unlabelled/README.md`): a gap of 1–2 seconds copies the throughput of the row before it. A longer gap is not filled at all, so it blanks every look-ahead that crosses it, and it restarts the 60 s look-back.
- **Empty throughput** in a row that exists is never filled. This covers Irish streaming drives while the player was idle, Berlin's latency drives, Berlin's other test direction, and about 2% of Vienna rows. The filled `ul_tput` (20% of DL) counts as a value, so Salzburg and Berlin's downlink tests get call and pilot labels. Berlin's uplink tests have no `dl_tput`, so they get pilot labels only.

## Caveats

- **Throughput is not always link capacity.** Only Salzburg, the Irish download drives and Berlin's full-rate tests pushed the link to capacity. NordicDat, Vienna and the Irish streaming drives logged whatever traffic was running. There, low throughput can mean light traffic rather than a weak link, which gives false 0s. Two cases are almost all 0:
  - **Irish:** measured `ul_tput` is streaming-app traffic (99th percentile 0.77 Mbps), so **every call and pilot label in `irish/` is 0**.
  - **Vienna:** the traffic switches between download and upload phases. 42% of seconds have only DL ≥ 2.5 Mbps, 32% only UL, 9% both. Upload phases last at most 21 s (median 10 s), so a 20 s look-ahead almost never has 20 straight seconds of high uplink. **Call and pilot labels in `vienna/` are 0 except for 16 rows**, and stream labels are low (`stream_720p` 29%) because download pauses during upload phases.

  All five datasets are labelled with the same rules anyway; filter by folder, or by file name for Irish (`download`/`netflix`/`amazon`), when training.
- **The 20% uplink rule is an assumption.** In Salzburg and in Berlin's downlink tests, call and pilot labels follow from DL alone (UL = 0.2 × DL). For example, `pilot_4k` needs 100 Mbps DL for 20 s straight.
- **Berlin's latency drives (A2) get no labels**, because both throughput columns are empty.

## Label coverage with the default options

Each cell gives the % of rows that are labelled / the % of labelled rows that are 1.

| | berlin | irish | nordicdat | salzburg | vienna |
|---|---|---|---|---|---|
| rows | 207,434 | 83,268 | 91,339 | 267,198 | 203,642 |
| `stream_720p` | 24% / 100% | 25% / 84% | 87% / 79% | 77% / 97% | 88% / 29% |
| `stream_1080p` | 24% / 99% | 25% / 74% | 87% / 73% | 77% / 91% | 88% / 19% |
| `stream_4k` | 24% / 84% | 25% / 28% | 87% / 62% | 77% / 67% | 88% / 14% |
| `call_720p` | 24% / 88% | 25% / 0% | 87% / 35% | 77% / 66% | 88% / 0% |
| `call_1080p` | 24% / 54% | 25% / 0% | 87% / 8% | 77% / 30% | 88% / 0% |
| `call_4k` | 24% / 9% | 25% / 0% | 87% / 0% | 77% / 1% | 88% / 0% |
| `pilot_720p` | 53% / 84% | 25% / 0% | 87% / 21% | 77% / 45% | 88% / 0% |
| `pilot_1080p` | 53% / 67% | 25% / 0% | 87% / 2% | 77% / 21% | 88% / 0% |
| `pilot_4k` | 53% / 20% | 25% / 0% | 87% / 0% | 77% / 0% | 88% / 0% |
