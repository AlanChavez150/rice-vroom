# Raw data

Five public cellular drive-test datasets, unmodified. Each has RSRP, RSRQ, RSSI, SINR and data rate, logged from a moving vehicle.

| Folder | Dataset | Summary | Main file | Download |
|---|---|---|---|---|
| `wireless-data-set/` | Salzburg | LTE, highway, 267,198 rows | `SRFG-v1.fth` | https://github.com/mherlich/wireless-data-set |
| `5Gdataset/` | Irish 5G | LTE + 5G, urban, 88,947 rows | `extracted/5G-production-dataset/` | https://github.com/uccmisl/5Gdataset |
| `NordicDat/` | NordicDat | LTE + 5G, rural highway, 91,455 rows | `nordicdat.csv` | https://zenodo.org/records/10964584 |
| `BerlinV2X/` | Berlin V2X | LTE, urban, 207,434 rows | `data/cellular_dataframe.parquet` | https://ieee-dataport.org/open-access/berlin-v2x (code: https://github.com/fraunhoferhhi/BerlinV2X) |
| `Vienna-full-4G-5G-dataset-main/` | Vienna | LTE + 5G, urban / suburban, 652,514 rows | `phone/phone_data_lte.parquet`, `phone/phone_data_5g.parquet` | https://doi.org/10.5281/zenodo.18322065 |

Row counts are LTE and 5G rows only (Irish 3G/2G rows excluded; Vienna 5G counts serving-beam rows only).
