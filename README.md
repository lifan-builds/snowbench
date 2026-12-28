# SnowBench v0.1

**SnowBench** is an open-source, leakage-safe benchmark for evaluating mountain snowfall forecasts against quality-controlled **USDA NRCS SNOTEL** ground truth using **100% public-domain U.S. Federal data** (**USDA NRCS AWDB** + **NOAA/NCEP NBM & HRRR**).

## Why SnowBench?

Evaluating mountain snowfall models is notoriously error-prone:
- Ultrasonic snow-depth sensors spike on wind drift, rime, and sensor glitches; raw depth gain without pillow Snow Water Equivalent (SWE) mass gain is not real snowfall.
- Imputing missing observations or missing model runs as `0.0 in` artificially inflates dry-day accuracy.
- Non-commercial third-party weather APIs cannot be legally bundled into commercially usable open-source datasets.

SnowBench v0.1 solves all three with:
1. **SnowBench-GT v0.1 (`snowbench/groundtruth.py`)** — a deterministic 5-stage SNOTEL QC pipeline (range gate, Hampel despike, 6-hourly median boundaries requiring both depth and SWE, 26:1 SLR mass gate with `>= 0.02 in` SWE floor, and hard QC flags). Missing windows stay unscored (`null`), never zero.
2. **100% Public-Domain Data (`data/snowbench-v0.1-noaa.jsonl`)** — pairs USDA NRCS AWDB SNOTEL ground truth directly against native NOAA/NCEP operational GRIB2 `ASNOW:surface` forecasts fetched via byte-range requests from NOAA Open Data Dissemination (NODD) S3 buckets (`noaa-nbm-grib2-pds` and `noaa-hrrr-bdp-pds`). Zero Open-Meteo cached data rows; zero proprietary ensemble weights.
3. **Leakage-Safe Evaluation (`snowbench/score.py`, `snowbench/walk_forward.py`)** — regression (`MAE`, `RMSE`, `Bias`) + threshold contingency (`>= 3"`, `>= 6"`, `>= 12"` CSI / POD / FAR / Brier) + strict chronological walk-forward updates (`target_end <= window_start`).

## Dataset Summary (`v0.1.0`)

- **File:** `data/snowbench-v0.1-noaa.jsonl` (`362` QC'd rows, `33` CONUS SNOTEL stations across AZ, CA, CO, ID, MT, NM, OR, UT, WA, WY)
- **Window:** `2026-12-15T13:00:00Z` through `2026-12-25T13:00:00Z` (24-hour `13:00Z -> 13:00Z` boundary; `19h` lead from `18:00Z` prior-day init)
- **Models bundled:**
  - **NOAA NBM (2.5 km CONUS `ASNOW`)**: `n = 362` non-null predictions
  - **NOAA HRRR (3 km CONUS `ASNOW`)**: `n = 355` non-null predictions (`7` missing cells preserved as `null`)

### Baseline Scores (`data/baseline-scores.json`)

| Model | n | MAE (in) | RMSE (in) | Bias (in) | >=3" CSI | >=6" CSI | >=3" Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NOAA NBM** | 362 | **1.2053** | **2.3968** | **+0.2113** | 0.4773 | 0.3864 | **0.1271** |
| **NOAA HRRR** | 355 | 1.5486 | 3.0320 | +0.9585 | **0.5047** | **0.3889** | 0.1493 |

## Quickstart

```bash
python3 -m pip install -r requirements.txt

# 1. Run unit tests + dataset schema/integrity checks
python3 -m unittest discover -s tests -v

# 2. Reproduce baseline scores from the bundled public-domain dataset
python3 -m snowbench.score data/snowbench-v0.1-noaa.jsonl \
  --field predicted_nbm_in --field predicted_hrrr_in --group-by region

# 3. Run strict chronological walk-forward check
python3 -m snowbench.walk_forward data/snowbench-v0.1-noaa.jsonl \
  --baseline-field predicted_nbm_in --min-history 20
```

### Re-fetching Raw Public-Domain Archives (Optional)

Fetching live GRIB2 byte ranges from NOAA S3 requires `eccodes` and `eccodeslib`:

```bash
python3 -m pip install eccodes eccodeslib
python3 -m snowbench.fetch_obs --stations data/stations.json --begin 2026-12-10 --end 2026-12-27
python3 -m snowbench.noaa 2026-12-15 2026-12-25 --model nbm --stations data/stations.json
python3 -m snowbench.noaa 2026-12-15 2026-12-25 --model hrrr --stations data/stations.json
python3 -m snowbench.curate --stations data/stations.json --output data/snowbench-v0.1-noaa.jsonl
```

## Licensing

- **Code (`snowbench/`, `tests/`):** MIT License — see [`LICENSE`](./LICENSE).
- **Data (`data/`, `manifest.json`, `schema.json`, `sources.json`):** CC0 1.0 Universal + U.S. Federal Government Public Domain (17 U.S.C. § 105; USDA NRCS SNOTEL & NOAA/NCEP operational archives) — see [`DATA_LICENSE.txt`](./DATA_LICENSE.txt).
