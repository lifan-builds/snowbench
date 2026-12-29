# SnowBench

**An open, leak-free, 100% US Public Domain benchmark for mountain snowfall forecasting.**

SnowBench evaluates 24h, 48h, and 72h mountain snowfall forecasts at lead times of 1, 3, 5, and 7 days across **34 Western US alpine SNOTEL stations** spanning **3 winter seasons (2024–2026)** — **193,546 forecast rows** (**159,391** scored against mass-gated ultrasonic + snow-pillow ground truth; **34,155** missing-observation rows strictly left unscored).

Every dataset pipeline in SnowBench uses **zero-quota, 100% US Public Domain** archives requiring no API keys or commercial restrictions:
- **Ground Truth**: [USDA NRCS AWDB SNOTEL](https://wcc.sc.egov.usda.gov/awdbRestApi/) hourly ultrasonic depth (`SNWD`) + snow-pillow SWE (`WTEQ`) + temperature (`TOBS`)
- **31-Member Ensemble Forecasts**: [NOAA/NCEP GEFS 35-day](https://data.dynamical.org/) read directly via cloud-optimized Zarr v3 HTTP byte ranges on Dynamical.org (pure Python + `numpy` + `zstandard` + `aiohttp`)
- **High-Resolution Deterministic NWP**: [NOAA AWS Open Data Dissemination](https://www.noaa.gov/information-technology/open-data-dissemination) (`s3://noaa-nbm-grib2-pds` NBM v4.2 2.5 km & `s3://noaa-hrrr-bdp-pds` HRRR 3 km) + Dynamical.org HRRR 48h Zarr v3

---

## Key Design Guarantees

1. **Zero Temporal Leakage (Strict Heap Causality)**: Chronological `init_time` ordering ensures target observations only enter fitting history strictly after `target_end <= init_time` (enforced via min-heap). Multi-day 48h/72h windows never leak future storm outcomes into shorter-lead predictions.
2. **Physics-Based Ground-Truth QC (SnowBench-GT)**: Raw SNOTEL depth jumps caused by wind drift or ultrasonic echo spikes are filtered with a Hampel despiker + snow-pillow mass gate (`new_snow = min(depth_gain, 26 * swe_gain)`, requiring `swe_gain >= 0.02"`). Rows are tagged into **Gold**, **Silver**, and **Bronze** quality tiers.
3. **Never Impute Missing Observations as Zero**: Missing sensor boundaries remain `null` (`qc_ok = false`) and are excluded from scoring. A missing snowfall reading is never treated as zero snow.
4. **Cluster-Blocked Statistical Significance**: Paired bootstrap confidence intervals and p-values resample by **storm date cluster** (`466` clusters) rather than assuming i.i.d. across correlated mountain stations and overlapping windows.
5. **100% Public-Domain Provenance**: All bundled schemas, station catalogs, sample slices, and leaderboard metrics exclude non-commercial API tiers and proprietary model weights (audited automatically via `snowbench verify-license`).

---

## 34-Station, 3-Season Public-Domain Leaderboard (2024–2026)

Evaluated strictly causally across **34 stations** (11 states: AK, AZ, CA, CO, ID, MT, NM, OR, UT, WA, WY; elevation 457 m – 3,441 m), **159,391 scored rows**, **466 storm-date clusters**.

### Overall (All 24h / 48h / 72h Windows, Leads 1–7 Days)

| Model (100% Public Domain) | Scored Rows | MAE (in) | RMSE (in) | Bias (in) | Within 2" (%) | >=6" F1 |
|---|---:|---:|---:|---:|---:|---:|
| GEFS 31-member Mean (raw) | 159,391 | 2.1388 | 4.5155 | +1.2387 | 70.61% | 0.4694 |
| NOAA NBM / GEFS Baseline | 159,391 | 2.1265 | 4.5061 | +1.2062 | 70.80% | 0.4698 |
| GEFS 31-member Median (raw) | 159,391 | 1.8151 | 4.1946 | +0.6338 | 75.45% | 0.4736 |
| **Causal `sqrt`-Ridge (GEFS 31m + NOAA)** | **159,391** | **1.2891** | **2.7995** | **-0.5449** | **81.70%** | **0.3473** |

*Storm-date cluster-blocked paired bootstrap (`2,000` resamples, `466` clusters):*
- Causal `sqrt`-Ridge vs raw GEFS 31-member Mean: **-0.8498" MAE** (`95% CI [-0.9192, -0.7832]`, `p < 0.001`), **-1.7159" RMSE** (`95% CI [-1.9256, -1.5170]`, `p < 0.001`)
- Causal `sqrt`-Ridge vs raw GEFS 31-member Median: **-0.5261" MAE** (`95% CI [-0.5829, -0.4723]`, `p < 0.001`), **-1.3951" RMSE** (`95% CI [-1.5919, -1.2140]`, `p < 0.001`)

### Breakdown by Accumulation Window (MAE / RMSE in inches)

| Window | Scored Rows | GEFS 31m Mean | GEFS 31m Median | Causal `sqrt`-Ridge |
|---|---:|---:|---:|---:|
| **24h** | 58,885 | 1.2006 / 2.6042 | 0.9737 / 2.3996 | **0.7339 / 1.8267** |
| **48h** | 52,190 | 2.2092 / 4.4644 | 1.8773 / 4.1494 | **1.3338 / 2.7992** |
| **72h** | 48,316 | 3.2062 / 6.1212 | 2.7734 / 5.6946 | **1.9174 / 3.6503** |

### Breakdown by Lead Time (MAE / RMSE in inches)

| Lead Time | Scored Rows | GEFS 31m Mean | GEFS 31m Median | Causal `sqrt`-Ridge |
|---|---:|---:|---:|---:|
| **1 day** | 42,379 | 1.8749 / 4.6185 | 1.7562 / 4.4825 | **1.0896 / 2.4321** |
| **3 days** | 39,897 | 2.0086 / 4.5436 | 1.7690 / 4.2501 | **1.2136 / 2.6618** |
| **5 days** | 39,765 | 2.2005 / 4.4268 | 1.8146 / 4.0533 | **1.3659 / 2.9513** |
| **7 days** | 37,350 | 2.5117 / 4.4602 | 1.9319 / 3.9370 | **1.5142 / 3.1452** |

### Native NOAA AWS S3 NBM v4.2 Subset (`n = 9,538` scored rows)

| Model | MAE (in) | RMSE (in) | Bias (in) | Within 2" (%) |
|---|---:|---:|---:|---:|
| GEFS 31-member Mean (same rows) | 1.2095 | 2.5194 | +0.5797 | 81.70% |
| NOAA S3 NBM v4.2 (raw) | 1.0034 | 2.2188 | +0.0358 | 84.85% |
| **Causal `sqrt`-Ridge (NBM + GEFS 31m)** | **0.8541** | **1.8933** | **-0.4427** | **87.29%** |

> **Research Note on Multi-Model Stacking**: In separate non-redistributable multi-model ablations combining additional deterministic global NWP models alongside NOAA/GEFS, causal `sqrt`-Ridge reaches `1.1720"` MAE / `2.5707"` RMSE across the same 159,391 scored rows, with Dynamical.org GEFS 31-member ensemble features providing a statistically significant incremental gain (`-0.0057"` MAE `p=0.038`, `-0.0365"` RMSE `p<0.001`). Only 100% US Public Domain sources are included in this open-source release.

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Verify 100% US Public Domain provenance on the bundled sample slice
snowbench verify-license data/sample-public-domain.jsonl

# 2. Score the bundled 3-season public-domain sample slice
snowbench score data/sample-public-domain.jsonl

# 3. Run the strict heap-causal walk-forward baseline evaluator
snowbench evaluate data/sample-public-domain.jsonl --bootstrap 500

# 4. Run the standalone unit & leakage-prevention test suite
pytest -q
```

### Rebuilding the Full 34-Station Archive (Zero API Keys Required)

1. **SNOTEL Ground Truth (USDA NRCS AWDB)**: Use `snowbench.groundtruth` to clean raw hourly AWDB JSON (`SNWD`, `WTEQ`, `TOBS`, `PREC`) into mass-gated 24h/48h/72h windows.
2. **GEFS 31-Member Ensemble (Dynamical.org Zarr v3)**: Run `python -m snowbench.dynamical --gefs --all-segments` to stream 31-member ensemble inner chunks over HTTP byte ranges (~0.7s/init-day, zero API quota).
3. **NOAA AWS S3 NBM/HRRR**: Install optional `eccodes` (`pip install -e ".[grib]"`) and run `python -m snowbench.noaa` to sample native ASNOW GRIB2 byte ranges from public NOAA S3 buckets.

---

## Repository Layout

- `snowbench/groundtruth.py` — SnowBench-GT five-stage SNOTEL QC pipeline (range gate, Hampel despiker, boundary sampler, snow-pillow mass gate, quality tiers)
- `snowbench/dynamical.py` — Zero-quota Zarr v3 `sharding_indexed` + Blosc1-zstd HTTP byte-range reader for NOAA GEFS 31-member & HRRR on Dynamical.org
- `snowbench/noaa.py` — Zero-quota NOAA AWS S3 GRIB2 `.idx` byte-range sampler for operational NBM v4.2 & HRRR
- `snowbench/score.py` — Leakage-safe regression, big-storm, classification, Brier, and storm-date cluster-blocked paired bootstrap metrics
- `snowbench/baselines.py` — Strict heap-causal (`target_end <= init_time`) walk-forward baseline evaluator
- `snowbench/cli.py` — Reproducible CLI (`score`, `evaluate`, `verify-license`)
- `snowbench/schema.json` & `snowbench/sources.json` — Formal JSON Schema (`snowbench-0.3`) and public-domain source manifest
- `data/stations.json` — 34 Western US SNOTEL station metadata catalog
- `data/sample-public-domain.jsonl` — 120-row multi-season sample slice for instant CLI verification
- `results/public-domain-3season-leaderboard.json` — Full 159,391-row benchmark results across seasons, windows, leads, and QC tiers
- `DATASET_CARD.md` & `DATA_PROVENANCE.md` — Full dataset card and redistribution audit

---

## License & Citation

- **Code**: MIT License ([LICENSE](LICENSE))
- **Data & Metadata**: 100% US Public Domain (17 U.S.C. § 105) / CC0 1.0 Universal (see [DATA_PROVENANCE.md](DATA_PROVENANCE.md))

```bibtex
@misc{snowbench2026,
  title  = {SnowBench: An Open, Leak-Free Public-Domain Benchmark for Mountain Snowfall Forecasting},
  author = {CloseSnow Contributors},
  year   = {2026},
  note   = {v0.3.0 Release Candidate}
}
```
