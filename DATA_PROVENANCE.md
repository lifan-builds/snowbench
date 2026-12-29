# SnowBench Data Provenance & License Audit

SnowBench v0.3 enforces a strict **100% US Public Domain / CC0** redistribution policy (`snowbench/sources.json`). Automated verification (`snowbench verify-license`) rejects any non-redistributable source or non-public forecast column.

## Included Sources (`redistributable = true`)

| Source ID | Publisher | Variables / Products | Access Method | License | Commercial Use & Redistribution |
|---|---|---|---|---|---|
| `nrcs-awdb-snotel` | USDA Natural Resources Conservation Service (NRCS) | Hourly `SNWD`, `WTEQ`, `TOBS`, `PREC` across 34 SNOTEL stations | Public Federal AWDB REST API (zero quota) | US Public Domain (17 U.S.C. § 105) | Permitted without restriction |
| `noaa-aws-s3-nbm-hrrr` | NOAA / National Weather Service (NCEP) via AWS Open Data Dissemination | Operational NBM v4.2 (`s3://noaa-nbm-grib2-pds`) and HRRR (`s3://noaa-hrrr-bdp-pds`) `ASNOW` GRIB2 | Anonymous HTTP `.idx` byte-range requests (zero quota) | US Public Domain (17 U.S.C. § 105) | Permitted without restriction |
| `dynamical-org-noaa-zarr` | NOAA / NCEP operational archives processed by [dynamical.org](https://data.dynamical.org/) | GEFS 35-day 31-member ensemble (`precipitation_surface`, `categorical_snow_surface`, `temperature_2m`) & HRRR 48h (`snowfall_surface`) | Cloud-optimized Zarr v3 sharded HTTP byte-range requests (zero quota) | US Public Domain (federal NOAA/NCEP data) | Permitted without restriction (attribution to NOAA/NCEP & dynamical.org recommended) |

## Explicitly Excluded Sources (Not Present in Open-Source Release)

To guarantee clean legal provenance and prevent license contamination, the following sources are **intentionally excluded** from SnowBench v0.3:

1. **Free-tier non-commercial weather APIs** (e.g., third-party previous-runs endpoints restricted to non-commercial use): Excluded completely; zero rows, columns, or collectors are included.
2. **Proprietary commercial forecast weights & calibration artifacts**: Excluded completely; only transparent, reproducible public-domain baselines (raw GEFS mean/median, raw NOAA NBM, and open-source causal `sqrt`-Ridge) ship with SnowBench.
3. **Restricted regional avalanche & ski-area telemetry** (e.g., private patrol stakes or regional agencies without explicit open-redistribution licenses): Excluded until explicit open licenses are granted.

## Automated Audit Verification

Run at any time to verify both `sources.json` and any JSONL dataset file:

```bash
snowbench verify-license data/sample-public-domain.jsonl
```
