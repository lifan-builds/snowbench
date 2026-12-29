# SnowBench v0.3 Dataset Card

## Dataset Summary

**SnowBench v0.3** is a multi-season, point-verified mountain snowfall forecast benchmark pairing **USDA NRCS SNOTEL** ground-truth snow telemetry with zero-quota **NOAA/NCEP** operational numerical weather prediction archives (**GEFS 31-member ensemble** via Dynamical.org Zarr v3 and **NBM v4.2 / HRRR** via NOAA AWS Open Data Dissemination).

- **Stations**: 34 mountain SNOTEL sites across 11 Western US states (`CO: 11`, `CA: 6`, `UT: 4`, `WA: 4`, `ID: 2`, `WY: 2`, `AK: 1`, `AZ: 1`, `MT: 1`, `NM: 1`, `OR: 1`)
- **Elevation Range**: `457.2 m` to `3,441.2 m` (median `2,688.3 m`)
- **Time Span**: 3 Northern Hemisphere winter seasons (`2024-11-01` to `2025-04-30`, `2025-11-01` to `2026-04-30`, `2026-10-15` to `2026-12-27`; 457 winter init days)
- **Forecast Windows**: `24h`, `48h`, `72h` aligned to synoptic `12:00Z` / morning report boundaries
- **Forecast Lead Times**: `1`, `3`, `5`, `7` days prior to `window_start`
- **Scale**: `193,546` public-domain forecast rows (`159,391` scored rows with valid `observed_snow_in`; `34,155` unscored missing-observation rows)

---

## Ground-Truth Construction (`SnowBench-GT`)

Ultrasonic snow depth sensors (`SNWD`) in alpine environments suffer from wind drifting, acoustic echoes, and mid-storm settlement. SnowBench-GT converts raw hourly AWDB telemetry into verified snowfall via five deterministic stages (`snowbench/groundtruth.py`):

1. **Physical Range Gate**: Values outside `SNWD [0, 400"]`, `WTEQ [0, 250"]`, `TOBS [-60, 120°F]` become `NaN`.
2. **Hampel Despiker**: 7-hour centered Hampel filter (`4 * 1.4826 * MAD`, `1.0"` floor) removes single-hour sensor spikes.
3. **Boundary Sampling**: Each 6-hour boundary requires the median of `>= 3` valid readings within `±2h` for **both** depth (`SNWD`) and snow-water equivalent (`WTEQ`).
4. **Snow-Pillow Mass Gate**: Per 6h step, `new_snow = min(depth_gain, 26.0 * swe_gain)` if `swe_gain >= 0.02"`, else `0.0"`. Depth increases without pillow mass gain are rejected as wind drift or sensor creep.
5. **Quality Flags & Tiers**:
   - **Gold** (`94,416` scored rows): Zero QC flags.
   - **Silver** (`64,243` scored rows): Soft physical context flags only (`spike_removed`, `rain_on_snow`, `melt_loss`, `warm_window`).
   - **Bronze** (`732` scored rows): Hard flags present (`missing_boundary`, `depth_without_swe`, `slr_implausible`); rows with unmeasurable boundaries have `observed_snow_in = null` and `qc_ok = false`.

---

## Missing Data & Anti-Leakage Protocol

- **No Zero Imputation**: Missing SNOTEL observations (`34,155` rows) remain `null` and are strictly omitted from every metric. Missing forecast members also remain `null`.
- **Chronological Evaluation**: All adaptive post-processing baselines must run in strict `init_time` order. A target observation covering `[window_start, target_end]` may **not** enter training history until `target_end <= next_init_time`.
- **Cluster-Blocked Significance**: Standard errors and 95% confidence intervals are computed via paired bootstrap resampling over `466` storm-date clusters (`window_start[:10]`), accounting for spatial correlation across nearby resorts and temporal overlap of 24h/48h/72h windows.

---

## Known Limitations

1. **Settled vs. Cleared-Board Snowfall**: SNOTEL ultrasonic sensors measure settled pack depth gain rather than cleared snowboard patrol stake measurements. During prolonged multi-day storms, self-weight compaction causes SNOTEL gains to sit below cleared-board totals.
2. **Grid-to-Point Resolution Gap**: GEFS 31-member operates on a `0.25°` (~25 km) grid, whereas mountain snowfall varies sharply across complex ridgelines. Orographic downscaling and high-resolution NWP (NBM 2.5 km / HRRR 3 km) materially reduce grid-scale error.
3. **Regional Scope**: v0.3 covers Western United States federal SNOTEL stations only, because non-US regional avalanche/ski telemetry networks carry heterogeneous redistribution licenses.
