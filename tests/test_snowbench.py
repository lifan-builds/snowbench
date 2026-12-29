"""Standalone unit and anti-leakage tests for the SnowBench public-domain package."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import pytest
import zstandard

from snowbench.baselines import evaluate_causal_baselines, load_jsonl, summarize_dataset
from snowbench.cli import main as cli_main
from snowbench.dynamical import (
    compute_gefs_member_snow_in,
    decode_blosc,
    parse_shard_index,
)
from snowbench.groundtruth import clean_hourly, hampel, range_gate
from snowbench.noaa import parse_idx_range
from snowbench.score import classification, paired_bootstrap, regression

ROOT = Path(__file__).resolve().parent.parent


def test_groundtruth_range_gate_and_hampel_reject_spikes_without_imputing_missing():
    idx = pd.date_range("2026-01-01T00:00:00Z", periods=9, freq="h")
    df = pd.DataFrame(
        {
            "snwd": [50.0, 50.0, 50.2, 50.1, 88.0, 50.2, 50.1, np.nan, 999.0],
            "wteq": [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0],
            "tobs": [20.0] * 9,
        },
        index=idx,
    )
    gated = range_gate(df)
    assert np.isnan(gated["snwd"].iloc[8])
    cleaned, spikes = clean_hourly(df)
    assert np.isnan(cleaned["snwd"].iloc[4])  # ultrasonic spike removed
    assert np.isnan(cleaned["snwd"].iloc[7])  # original missing value stays NaN (never 0)
    assert spikes.sum() >= 1


def test_decode_blosc_zstd_and_parse_shard_index_roundtrip():
    arr = np.arange(32, dtype="<f4")
    raw = arr.tobytes()
    # Build minimal valid 1-block Blosc1-zstd frame (unshuffled)
    comp = zstandard.ZstdCompressor().compress(raw)
    nbytes = len(raw)
    blocksize = nbytes
    header = struct.pack("<BBBBIII", 2, 5, 0x00, 4, nbytes, blocksize, 16 + 4 + 4 + len(comp))
    offset_tbl = struct.pack("<I", 20)
    block_hdr = struct.pack("<i", len(comp))
    frame = header + offset_tbl + block_hdr + comp
    decoded = np.frombuffer(decode_blosc(frame), dtype="<f4")
    np.testing.assert_allclose(decoded, arr)

    # Shard index test: (1, 1, 2, 1, 1) -> 2 inner chunks
    entries = np.array([[0, 128], [128, 256]], dtype="<u8").tobytes() + b"\x00\x00\x00\x00"
    parsed = parse_shard_index(entries, (1, 1, 2, 1, 1))
    assert parsed.shape == (1, 1, 2, 1, 1, 2)
    assert int(parsed[0, 0, 1, 0, 0, 0]) == 128
    assert int(parsed[0, 0, 1, 0, 0, 1]) == 256


def test_gefs_member_snow_preserves_nan_members_and_computes_slr():
    # 2 members, 2 steps of 10800s (3h)
    dt = np.array([10800.0, 10800.0])
    pr = np.array([[0.0005, 0.0005], [0.0005, np.nan]])  # mm/s
    cat = np.array([[1.0, 1.0], [1.0, 1.0]])
    t2 = np.array([[-5.0, -5.0], [-5.0, -5.0]])
    out = compute_gefs_member_snow_in(pr, cat, t2, dt)
    assert np.isfinite(out[0]) and out[0] > 0.0
    assert np.isnan(out[1])


def test_noaa_parse_idx_range_exact_match():
    lines = [
        "1:0:d=2026011000:ASNOW:surface:0-6 hour acc fcst:",
        "2:1024:d=2026011000:ASNOW:surface:6-12 hour acc fcst:",
        "3:2500:d=2026011000:APCP:surface:0-6 hour acc fcst:",
    ]
    assert parse_idx_range(lines, "20260110", "00", 0, 6) == (0, 1024)
    assert parse_idx_range(lines, "20260110", "00", 6, 12) == (1024, 2500)
    with pytest.raises(ValueError):
        parse_idx_range(lines, "20260110", "00", 12, 18)


def test_causal_baselines_strictly_forbid_future_lookahead():
    # Build two chronological sets where late observations are radically altered.
    # Predictions for early rows MUST remain bit-for-bit identical.
    base_rows = []
    for day in range(1, 50):
        base_rows.append(
            {
                "station_id": "766:UT:SNTL",
                "region": "UT",
                "elevation_m": 2795.0,
                "window_start": f"2026-01-{day:02d}T12:00:00Z" if day <= 31 else f"2026-02-{day - 31:02d}T12:00:00Z",
                "window_hours": 24,
                "lead_days": 1,
                "forecast_coverage": "dynamical_gefs_31m",
                "predicted_gefs_mean_in": 4.0 + (day % 5),
                "predicted_gefs_p50_in": 3.5 + (day % 5),
                "gefs_spread_in": 1.5,
                "gefs_iqr_in": 2.0,
                "gefs_prob_ge6": 0.4,
                "observed_snow_in": 3.0 + (day % 4),
                "qc_flags": [],
            }
        )
    altered = [dict(r) for r in base_rows]
    # Perturb only the last 5 future observations
    for r in altered[-5:]:
        r["observed_snow_in"] = 99.0

    pred_a = evaluate_causal_baselines(base_rows)
    pred_b = evaluate_causal_baselines(altered)
    for ra, rb in zip(pred_a[:-5], pred_b[:-5]):
        assert ra["predicted_causal_ridge_in"] == rb["predicted_causal_ridge_in"]


def test_scoring_and_paired_bootstrap_skip_missing_observations():
    rows = [
        {"window_start": "2026-01-01T12:00:00Z", "observed_snow_in": 6.0, "a": 10.0, "b": 6.5},
        {"window_start": "2026-01-02T12:00:00Z", "observed_snow_in": None, "a": 12.0, "b": 0.0},
        {"window_start": "2026-01-03T12:00:00Z", "observed_snow_in": 8.0, "a": 13.0, "b": 7.5},
        {"window_start": "2026-01-04T12:00:00Z", "observed_snow_in": 0.0, "a": 3.0, "b": 0.2},
    ]
    reg = regression([r["observed_snow_in"] for r in rows], [r["b"] for r in rows])
    assert reg["n"] == 3
    cls = classification([r["observed_snow_in"] for r in rows], [r["b"] for r in rows], 6.0)
    assert cls["tp"] == 2 and cls["fp"] == 0 and cls["fn"] == 0
    boot = paired_bootstrap(rows, "a", "b", n_boot=200, seed=7)
    assert boot["n"] == 3
    assert boot["mae_delta_in"] < 0


def test_bundled_sample_dataset_and_license_audit_pass():
    sample = ROOT / "data" / "sample-public-domain.jsonl"
    stations = json.loads((ROOT / "data" / "stations.json").read_text(encoding="utf-8"))
    assert len(stations) == 34
    rows = load_jsonl(sample)
    assert len(rows) == 120
    assert cli_main(["verify-license", str(sample)]) == 0
    assert cli_main(["score", str(sample)]) == 0
    summary = summarize_dataset(rows, n_boot=100)
    assert summary["scored_rows"] == 120
    assert summary["overall"]["gefs_31m_mean_raw"]["regression"]["n"] == 120
