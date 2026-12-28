from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from snowbench.curate import curate_noaa_rows
from snowbench.groundtruth import clean_hourly, score_window
from snowbench.noaa import latest_synoptic_init, nbm_lead_steps, parse_idx_range
from snowbench.score import classification, regression, score_rows
from snowbench.walk_forward import run

ROOT = Path(__file__).resolve().parents[1]


class GroundTruthTest(unittest.TestCase):
    def test_depth_without_mass_is_flagged_and_not_counted(self):
        idx = pd.date_range("2026-01-01", periods=72, freq="h")
        df = pd.DataFrame(
            {"snwd": [10.0] * 48 + [20.0] * 24, "wteq": [1.0] * 72, "tobs": [20.0] * 72},
            index=idx,
        )
        cleaned, spikes = clean_hourly(df)
        win = score_window(cleaned, spikes, idx[60], 24)
        self.assertIn("depth_without_swe", win.flags)
        self.assertEqual(win.snow_in, 0.0)

    def test_missing_boundary_is_never_zero(self):
        idx = pd.date_range("2026-01-01", periods=72, freq="h")
        df = pd.DataFrame(
            {"snwd": [10.0] * 72, "wteq": [1.0] * 72, "tobs": [20.0] * 72},
            index=idx,
        )
        df.iloc[58:63, df.columns.get_loc("wteq")] = math.nan
        cleaned, spikes = clean_hourly(df)
        win = score_window(cleaned, spikes, idx[60], 24)
        self.assertIn("missing_boundary", win.flags)
        self.assertTrue(math.isnan(win.snow_in))


class ScoringAndWalkForwardTest(unittest.TestCase):
    def test_regression_and_threshold_contingency(self):
        self.assertEqual(regression([0, 3, 6], [1, 2, 9])["mae_in"], 1.6667)
        result = classification([0, 3, 6], [1, 2, 9], 3)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))

    def test_missing_values_are_omitted(self):
        result = score_rows(
            [
                {"observed_snow_in": 1, "predicted_nbm_in": None},
                {"observed_snow_in": 2, "predicted_nbm_in": 3},
            ]
        )
        self.assertEqual(result["models"]["nbm_in"]["regression"]["n"], 1)

    def test_walk_forward_respects_target_end_causality(self):
        rows = [
            {
                "window_start": f"2026-01-{day:02d}T13:00:00Z",
                "target_end": f"2026-01-{day + 1:02d}T13:00:00Z",
                "lead_hours": 19,
                "window_hours": 24,
                "station_id": f"s{day}",
                "region": "UT",
                "observed_snow_in": 10.0,
                "predicted_nbm_in": 5.0,
            }
            for day in range(1, 24)
        ]
        result = run(rows, baseline_field="predicted_nbm_in", min_history=20)
        self.assertEqual(result["models"]["nbm_in"]["regression"]["mae_in"], 5.0)
        self.assertLess(result["models"]["walk_forward_in"]["regression"]["mae_in"], 5.0)


class NoaaAndCurationTest(unittest.TestCase):
    def test_parse_idx_range_and_synoptic_planning(self):
        lines = [
            "10:1000:d=2026122706:APCP:surface:30-36 hour acc fcst:",
            "11:2000:d=2026122706:ASNOW:surface:30-36 hour acc fcst:",
            "12:3500:d=2026122706:TMP:2 m above ground:36 hour fcst:",
        ]
        self.assertEqual(parse_idx_range(lines, "20261227", "06", 30, 36), (2000, 3500))
        self.assertEqual(parse_idx_range(lines[:2], "20261227", "06", 30, 36), (2000, None))
        issued = datetime(2026, 12, 27, 13, 5, tzinfo=timezone.utc)
        init = latest_synoptic_init(issued, min_lag_hours=2)
        self.assertEqual(init, datetime(2026, 12, 27, 6, 0, tzinfo=timezone.utc))
        plans = nbm_lead_steps(init, issued)
        self.assertEqual([p["lead_days"] for p in plans], [1, 3, 5, 7])
        self.assertEqual(plans[0]["steps_24h"], [36, 42, 48, 54])

    def test_curate_noaa_rows_public_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            awdb_dir = root / "awdb"
            noaa_dir = root / "noaa"
            awdb_dir.mkdir()
            noaa_dir.mkdir()
            idx = pd.date_range("2026-12-14 00:00", periods=96, freq="h")
            snwd = [{"date": ts.strftime("%Y-%m-%d %H:%M"), "value": 20.0 + (4.0 if i >= 45 else 0.0)} for i, ts in enumerate(idx)]
            wteq = [{"date": ts.strftime("%Y-%m-%d %H:%M"), "value": 5.0 + (0.4 if i >= 45 else 0.0)} for i, ts in enumerate(idx)]
            tobs = [{"date": ts.strftime("%Y-%m-%d %H:%M"), "value": 22.0} for ts in idx]
            (awdb_dir / "766_UT_SNTL.json").write_text(
                json.dumps(
                    [
                        {
                            "stationTriplet": "766:UT:SNTL",
                            "data": [
                                {"stationElement": {"elementCode": "SNWD"}, "values": snwd},
                                {"stationElement": {"elementCode": "WTEQ"}, "values": wteq},
                                {"stationElement": {"elementCode": "TOBS"}, "values": tobs},
                            ],
                        }
                    ]
                )
            )
            for model, val in (("nbm", 4.25), ("hrrr", 3.75)):
                (noaa_dir / f"{model}-2026-12-15.json").write_text(
                    json.dumps(
                        {
                            "init_time": "2026-12-14T18:00:00+00:00",
                            "model": model,
                            "window_start": "2026-12-15T13:00:00+00:00",
                            "window_hours": 24,
                            "snow_in": {"766:UT:SNTL": val},
                        }
                    )
                )
            stations = [
                {
                    "stationTriplet": "766:UT:SNTL",
                    "name": "Snowbird",
                    "networkCode": "SNTL",
                    "stateCode": "UT",
                    "latitude": 40.56,
                    "longitude": -111.66,
                    "elevation": 9170,
                    "dataTimeZone": -7,
                }
            ]
            rows = curate_noaa_rows(stations, awdb_dir, noaa_dir)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["predicted_nbm_in"], 4.25)
            self.assertEqual(rows[0]["predicted_hrrr_in"], 3.75)


class BundledDatasetIntegrityTest(unittest.TestCase):
    def test_manifest_checksums_and_strict_public_domain_purity(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        schema = json.loads((ROOT / "schema.json").read_text())
        allowed_keys = set(schema["properties"].keys())
        required_keys = set(schema["required"])

        for rel_path, meta in manifest["files"].items():
            path = ROOT / rel_path
            self.assertTrue(path.exists(), f"Missing {rel_path}")
            self.assertEqual(path.stat().st_size, meta["bytes"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["sha256"])

        raw_jsonl = (ROOT / "data" / "snowbench-v0.1-noaa.jsonl").read_text()
        self.assertNotIn("open-meteo", raw_jsonl.lower())
        rows = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
        self.assertEqual(len(rows), manifest["row_count"])
        for row in rows:
            self.assertTrue(required_keys.issubset(row.keys()))
            self.assertTrue(set(row.keys()).issubset(allowed_keys))
            self.assertEqual(row["schema_version"], "snowbench-0.1")
            self.assertTrue(row["qc_ok"])
            self.assertLess(row["init_time"], row["window_start"])
            self.assertIn("Public Domain", row["provenance"]["license"]["observation"])
            self.assertIn("Public Domain", row["provenance"]["license"]["forecast"])


if __name__ == "__main__":
    unittest.main()
