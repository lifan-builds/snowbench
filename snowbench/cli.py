"""Reproducible CLI for SnowBench v0.3 (100% US Public Domain)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .baselines import load_jsonl, summarize_dataset
from .score import big_storm_regression, brier, classification, regression

FORBIDDEN_KEY_PREFIXES = ("predicted_om_",)


def cmd_score(args: argparse.Namespace) -> int:
    rows = load_jsonl(args.dataset)
    obs = [r.get("observed_snow_in") for r in rows]
    fields = args.fields or [
        "predicted_gefs_mean_in",
        "predicted_gefs_p50_in",
        "predicted_nbm_in",
        "predicted_hrrr_in",
    ]
    report = {
        "dataset": str(args.dataset),
        "rows": len(rows),
        "scored_obs_rows": sum(1 for y in obs if isinstance(y, (int, float))),
        "models": {},
    }
    for field in fields:
        preds = [r.get(field) for r in rows]
        reg = regression(obs, preds)
        if reg["n"] == 0:
            continue
        report["models"][field] = {
            "regression": reg,
            "big_storm_6in": big_storm_regression(obs, preds, 6.0),
            "classification_3in": classification(obs, preds, 3.0),
            "classification_6in": classification(obs, preds, 6.0),
            "brier_6in": brier(obs, preds, 6.0),
        }
    print(json.dumps(report, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    rows = load_jsonl(args.dataset)
    summary = summarize_dataset(rows, n_boot=args.bootstrap)
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_verify_license(args: argparse.Namespace) -> int:
    """Verify every source in sources.json is redistributable and dataset rows have zero non-public fields."""
    sources_path = Path(__file__).resolve().parent / "sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    bad_sources = [s["id"] for s in sources["sources"] if not s.get("redistributable")]
    if bad_sources:
        print(f"FAIL: non-redistributable sources present: {bad_sources}", file=sys.stderr)
        return 1

    checked_rows = 0
    if args.dataset:
        for idx, row in enumerate(load_jsonl(args.dataset), start=1):
            checked_rows += 1
            for k in row:
                if any(k.startswith(pref) for pref in FORBIDDEN_KEY_PREFIXES):
                    print(f"FAIL: forbidden non-public field {k!r} at row {idx}", file=sys.stderr)
                    return 1
            lic = str((row.get("source") or {}).get("license", ""))
            if "Public Domain" not in lic:
                print(f"FAIL: row {idx} missing US Public Domain license tag ({lic!r})", file=sys.stderr)
                return 1

    print(
        json.dumps(
            {
                "status": "PASS",
                "redistributable_sources": [s["id"] for s in sources["sources"]],
                "checked_rows": checked_rows,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="snowbench",
        description="SnowBench v0.3: Leak-free public-domain mountain snowfall benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score prediction columns in a SnowBench JSONL file")
    p_score.add_argument("dataset", type=Path)
    p_score.add_argument("--fields", nargs="+", help="Prediction fields to score")
    p_score.set_defaults(func=cmd_score)

    p_eval = sub.add_parser("evaluate", help="Run leak-free causal walk-forward baseline evaluation")
    p_eval.add_argument("dataset", type=Path)
    p_eval.add_argument("--bootstrap", type=int, default=2000, help="Paired bootstrap resamples")
    p_eval.add_argument("--output", type=Path, help="Optional JSON output path")
    p_eval.set_defaults(func=cmd_evaluate)

    p_lic = sub.add_parser(
        "verify-license",
        help="Verify 100% US Public Domain provenance on sources.json and optional JSONL dataset",
    )
    p_lic.add_argument("dataset", type=Path, nargs="?")
    p_lic.set_defaults(func=cmd_verify_license)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
