#!/usr/bin/env python3
"""Apply the frozen validation rule and package one final-model seed."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="followup-p3p4-remap-hier-fold0")
    parser.add_argument("--summary", type=Path, default=Path("reports/experiment-summary.csv"))
    parser.add_argument("--expected-runs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--audit", type=Path, default=Path("reports/deployment-selection.json"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    with resolve(args.summary).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    prefix = f"{args.group}-seed"
    candidates = [row for row in rows if row["experiment"].startswith(prefix)]
    if len(candidates) != args.expected_runs:
        raise SystemExit(f"Expected {args.expected_runs} final-model runs, found {len(candidates)}")

    candidates.sort(
        key=lambda row: (
            float(row["fertility_rate_mae_pp"]),
            -float(row["binary_macro_f1"]),
            int(row["experiment"].removeprefix(prefix)),
        )
    )
    selected = candidates[0]
    experiment = selected["experiment"]
    weights = PROJECT_ROOT / "runs" / "train" / experiment / "weights" / "best.pt"
    detection = PROJECT_ROOT / "reports" / "detection" / f"{experiment}.json"
    application = PROJECT_ROOT / "reports" / "application" / experiment / "summary.json"
    required = (weights, detection, application)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"Cannot package selected run; missing files: {missing}")

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "package_model.py"),
        "--experiment",
        experiment,
        "--weights",
        str(weights),
        "--detection-report",
        str(detection),
        "--application-report",
        str(application),
        "--output-dir",
        str(resolve(args.output_dir)),
        "--device",
        args.device,
        "--half" if args.half else "--no-half",
    ]
    subprocess.run(command, check=True)

    audit = {
        "selection_scope": args.group,
        "rule": [
            "lowest validation fertility-rate MAE in percentage points",
            "highest validation binary macro-F1 as tie-breaker",
            "lowest numeric seed as deterministic final tie-breaker",
        ],
        "independent_data_used_for_selection": False,
        "expected_runs": args.expected_runs,
        "selected_experiment": experiment,
        "selected_confidence": float(selected["selected_confidence"]),
        "candidates_in_rank_order": [
            {
                "experiment": row["experiment"],
                "fertility_rate_mae_pp": float(row["fertility_rate_mae_pp"]),
                "binary_macro_f1": float(row["binary_macro_f1"]),
            }
            for row in candidates
        ],
        "manifest": str(resolve(args.output_dir) / "current.json"),
    }
    audit_path = resolve(args.audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
