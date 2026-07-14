#!/usr/bin/env python3
"""Create a seed-paired baseline-versus-final comparison report."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    ("Parameters", "parameters", True),
    ("GFLOPs at 960", "gflops", True),
    ("mAP50", "map50", False),
    ("mAP50-95", "map50_95", False),
    ("Binary macro-F1", "binary_macro_f1", False),
    ("Fertile count NMAE (%)", "fertile_count_nmae_percent", True),
    ("Sterile count NMAE (%)", "sterile_count_nmae_percent", True),
    ("Total count NMAE (%)", "total_count_nmae_percent", True),
    ("Fertility-rate MAE (pp)", "fertility_rate_mae_pp", True),
    ("Fertility-rate R2", "fertility_rate_r2", False),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="baseline-yolov13n-fold0")
    parser.add_argument("--final", dest="final_group", default="followup-p3p4-remap-hier-fold0")
    parser.add_argument("--experiments", type=Path, default=Path("reports/experiment-summary.csv"))
    parser.add_argument("--replicates", type=Path, default=Path("reports/replicate-summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/final-comparison"))
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def seed_rows(rows: list[dict[str, str]], prefix: str) -> dict[str, dict[str, str]]:
    marker = f"{prefix}-seed"
    return {row["experiment"].removeprefix(marker): row for row in rows if row["experiment"].startswith(marker)}


def fmt(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.4f}"


def main() -> None:
    args = parse_args()
    experiments = read_csv(resolve(args.experiments))
    replicates = read_csv(resolve(args.replicates))
    aggregate = {row["experiment_group"]: row for row in replicates}
    if args.baseline not in aggregate or args.final_group not in aggregate:
        raise SystemExit("Both baseline and final groups must be present in the replicate summary")
    baseline_runs = seed_rows(experiments, args.baseline)
    final_runs = seed_rows(experiments, args.final_group)
    common_seeds = sorted(set(baseline_runs) & set(final_runs), key=int)
    expected_runs = int(float(aggregate[args.baseline]["runs"]))
    if len(common_seeds) != expected_runs or expected_runs < 2:
        raise SystemExit(f"Expected {expected_runs} paired seeds, found {common_seeds}")

    rows = []
    for label, key, lower_is_better in METRICS:
        baseline_mean = float(aggregate[args.baseline][f"{key}_mean"])
        baseline_std = float(aggregate[args.baseline][f"{key}_std"])
        final_mean = float(aggregate[args.final_group][f"{key}_mean"])
        final_std = float(aggregate[args.final_group][f"{key}_std"])
        paired = [float(final_runs[seed][key]) - float(baseline_runs[seed][key]) for seed in common_seeds]
        paired_mean = statistics.mean(paired)
        paired_std = statistics.stdev(paired)
        relative_improvement = (
            100.0 * (baseline_mean - final_mean) / baseline_mean
            if lower_is_better
            else 100.0 * (final_mean - baseline_mean) / baseline_mean
        )
        rows.append(
            {
                "metric": label,
                "key": key,
                "lower_is_better": lower_is_better,
                "baseline_mean": baseline_mean,
                "baseline_std": baseline_std,
                "final_mean": final_mean,
                "final_std": final_std,
                "paired_final_minus_baseline_by_seed": dict(zip(common_seeds, paired, strict=True)),
                "paired_delta_mean": paired_mean,
                "paired_delta_std": paired_std,
                "relative_improvement_percent": relative_improvement,
            }
        )

    result = {
        "baseline": args.baseline,
        "final": args.final_group,
        "paired_seeds": common_seeds,
        "runs": expected_runs,
        "metrics": rows,
        "note": "Positive relative improvement always denotes a favorable change; paired delta is final minus baseline.",
    }
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Final seed-paired comparison",
        "",
        f"Baseline: `{args.baseline}`; final: `{args.final_group}`; paired seeds: {', '.join(common_seeds)}.",
        "",
        "| Metric | Baseline mean +/- SD | Final mean +/- SD | Paired delta (final - baseline) | Relative improvement |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {metric} | {baseline_mean} +/- {baseline_std} | {final_mean} +/- {final_std} | "
            "{paired_delta_mean} +/- {paired_delta_std} | {relative_improvement_percent:.2f}% |".format(
                metric=row["metric"],
                baseline_mean=fmt(row["baseline_mean"]),
                baseline_std=fmt(row["baseline_std"]),
                final_mean=fmt(row["final_mean"]),
                final_std=fmt(row["final_std"]),
                paired_delta_mean=fmt(row["paired_delta_mean"]),
                paired_delta_std=fmt(row["paired_delta_std"]),
                relative_improvement_percent=row["relative_improvement_percent"],
            )
        )
    lines.extend(
        [
            "",
            "Positive relative improvement denotes a favorable change for every row. The paired delta retains its",
            "algebraic sign, so negative deltas are favorable for error, parameter and FLOP metrics.",
            "",
        ]
    )
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output.with_suffix('.json')} and {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
