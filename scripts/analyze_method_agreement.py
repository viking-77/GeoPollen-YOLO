#!/usr/bin/env python3
"""Analyze paired human, ImageJ and model pollen-count agreement from long-format CSV."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("fertile", "sterile", "total", "fertility_rate_percent")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/agreement"))
    parser.add_argument("--human-method", default="human")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def derive_values(row: dict[str, str]) -> dict[str, float]:
    fertile = float(row["fertile"])
    sterile = float(row["sterile"])
    total = fertile + sterile
    rate = 100.0 * fertile / total if total else 0.0
    return {"fertile": fertile, "sterile": sterile, "total": total, "fertility_rate_percent": rate}


def series_name(row: dict[str, str]) -> str:
    rater = row.get("rater", "").strip()
    return f"{row['method']}:{rater}" if rater else row["method"]


def load_series(path: Path) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, str]]:
    data: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    methods = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = series_name(row)
            image = row["image"].strip()
            if image in data[name]:
                raise ValueError(f"Duplicate image {image!r} for series {name!r}")
            data[name][image] = derive_values(row)
            methods[name] = row["method"].strip()
    if not data:
        raise ValueError("Input contains no observations")
    return dict(data), methods


def regression_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float | None]:
    error = estimate - reference
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    denominator = float(np.sum((reference - reference.mean()) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / denominator if denominator else None
    pearson = float(np.corrcoef(reference, estimate)[0, 1]) if len(reference) > 1 and reference.std() and estimate.std() else None
    sd = float(error.std(ddof=1)) if len(error) > 1 else 0.0
    mean_reference = float(np.mean(reference))
    return {
        "n": int(len(reference)),
        "mae": mae,
        "rmse": rmse,
        "normalized_mae_percent": 100.0 * mae / mean_reference if mean_reference else None,
        "r2": r2,
        "pearson_r": pearson,
        "bland_altman_bias": float(error.mean()),
        "bland_altman_lower_loa": float(error.mean() - 1.96 * sd),
        "bland_altman_upper_loa": float(error.mean() + 1.96 * sd),
    }


def pair_metrics(
    first: dict[str, dict[str, float]], second: dict[str, dict[str, float]]
) -> dict[str, dict[str, float | None]]:
    images = sorted(set(first) & set(second))
    if not images:
        raise ValueError("Compared series have no shared images")
    return {
        target: regression_metrics(
            np.asarray([first[image][target] for image in images], dtype=np.float64),
            np.asarray([second[image][target] for image in images], dtype=np.float64),
        )
        for target in TARGETS
    }


def human_consensus(
    data: dict[str, dict[str, dict[str, float]]], human_series: list[str]
) -> dict[str, dict[str, float]]:
    common_images = set.intersection(*(set(data[name]) for name in human_series))
    return {
        image: {
            target: float(np.mean([data[name][image][target] for name in human_series])) for target in TARGETS
        }
        for image in sorted(common_images)
    }


def coefficient_of_variation(matrix: np.ndarray) -> dict[str, float | None]:
    means = matrix.mean(axis=1)
    standard_deviations = matrix.std(axis=1, ddof=1)
    valid = means != 0
    values = 100.0 * standard_deviations[valid] / means[valid]
    return {
        "images": int(matrix.shape[0]),
        "raters": int(matrix.shape[1]),
        "mean_cv_percent": float(values.mean()) if len(values) else None,
        "median_cv_percent": float(np.median(values)) if len(values) else None,
    }


def icc_2_1(matrix: np.ndarray) -> float | None:
    """Two-way random-effects, absolute-agreement, single-measure ICC(2,1)."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return None
    grand = matrix.mean()
    row_means = matrix.mean(axis=1)
    column_means = matrix.mean(axis=0)
    ms_rows = k * np.sum((row_means - grand) ** 2) / (n - 1)
    ms_columns = n * np.sum((column_means - grand) ** 2) / (k - 1)
    residual = matrix - row_means[:, None] - column_means[None, :] + grand
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_columns - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if denominator else None


def human_reliability(
    data: dict[str, dict[str, dict[str, float]]], human_series: list[str]
) -> dict[str, dict[str, Any]]:
    common_images = sorted(set.intersection(*(set(data[name]) for name in human_series)))
    output = {}
    for target in TARGETS:
        matrix = np.asarray(
            [[data[name][image][target] for name in human_series] for image in common_images], dtype=np.float64
        )
        output[target] = {**coefficient_of_variation(matrix), "icc_2_1": icc_2_1(matrix)}
    return output


def flatten_pair_rows(pairs: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for comparison, target_metrics in pairs.items():
        for target, metrics in target_metrics.items():
            rows.append({"comparison": comparison, "target": target, **metrics})
    return rows


def main() -> None:
    args = parse_args()
    data, methods = load_series(resolve(args.input))
    human_series = sorted(name for name, method in methods.items() if method == args.human_method)
    if len(human_series) < 2:
        raise SystemExit("At least two human rater series are required")
    consensus = human_consensus(data, human_series)

    comparisons = {}
    for first, second in itertools.combinations(sorted(data), 2):
        comparisons[f"{first} vs {second}"] = pair_metrics(data[first], data[second])
    for name in sorted(data):
        if name not in human_series:
            comparisons[f"human-consensus vs {name}"] = pair_metrics(consensus, data[name])

    result = {
        "input": str(resolve(args.input)),
        "series": sorted(data),
        "human_series": human_series,
        "human_reliability": human_reliability(data, human_series),
        "pairwise_comparisons": comparisons,
    }
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "agreement-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = flatten_pair_rows(comparisons)
    with (output / "pairwise-metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Analyzed {len(data)} series; wrote results to {output}")


if __name__ == "__main__":
    main()
