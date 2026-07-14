#!/usr/bin/env python3
"""Merge detection and application reports into publication-ready CSV/Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detection-dir", type=Path, default=Path("reports/detection"))
    parser.add_argument("--application-dir", type=Path, default=Path("reports/application"))
    parser.add_argument("--output", type=Path, default=Path("reports/experiment-summary"))
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def nested(data: dict[str, Any], *keys: str) -> Any:
    value: Any = data
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def build_row(experiment: str, detection: dict[str, Any], application: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "imgsz": detection.get("imgsz"),
        "parameters": nested(detection, "complexity", "parameters"),
        "gflops": nested(detection, "complexity", "gflops_at_imgsz"),
        "precision": nested(detection, "overall", "precision"),
        "recall": nested(detection, "overall", "recall"),
        "map50": nested(detection, "overall", "map50"),
        "map75": nested(detection, "overall", "map75"),
        "map50_95": nested(detection, "overall", "map50_95"),
        "fertile_map50": nested(detection, "per_class", "fertile", "map50"),
        "fertile_map50_95": nested(detection, "per_class", "fertile", "map50_95"),
        "sterile_binary_f1": nested(application, "binary_detection_at_iou", "per_class", "sterile", "f1"),
        "binary_micro_f1": nested(application, "binary_detection_at_iou", "micro_f1"),
        "binary_macro_f1": nested(application, "binary_detection_at_iou", "macro_f1"),
        "four_class_micro_f1": nested(application, "four_class_detection_at_iou", "micro_f1"),
        "four_class_macro_f1": nested(application, "four_class_detection_at_iou", "macro_f1"),
        "fertile_count_nmae_percent": nested(application, "count_metrics", "fertile", "normalized_mae_percent"),
        "sterile_count_nmae_percent": nested(application, "count_metrics", "sterile", "normalized_mae_percent"),
        "total_count_nmae_percent": nested(application, "count_metrics", "total", "normalized_mae_percent"),
        "fertility_rate_mae_pp": nested(application, "fertility_rate_percentage_point_metrics", "mae"),
        "fertility_rate_r2": nested(application, "fertility_rate_percentage_point_metrics", "r2"),
        "selected_confidence": application.get("threshold"),
    }


def markdown_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "experiment",
        "imgsz",
        "parameters",
        "gflops",
        "map50",
        "map50_95",
        "binary_macro_f1",
        "fertile_count_nmae_percent",
        "sterile_count_nmae_percent",
        "fertility_rate_mae_pp",
    ]
    labels = [
        "Experiment",
        "Input",
        "Params",
        "GFLOPs",
        "mAP50",
        "mAP50–95",
        "Binary macro-F1",
        "Fertile NMAE (%)",
        "Sterile NMAE (%)",
        "Fertility MAE (pp)",
    ]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(labels) - 1)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(markdown_value(row[column]) for column in columns) + " |" for row in rows
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    detection_dir = resolve(args.detection_dir)
    application_dir = resolve(args.application_dir)
    output = resolve(args.output)
    rows = []
    for detection_path in sorted(detection_dir.glob("*.json")):
        experiment = detection_path.stem
        application_path = application_dir / experiment / "summary.json"
        application = read_json(application_path) if application_path.exists() else {}
        rows.append(build_row(experiment, read_json(detection_path), application))
    if not rows:
        raise SystemExit(f"No detection JSON files found in {detection_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(output.with_suffix(".md"), rows)
    print(f"Wrote {len(rows)} experiments to {output.with_suffix('.csv')} and {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
