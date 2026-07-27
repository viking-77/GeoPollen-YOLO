#!/usr/bin/env python3
"""Compare seed-42 PollenHier modules against the frozen P3/P4 hierarchy model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = "followup-p3p4-remap-hier-fold0-seed42"
DEFAULT_CANDIDATES = (
    "research-p3p4-cfh-seed42",
    "research-p3p4-dpd-hier-seed42",
    "research-p3p4-smdg-hier-seed42",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--candidates", nargs="*", default=list(DEFAULT_CANDIDATES))
    parser.add_argument("--output", type=Path, default=Path("reports/pollenhier-screening-comparison"))
    return parser.parse_args()


def load_metrics(experiment: str) -> dict:
    detection_path = PROJECT / "reports" / "detection" / f"{experiment}.json"
    application_path = PROJECT / "reports" / "application" / experiment / "summary.json"
    if not detection_path.exists() or not application_path.exists():
        raise FileNotFoundError(f"missing evaluation report for {experiment}")
    detection = json.loads(detection_path.read_text(encoding="utf-8"))
    application = json.loads(application_path.read_text(encoding="utf-8"))
    return {
        "experiment": experiment,
        "parameters": int(detection["complexity"]["parameters"]),
        "gflops": float(detection["complexity"]["gflops_at_imgsz"]),
        "map50": float(detection["overall"]["map50"]),
        "map50_95": float(detection["overall"]["map50_95"]),
        "circle_recall": float(application["four_class_detection_at_iou"]["per_class"]["circle"]["recall"]),
        "circle_f1": float(application["four_class_detection_at_iou"]["per_class"]["circle"]["f1"]),
        "binary_macro_f1": float(application["binary_detection_at_iou"]["macro_f1"]),
        "sterile_nmae": float(application["count_metrics"]["sterile"]["normalized_mae_percent"]),
        "total_nmae": float(application["count_metrics"]["total"]["normalized_mae_percent"]),
        "fertility_mae_pp": float(application["fertility_rate_percentage_point_metrics"]["mae"]),
        "fertility_r2": float(application["fertility_rate_percentage_point_metrics"]["r2"]),
        "threshold": float(application["threshold"]),
    }


def assess(candidate: dict, baseline: dict) -> dict:
    result = dict(candidate)
    result["delta"] = {
        key: candidate[key] - baseline[key]
        for key in (
            "parameters",
            "gflops",
            "map50",
            "map50_95",
            "circle_recall",
            "circle_f1",
            "binary_macro_f1",
            "sterile_nmae",
            "total_nmae",
            "fertility_mae_pp",
            "fertility_r2",
        )
    }
    result["guardrails"] = {
        "fertility_mae_improved": candidate["fertility_mae_pp"] < baseline["fertility_mae_pp"],
        "binary_macro_f1_improved": candidate["binary_macro_f1"] > baseline["binary_macro_f1"],
        "total_count_nmae_preserved": candidate["total_nmae"] <= baseline["total_nmae"] + 0.25,
        "map50_95_preserved": candidate["map50_95"] >= baseline["map50_95"] - 0.005,
        "parameters_within_budget": candidate["parameters"] <= 1_900_000,
        "gflops_within_budget": candidate["gflops"] <= 13.3,
    }
    result["admit_to_combination"] = all(result["guardrails"].values())
    return result


def markdown(baseline: dict, candidates: list[dict]) -> str:
    lines = [
        "# PollenHier seed-42 screening comparison",
        "",
        f"Frozen reference: `{baseline['experiment']}`.",
        "",
        "| Experiment | Fertility MAE (pp) | Binary macro-F1 | Sterile NMAE (%) | mAP50-95 | Circle recall | Params | GFLOPs | Admit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    rows = [dict(baseline, admit_to_combination="reference"), *candidates]
    for row in rows:
        admit = row["admit_to_combination"]
        admit_text = "reference" if admit == "reference" else ("yes" if admit else "no")
        lines.append(
            f"| {row['experiment']} | {row['fertility_mae_pp']:.4f} | {row['binary_macro_f1']:.4f} | "
            f"{row['sterile_nmae']:.4f} | {row['map50_95']:.4f} | {row['circle_recall']:.4f} | "
            f"{row['parameters']:,} | {row['gflops']:.4f} | {admit_text} |"
        )
    lines.extend(
        [
            "",
            "Admission requires improved fertility-rate MAE and binary macro-F1, total-count NMAE growth no larger "
            "than 0.25 percentage points, mAP50-95 loss no larger than 0.005, no more than 1.9 M parameters and no "
            "more than 13.3 GFLOPs. Sterile-subtype metrics are diagnostic only.",
            "",
        ]
    )
    for row in candidates:
        lines.append(f"## {row['experiment']}")
        lines.append("")
        for key, passed in row["guardrails"].items():
            lines.append(f"- {'PASS' if passed else 'FAIL'}: {key}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    baseline = load_metrics(args.baseline)
    candidates = [assess(load_metrics(name), baseline) for name in args.candidates]
    output = args.output if args.output.is_absolute() else PROJECT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps({"baseline": baseline, "candidates": candidates}, indent=2), encoding="utf-8"
    )
    output.with_suffix(".md").write_text(markdown(baseline, candidates), encoding="utf-8")
    print(markdown(baseline, candidates))


if __name__ == "__main__":
    main()
