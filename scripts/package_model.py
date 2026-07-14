#!/usr/bin/env python3
"""Package selected weights and validation-derived settings for backend deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--detection-report", type=Path, required=True)
    parser.add_argument("--application-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    weights = resolve(args.weights)
    detection = json.loads(resolve(args.detection_report).read_text(encoding="utf-8"))
    application = json.loads(resolve(args.application_report).read_text(encoding="utf-8"))
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    packaged_weights = output_dir / f"{args.experiment}.pt"
    shutil.copy2(weights, packaged_weights)
    digest = sha256(packaged_weights)
    manifest = {
        "schema_version": 1,
        "experiment": args.experiment,
        "weights": packaged_weights.name,
        "weights_sha256": digest,
        "imgsz": int(detection["imgsz"]),
        "confidence": float(application["threshold"]),
        "iou": float(application.get("nms_iou", 0.7)),
        "agnostic_nms": bool(application.get("agnostic_nms", True)),
        "max_det": int(application.get("max_det", 1000)),
        "device": args.device,
        "half": args.half,
        "class_names": ["fertile", "typical", "stain", "circle"],
        "validation": {
            "map50": detection["overall"]["map50"],
            "map50_95": detection["overall"]["map50_95"],
            "binary_macro_f1": application["binary_detection_at_iou"]["macro_f1"],
            "fertility_rate_mae_pp": application["fertility_rate_percentage_point_metrics"]["mae"],
            "parameters": detection["complexity"]["parameters"],
            "gflops_at_imgsz": detection["complexity"]["gflops_at_imgsz"],
        },
    }
    versioned_manifest = output_dir / f"{args.experiment}.json"
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    versioned_manifest.write_text(text, encoding="utf-8")
    (output_dir / "current.json").write_text(text, encoding="utf-8")
    print(f"Packaged {packaged_weights} ({digest})")
    print(f"Wrote {versioned_manifest} and {output_dir / 'current.json'}")


if __name__ == "__main__":
    main()
