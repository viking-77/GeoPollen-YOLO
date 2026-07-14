#!/usr/bin/env python3
"""Evaluate a frozen deployment package on the untouched independent set."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/models/current.json"))
    parser.add_argument("--data", type=Path, default=Path("configs/data/pollen-independent.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/independent"))
    parser.add_argument("--batch", type=int, default=16)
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
    manifest_path = resolve(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    weights = Path(manifest["weights"])
    if not weights.is_absolute():
        weights = (manifest_path.parent / weights).resolve()
    if not weights.is_file():
        raise SystemExit(f"Packaged weights not found: {weights}")
    observed_digest = sha256(weights)
    if observed_digest != manifest["weights_sha256"]:
        raise SystemExit("Packaged weight SHA-256 does not match the frozen manifest")

    data = resolve(args.data)
    output = resolve(args.output) / str(manifest["experiment"])
    detection_output = output / "detection.json"
    application_output = output / "application"
    output.mkdir(parents=True, exist_ok=True)

    common = [
        "--weights",
        str(weights),
        "--data",
        str(data),
        "--split",
        "val",
        "--imgsz",
        str(manifest["imgsz"]),
        "--device",
        str(manifest["device"]),
        "--max-det",
        str(manifest["max_det"]),
    ]
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "evaluate_detection.py"),
            *common,
            "--batch",
            str(args.batch),
            "--output",
            str(detection_output),
        ],
        check=True,
    )
    application_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate_application.py"),
        *common,
        "--threshold",
        str(manifest["confidence"]),
        "--iou",
        str(manifest["iou"]),
        "--match-iou",
        "0.5",
        "--output",
        str(application_output),
    ]
    application_command.append("--agnostic-nms" if manifest["agnostic_nms"] else "--no-agnostic-nms")
    subprocess.run(application_command, check=True)

    audit = {
        "manifest": str(manifest_path),
        "weights_sha256_verified": observed_digest,
        "data": str(data),
        "confidence_frozen_from_validation": manifest["confidence"],
        "imgsz": manifest["imgsz"],
        "iou": manifest["iou"],
        "agnostic_nms": manifest["agnostic_nms"],
        "max_det": manifest["max_det"],
        "detection_report": str(detection_output),
        "application_report": str(application_output / "summary.json"),
    }
    (output / "evaluation-audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
