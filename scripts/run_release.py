#!/usr/bin/env python3
"""Reproduce the published P3-only + FAD seed-3407 training and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/geopollen-yolo-p3-fad-seed3407.yaml"
EXPERIMENT = "geopollen-yolo-p3-fad-fold0-seed3407"
EXPECTED_BASE_COMMIT = "b6bacc43f78be784f007d8c30b7ca243f143448a"
EXPECTED_PRETRAINED_SHA256 = "6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse an existing raw checkpoint; evaluation is always regenerated.",
    )
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def now() -> str:
    return datetime.now().astimezone().isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run(command: list[str], log: Path, env: dict[str, str]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{now()}] $ {' '.join(command)}\n")
        stream.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def ensure_release_ancestry() -> None:
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", EXPECTED_BASE_COMMIT, "HEAD"],
        cwd=ROOT,
        check=True,
    )
    pretrained = ROOT / "artifacts/pretrained/yolov13n.pt"
    observed = sha256(pretrained)
    if observed != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(
            f"Pretrained checkpoint mismatch: expected {EXPECTED_PRETRAINED_SHA256}, got {observed}"
        )


def validate_existing_run(run_dir: Path) -> None:
    args_path = run_dir / "args.yaml"
    raw_weights = run_dir / "weights/best.pt"
    if not args_path.is_file() or not raw_weights.is_file():
        raise RuntimeError(f"Existing run is incomplete: {run_dir}")
    train_args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    if int(train_args.get("seed", -1)) != 3407:
        raise RuntimeError(f"Existing run has the wrong seed: {train_args.get('seed')}")
    if int(train_args.get("imgsz", -1)) != 960:
        raise RuntimeError(f"Existing run has the wrong image size: {train_args.get('imgsz')}")


def main() -> None:
    args = parse_args()
    ensure_release_ancestry()

    run_dir = ROOT / "runs/train" / EXPERIMENT
    raw_weights = run_dir / "weights/best.pt"
    clean_weights = run_dir / "weights/best-clean.pt"
    logs = ROOT / "logs/release"
    evidence = ROOT / "evidence/release"

    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    env.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".config/ultralytics"))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    env.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))

    if run_dir.exists() and not args.reuse_existing:
        raise RuntimeError(
            f"{run_dir} already exists. Remove it or pass --reuse-existing after checking its provenance."
        )

    if args.reuse_existing:
        validate_existing_run(run_dir)
    else:
        run(
            [
                sys.executable,
                str(ROOT / "scripts/train.py"),
                "--config",
                str(CONFIG),
                "--seed",
                "3407",
                "--name",
                EXPERIMENT,
                "--device",
                args.device,
            ],
            logs / "train.log",
            env,
        )

    if not raw_weights.is_file():
        raise FileNotFoundError(raw_weights)

    run(
        [
            sys.executable,
            str(ROOT / "scripts/strip_fertility_aux.py"),
            "--weights",
            str(raw_weights),
            "--clean-model",
            "configs/models/yolov13n-p3-only-hier.yaml",
            "--output",
            str(clean_weights),
        ],
        logs / "strip.log",
        env,
    )

    if not args.skip_evaluation:
        run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_detection.py"),
                "--weights",
                str(clean_weights),
                "--data",
                "configs/data/pollen-fold0.yaml",
                "--imgsz",
                "960",
                "--batch",
                "16",
                "--max-det",
                "1000",
                "--output",
                str(evidence / "detection.json"),
            ],
            logs / "detection.log",
            env,
        )
        run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_application.py"),
                "--weights",
                str(clean_weights),
                "--data",
                "configs/data/pollen-fold0.yaml",
                "--imgsz",
                "960",
                "--threshold",
                "auto",
                "--iou",
                "0.7",
                "--agnostic-nms",
                "--match-iou",
                "0.5",
                "--max-det",
                "1000",
                "--output",
                str(evidence / "application"),
            ],
            logs / "application.log",
            env,
        )

    import torch
    import ultralytics

    manifest = {
        "schema_version": 1,
        "release": EXPERIMENT,
        "seed": 3407,
        "status": "COMPLETE",
        "base_commit": EXPECTED_BASE_COMMIT,
        "release_commit": git_output("rev-parse", "HEAD"),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "ultralytics_version": ultralytics.__version__,
        "ultralytics_source": ultralytics.__file__,
        "config_sha256": sha256(CONFIG),
        "model_config_sha256": sha256(ROOT / "configs/models/yolov13n-p3-only-fad.yaml"),
        "data_config_sha256": sha256(ROOT / "configs/data/pollen-fold0.yaml"),
        "train_split_sha256": sha256(ROOT / "splits/fold_0/train.txt"),
        "val_split_sha256": sha256(ROOT / "splits/fold_0/val.txt"),
        "pretrained_sha256": sha256(ROOT / "artifacts/pretrained/yolov13n.pt"),
        "raw_weights": str(raw_weights.relative_to(ROOT)),
        "raw_weights_sha256": sha256(raw_weights),
        "clean_weights": str(clean_weights.relative_to(ROOT)),
        "clean_weights_sha256": sha256(clean_weights),
        "completed_at": now(),
    }
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
