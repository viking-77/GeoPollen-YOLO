#!/usr/bin/env python3
"""Run the frozen Fig. 9 P3-only checkpoint evaluation matrix.

This orchestrator intentionally delegates metric computation to the project's
audited ``evaluate_detection.py`` and ``evaluate_application.py`` scripts.  It
adds checkpoint hashing, fail-closed state tracking, and a machine-readable
manifest so that the local manuscript build can trace every reported value.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
PYTHON = Path("/home/a100/mystudy/enyolov13/.conda/envs/enyolov13/bin/python")
DATA = PROJECT / "configs/data/pollen-fold0.yaml"
OUTPUT_ROOT = PROJECT / "evidence/fig9_p3only_seed3407"
STATE_PATH = PROJECT / "state/fig9_p3only_evaluation_state.json"
MANIFEST_PATH = OUTPUT_ROOT / "manifest.json"

MODELS = [
    {
        "slug": "p3_only",
        "label": "P3-only",
        "weights": Path(
            "/home/a100/mystudy/pollen_insight_a100_final/runs/train/"
            "scale-p3-only-hier-fold0-seed3407-a100-final/weights/best.pt"
        ),
        "role": "baseline",
    },
    {
        "slug": "p3_only_fad",
        "label": "GeoPollen-YOLO (P3-only + FAD)",
        "weights": Path(
            "/home/a100/mystudy/pollen_insight_a100_final/runs/train/"
            "challenge-p3-only-fad-fold0-seed3407-a100-final/weights/best-clean.pt"
        ),
        "role": "selected_model",
    },
    {
        "slug": "cfh_aux",
        "label": "Conditional head + auxiliary loss",
        "weights": PROJECT
        / "runs/train/fig9-p3only-cfh-aux-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "conditional",
        "label": "Conditional hierarchy head",
        "weights": PROJECT
        / "runs/train/fig9-p3only-conditional-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "conditional_aux",
        "label": "Conditional hierarchy + auxiliary",
        "weights": PROJECT
        / "runs/train/fig9-p3only-conditional-aux-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "dpd_hier",
        "label": "DPD + hierarchy",
        "weights": PROJECT
        / "runs/train/fig9-p3only-dpd-hier-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "fad_ema",
        "label": "FAD with EMA teacher",
        "weights": PROJECT
        / "runs/train/fig9-p3only-fad-ema-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "fad_ema_lite",
        "label": "FAD with lightweight EMA teacher",
        "weights": PROJECT
        / "runs/train/fig9-p3only-fad-ema-lite-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "frc",
        "label": "Fertility-rate consistency",
        "weights": PROJECT
        / "runs/train/fig9-p3only-frc-seed3407-geopollen-retry1/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "nwd",
        "label": "Normalized Wasserstein distance",
        "weights": PROJECT
        / "runs/train/fig9-p3only-nwd-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
    {
        "slug": "smdg_hier",
        "label": "SMDG + hierarchy",
        "weights": PROJECT
        / "runs/train/fig9-p3only-smdg-hier-seed3407-geopollen/weights/best.pt",
        "role": "optimization",
    },
]


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    print("RUN", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=PROJECT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {log_path}")


def main() -> None:
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    if not DATA.is_file():
        raise FileNotFoundError(DATA)
    for model in MODELS:
        if not model["weights"].is_file():
            raise FileNotFoundError(model["weights"])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT / "yolov13-main")
    env["YOLO_CONFIG_DIR"] = str(PROJECT / ".config/ultralytics")
    env["MPLCONFIGDIR"] = str(PROJECT / ".cache/matplotlib")
    env["TORCH_HOME"] = str(PROJECT / ".cache/torch")
    env["NO_ALBUMENTATIONS_UPDATE"] = "1"

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    entries = []
    for model in MODELS:
        entries.append(
            {
                **{key: str(value) if isinstance(value, Path) else value for key, value in model.items()},
                "sha256": sha256(model["weights"]),
            }
        )
    manifest = {
        "schema": "geopollen.fig9.p3only.evaluation.v1",
        "created_at": now(),
        "python": str(PYTHON),
        "project": str(PROJECT),
        "pythonpath": env["PYTHONPATH"],
        "data": str(DATA),
        "data_sha256": sha256(DATA),
        "protocol": {
            "split": "val",
            "imgsz": 960,
            "batch": 16,
            "device": "0",
            "max_det": 1000,
            "application_threshold": "auto",
            "nms_iou": 0.7,
            "agnostic_nms": True,
            "match_iou": 0.5,
            "seed": 3407,
        },
        "models": entries,
    }
    write_json(MANIFEST_PATH, manifest)

    state = {
        "status": "RUNNING",
        "started_at": now(),
        "total": len(MODELS),
        "completed": [],
        "current": None,
        "error": None,
        "manifest": str(MANIFEST_PATH),
    }
    write_json(STATE_PATH, state)

    try:
        for model in MODELS:
            slug = model["slug"]
            model_dir = OUTPUT_ROOT / slug
            model_dir.mkdir(parents=True, exist_ok=True)
            state["current"] = slug
            write_json(STATE_PATH, state)

            run(
                [
                    str(PYTHON),
                    "scripts/evaluate_detection.py",
                    "--weights",
                    str(model["weights"]),
                    "--data",
                    str(DATA),
                    "--split",
                    "val",
                    "--imgsz",
                    "960",
                    "--batch",
                    "16",
                    "--device",
                    "0",
                    "--max-det",
                    "1000",
                    "--output",
                    str(model_dir / "detection.json"),
                ],
                model_dir / "detection.log",
                env,
            )
            run(
                [
                    str(PYTHON),
                    "scripts/evaluate_application.py",
                    "--weights",
                    str(model["weights"]),
                    "--data",
                    str(DATA),
                    "--split",
                    "val",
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
                    "--device",
                    "0",
                    "--output",
                    str(model_dir / "application"),
                ],
                model_dir / "application.log",
                env,
            )
            state["completed"].append(slug)
            state["current"] = None
            write_json(STATE_PATH, state)

        state["status"] = "COMPLETE"
        state["finished_at"] = now()
        write_json(STATE_PATH, state)
    except Exception as exc:
        state["status"] = "FAILED"
        state["failed_at"] = now()
        state["error"] = repr(exc)
        write_json(STATE_PATH, state)
        raise


if __name__ == "__main__":
    main()
