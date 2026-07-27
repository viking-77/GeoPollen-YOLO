#!/usr/bin/env python3
"""Run the prespecified three-seed P3-only plus FAD challenge."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_final")
STATE = ROOT / "state/p3only_fad_challenge_state.json"
LOCK = ROOT / "state/p3only_fad_challenge.lock"
CONFIG = "configs/experiments/challenge-p3-only-fad-fold0.yaml"
SEEDS = (42, 3407, 20260714)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def logged(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{now()}] $ {' '.join(command)}\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def execute(seed: int, runtime: dict) -> dict:
    experiment = f"challenge-p3-only-fad-fold0-seed{seed}-a100-final"
    raw_weights = ROOT / f"runs/train/{experiment}/weights/best.pt"
    clean_weights = raw_weights.with_name("best-clean.pt")
    evidence = ROOT / f"evidence/p3only_fad_challenge/{experiment}"
    logs = ROOT / "logs/p3only_fad_challenge"
    evidence.mkdir(parents=True, exist_ok=True)

    if not raw_weights.is_file():
        logged(
            [sys.executable, str(ROOT / "scripts/train.py"), "--config", CONFIG,
             "--seed", str(seed), "--name", experiment],
            logs / f"{experiment}-train.log",
        )
    if not raw_weights.is_file():
        raise FileNotFoundError(raw_weights)
    if not clean_weights.is_file():
        logged(
            [sys.executable, str(ROOT / "scripts/strip_fertility_aux.py"),
             "--weights", str(raw_weights),
             "--clean-model", "configs/models/yolov13n-p3-only-hier.yaml",
             "--output", str(clean_weights)],
            logs / f"{experiment}-strip.log",
        )

    detection = evidence / "detection.json"
    application = evidence / "application"
    if not detection.is_file():
        logged(
            [sys.executable, str(ROOT / "scripts/evaluate_detection.py"),
             "--weights", str(clean_weights), "--data", "configs/data/pollen-fold0.yaml",
             "--imgsz", "960", "--batch", "16", "--max-det", "1000",
             "--output", str(detection)],
            logs / f"{experiment}-detection.log",
        )
    if not (application / "summary.json").is_file():
        logged(
            [sys.executable, str(ROOT / "scripts/evaluate_application.py"),
             "--weights", str(clean_weights), "--data", "configs/data/pollen-fold0.yaml",
             "--imgsz", "960", "--threshold", "auto", "--iou", "0.7",
             "--agnostic-nms", "--match-iou", "0.5", "--max-det", "1000",
             "--output", str(application)],
            logs / f"{experiment}-application.log",
        )

    manifest = {
        "experiment_id": experiment,
        "variant": "p3_only_fad",
        "seed": seed,
        "status": "COMPLETE",
        "role": "Post-freeze challenge; does not replace frozen P3-only unless all prespecified gates pass",
        "raw_weights": str(raw_weights),
        "raw_weights_sha256": sha256(raw_weights),
        "clean_weights": str(clean_weights),
        "clean_weights_sha256": sha256(clean_weights),
        "runtime_snapshot": runtime,
        "completed_at": now(),
    }
    atomic_json(evidence / "manifest.json", manifest)
    return manifest


def main() -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("w", encoding="utf-8")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    runtime = {
        "hostname": subprocess.check_output(["hostname"], text=True).strip(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "python": sys.version,
    }
    if "A100" not in runtime["gpu"]:
        raise RuntimeError(f"Challenge must run on A100, found {runtime['gpu']}")

    state = {"status": "RUNNING", "started_at": now(), "total": 3, "complete": 0, "failed": 0, "tasks": {}}
    atomic_json(STATE, state)
    for index, seed in enumerate(SEEDS, 1):
        experiment = f"challenge-p3-only-fad-fold0-seed{seed}-a100-final"
        manifest_path = ROOT / f"evidence/p3only_fad_challenge/{experiment}/manifest.json"
        if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "COMPLETE":
            state["complete"] += 1
            state["tasks"][experiment] = {"status": "COMPLETE", "resumed": True}
            atomic_json(STATE, state)
            continue
        state["current"] = experiment
        state["current_index"] = index
        state["tasks"][experiment] = {"status": "RUNNING", "started_at": now()}
        atomic_json(STATE, state)
        started = time.monotonic()
        try:
            execute(seed, runtime)
        except Exception as error:
            state["failed"] += 1
            state["tasks"][experiment] = {"status": "FAILED", "error": repr(error), "elapsed_seconds": round(time.monotonic() - started, 1)}
        else:
            state["complete"] += 1
            state["tasks"][experiment] = {"status": "COMPLETE", "elapsed_seconds": round(time.monotonic() - started, 1)}
        atomic_json(STATE, state)

    state.pop("current", None)
    state.pop("current_index", None)
    state["status"] = "COMPLETE" if state["failed"] == 0 else "COMPLETE_WITH_FAILURES"
    state["finished_at"] = now()
    atomic_json(STATE, state)
    if state["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
