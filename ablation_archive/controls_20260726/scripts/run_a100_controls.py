#!/usr/bin/env python3
"""Run four post-selection controls on A100 with isolated source and evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
STATE = ROOT / "state" / "control_queue_state.json"
CONTROLS = (
    ("research-p3p4-conditional-fold0.yaml", "research-p3p4-conditional-fold0-seed42-a100-final"),
    ("research-p3p4-conditional-aux-fold0.yaml", "research-p3p4-conditional-aux-fold0-seed42-a100-final"),
    ("research-p3p4-fad-ema-fold0.yaml", "research-p3p4-fad-ema-seed42-a100-final"),
    ("research-p3p4-fad-ema-lite-fold0.yaml", "research-p3p4-fad-ema-lite-seed42-a100-final"),
)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{now()}] $ {' '.join(command)}\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def execute(config: str, name: str) -> None:
    weights = ROOT / "runs" / "train" / name / "weights" / "best.pt"
    evidence = ROOT / "evidence" / name
    evidence.mkdir(parents=True, exist_ok=True)
    if not weights.is_file():
        run([sys.executable, "scripts/train.py", "--config", f"configs/experiments/{config}", "--seed", "42", "--name", name], ROOT / "logs" / f"{name}.log")
    if not weights.is_file():
        raise FileNotFoundError(weights)

    detection = evidence / "detection.json"
    application = evidence / "application"
    if not detection.is_file():
        run([sys.executable, "scripts/evaluate_detection.py", "--weights", str(weights), "--data", "configs/data/pollen-fold0.yaml", "--imgsz", "960", "--batch", "16", "--max-det", "1000", "--output", str(detection)], ROOT / "logs" / f"{name}-detection.log")
    if not (application / "summary.json").is_file():
        run([sys.executable, "scripts/evaluate_application.py", "--weights", str(weights), "--data", "configs/data/pollen-fold0.yaml", "--imgsz", "960", "--threshold", "auto", "--iou", "0.7", "--agnostic-nms", "--match-iou", "0.5", "--max-det", "1000", "--output", str(application)], ROOT / "logs" / f"{name}-application.log")

    atomic(evidence / "manifest.json", {
        "experiment_id": name,
        "family": "post_selection_control",
        "host": "A100",
        "seed": 42,
        "config": config,
        "status": "COMPLETE",
        "completed_at": now(),
        "weights": str(weights),
        "weights_sha256": digest(weights),
        "detection_output": str(detection),
        "application_output": str(application),
    })


def main() -> None:
    state = {"status": "RUNNING", "started_at": now(), "total": len(CONTROLS), "complete": 0, "failed": 0, "tasks": {}}
    atomic(STATE, state)
    for config, name in CONTROLS:
        manifest = ROOT / "evidence" / name / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("status") == "COMPLETE":
            state["complete"] += 1
            state["tasks"][name] = {"status": "COMPLETE", "resumed": True}
            atomic(STATE, state)
            continue
        state["current"] = name
        state["tasks"][name] = {"status": "RUNNING", "started_at": now()}
        atomic(STATE, state)
        started = time.monotonic()
        try:
            execute(config, name)
        except Exception as exc:
            state["failed"] += 1
            state["tasks"][name] = {"status": "FAILED", "error": repr(exc), "elapsed_seconds": round(time.monotonic() - started, 1)}
        else:
            state["complete"] += 1
            state["tasks"][name] = {"status": "COMPLETE", "elapsed_seconds": round(time.monotonic() - started, 1)}
        atomic(STATE, state)
    state.pop("current", None)
    state["finished_at"] = now()
    state["status"] = "COMPLETE" if state["failed"] == 0 else "COMPLETE_WITH_FAILURES"
    atomic(STATE, state)
    if state["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
