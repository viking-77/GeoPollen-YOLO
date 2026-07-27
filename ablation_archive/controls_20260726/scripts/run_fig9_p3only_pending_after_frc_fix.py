#!/usr/bin/env python3
"""Resume only the three pending Fig. 9 runs after the audited FRC dtype fix."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
STATE = ROOT / "state" / "fig9_p3only_resume_state.json"
AMENDMENT = ROOT / "state" / "fig9_p3only_source_amendment.json"
LOSS = ROOT / "yolov13-main" / "ultralytics" / "utils" / "loss.py"
EXPECTED_PYTHON = Path("/home/a100/mystudy/enyolov13/.conda/envs/enyolov13/bin/python")
ORIGINAL_LOSS_SHA256 = "30e3fe93bf84f996b81cd8451dee81eebc58502dbe7e00f6eae007a8329f7039"
PATCHED_LOSS_SHA256 = "239012dca05ff9e0d49c0520790856ed49e5329fe8be859cc581810b4f5bf7d5"

TASKS = (
    (
        "frc",
        "configs/experiments/fig9-p3only-frc-seed3407.yaml",
        "fig9-p3only-frc-seed3407-geopollen-retry1",
    ),
    (
        "nwd",
        "configs/experiments/fig9-p3only-nwd-seed3407.yaml",
        "fig9-p3only-nwd-seed3407-geopollen",
    ),
    (
        "smdg-hier",
        "configs/experiments/fig9-p3only-smdg-hier-seed3407.yaml",
        "fig9-p3only-smdg-hier-seed3407-geopollen",
    ),
)


def now() -> str:
    return datetime.now().astimezone().isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    if Path(sys.executable).resolve() != EXPECTED_PYTHON.resolve():
        raise RuntimeError(f"wrong Python environment: {sys.executable}")
    if sha256(LOSS) != PATCHED_LOSS_SHA256:
        raise RuntimeError("the audited FRC dtype patch is not the exact expected source")
    source = LOSS.read_text(encoding="utf-8")
    expected_line = "assigned = (pooled_denominator > 0) & mask_gt[batch_index, :, 0].bool()"
    if source.count(expected_line) != 1:
        raise RuntimeError("the FRC dtype patch is missing or duplicated")

    original_failure = ROOT / "runs" / "train" / "fig9-p3only-frc-seed3407-geopollen"
    if not original_failure.is_dir():
        raise FileNotFoundError(original_failure)
    amendment = {
        "schema": "fig9-p3only-source-amendment-v1",
        "created_at": now(),
        "reason": "FRC failed because mask_gt was float during CUDA bitwise conjunction.",
        "scope": "One dtype cast in fertility_rate_consistency_loss; dormant for all other strategies.",
        "original_loss_sha256": ORIGINAL_LOSS_SHA256,
        "patched_loss_sha256": PATCHED_LOSS_SHA256,
        "patch": "mask_gt[batch_index, :, 0] -> mask_gt[batch_index, :, 0].bool()",
        "failed_run_preserved": str(original_failure),
        "resume_tasks": [task[0] for task in TASKS],
    }
    atomic_json(AMENDMENT, amendment)

    state = {
        "schema": "fig9-p3only-resume-state-v1",
        "status": "RUNNING",
        "started_at": now(),
        "python": sys.executable,
        "loss_sha256": sha256(LOSS),
        "total": len(TASKS),
        "complete": 0,
        "failed": 0,
        "tasks": {},
    }
    atomic_json(STATE, state)
    for strategy, config, run_name in TASKS:
        run_dir = ROOT / "runs" / "train" / run_name
        if run_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
        log_path = ROOT / "logs" / f"{run_name}.log"
        state["current"] = strategy
        state["tasks"][strategy] = {
            "status": "RUNNING",
            "started_at": now(),
            "config": config,
            "run_name": run_name,
            "run_dir": str(run_dir),
            "log": str(log_path),
        }
        atomic_json(STATE, state)
        command = [
            sys.executable,
            "scripts/train.py",
            "--config",
            config,
            "--name",
            run_name,
        ]
        started = time.monotonic()
        print(f"[{now()}] START {strategy}: {' '.join(command)}", flush=True)
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception as exc:
            state["status"] = "FAILED"
            state["failed"] = 1
            state["tasks"][strategy].update(
                {
                    "status": "FAILED",
                    "finished_at": now(),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                    "error": repr(exc),
                }
            )
            state["finished_at"] = now()
            atomic_json(STATE, state)
            raise
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        if not best.is_file() or not last.is_file():
            raise FileNotFoundError(f"training ended without both checkpoints: {run_dir}")
        state["complete"] += 1
        state["tasks"][strategy].update(
            {
                "status": "COMPLETE",
                "finished_at": now(),
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "best": str(best),
                "best_sha256": sha256(best),
                "last": str(last),
                "last_sha256": sha256(last),
            }
        )
        atomic_json(STATE, state)
        print(f"[{now()}] COMPLETE {strategy}", flush=True)

    state.pop("current", None)
    state["status"] = "COMPLETE"
    state["finished_at"] = now()
    atomic_json(STATE, state)
    print(f"[{now()}] RESUME QUEUE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
