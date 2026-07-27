#!/usr/bin/env python3
"""Run the locked Fig. 9 P3-only seed-3407 training queue once, without analysis."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
CONTRACT_PATH = ROOT / "state" / "fig9_p3only_contract.json"
PREFLIGHT_PATH = ROOT / "state" / "fig9_p3only_preflight.json"
STATE_PATH = ROOT / "state" / "fig9_p3only_training_state.json"
EXPECTED_PYTHON = Path("/home/a100/mystudy/enyolov13/.conda/envs/enyolov13/bin/python")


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
    if not CONTRACT_PATH.is_file() or not PREFLIGHT_PATH.is_file():
        raise RuntimeError("prepare and preflight must complete before formal training")
    preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    if preflight.get("status") != "READY":
        raise RuntimeError("preflight status is not READY")
    if preflight.get("contract_sha256") != sha256(CONTRACT_PATH):
        raise RuntimeError("contract changed after preflight")
    for source, expected in preflight.get("source_hashes", {}).items():
        if sha256(Path(source)) != expected:
            raise RuntimeError(f"source changed after preflight: {source}")

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    queue = list(contract["formal_training_queue"].items())
    for strategy, record in queue:
        audit = preflight["experiments"][strategy]
        if sha256(ROOT / record["experiment"]) != audit["experiment_sha256"]:
            raise RuntimeError(f"experiment config changed after preflight: {strategy}")
        if sha256(ROOT / record["model"]) != audit["model_sha256"]:
            raise RuntimeError(f"model config changed after preflight: {strategy}")
    state = {
        "schema": "fig9-p3only-training-state-v1",
        "status": "RUNNING",
        "started_at": now(),
        "python": sys.executable,
        "contract_sha256": sha256(CONTRACT_PATH),
        "preflight_sha256": sha256(PREFLIGHT_PATH),
        "total": len(queue),
        "complete": 0,
        "failed": 0,
        "tasks": {},
    }
    atomic_json(STATE_PATH, state)

    for strategy, record in queue:
        run_name = record["run_name"]
        run_dir = ROOT / "runs" / "train" / run_name
        log_path = ROOT / "logs" / f"{run_name}.log"
        if run_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
        state["current"] = strategy
        state["tasks"][strategy] = {
            "status": "RUNNING",
            "started_at": now(),
            "run_name": run_name,
            "log": str(log_path),
            "run_dir": str(run_dir),
        }
        atomic_json(STATE_PATH, state)
        command = [
            sys.executable,
            "scripts/train.py",
            "--config",
            record["experiment"],
        ]
        started = time.monotonic()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{now()}] START {strategy}: {' '.join(command)}", flush=True)
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception as exc:
            state["failed"] = 1
            state["status"] = "FAILED"
            state["tasks"][strategy].update(
                {
                    "status": "FAILED",
                    "finished_at": now(),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                    "error": repr(exc),
                }
            )
            state["finished_at"] = now()
            atomic_json(STATE_PATH, state)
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
        atomic_json(STATE_PATH, state)
        print(f"[{now()}] COMPLETE {strategy}", flush=True)

    state.pop("current", None)
    state["status"] = "COMPLETE"
    state["finished_at"] = now()
    atomic_json(STATE_PATH, state)
    print(f"[{now()}] QUEUE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
