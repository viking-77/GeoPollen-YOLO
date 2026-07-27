#!/usr/bin/env python3
"""Fail-closed preflight for the Fig. 9 P3-only optimization queue."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
MAIN_ROOT = Path("/home/a100/mystudy/pollen_insight_a100_final")
CONTRACT_PATH = ROOT / "state" / "fig9_p3only_contract.json"
REPORT_PATH = ROOT / "state" / "fig9_p3only_preflight.json"
DRY_RUN_LOG = ROOT / "logs" / "fig9-p3only-dry-run.log"
EXPECTED_PYTHON = Path("/home/a100/mystudy/enyolov13/.conda/envs/enyolov13/bin/python")
EXPECTED_SOURCE = ROOT / "yolov13-main" / "ultralytics" / "__init__.py"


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


def check_equal(actual: object, expected: object, message: str) -> None:
    if actual != expected:
        raise RuntimeError(f"{message}: {actual!r} != {expected!r}")


def main() -> None:
    started = datetime.now().astimezone().isoformat()
    check_equal(Path(sys.executable).resolve(), EXPECTED_PYTHON.resolve(), "wrong Python environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    check_equal(torch.cuda.get_device_name(0), "NVIDIA A100 80GB PCIe", "wrong GPU")
    if not CONTRACT_PATH.is_file():
        raise FileNotFoundError(CONTRACT_PATH)

    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.modules import DPD, SMDG

    check_equal(Path(ultralytics.__file__).resolve(), EXPECTED_SOURCE.resolve(), "wrong Ultralytics source tree")
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    frozen = contract["frozen_inputs"]
    check_equal(
        sha256(ROOT / "splits" / "fold_0" / "train.txt"),
        frozen["train_split_sha256"],
        "training split changed",
    )
    check_equal(
        sha256(ROOT / "splits" / "fold_0" / "val.txt"),
        frozen["val_split_sha256"],
        "validation split changed",
    )
    check_equal(
        sha256(ROOT / "artifacts" / "pretrained" / "yolov13n.pt"),
        frozen["pretrained_sha256"],
        "pretrained checkpoint changed",
    )
    check_equal(
        (ROOT / "dataset").resolve(),
        (MAIN_ROOT / "dataset").resolve(),
        "control project is not using the GeoPollen dataset",
    )
    fixed = contract["fixed_factors"]
    experiments = contract["formal_training_queue"]
    expected_heads = {
        "cfh-aux": "CFHDetect",
        "conditional": "ConditionalHierarchyDetect",
        "conditional-aux": "ConditionalHierarchyAuxDetect",
        "fad-ema": "FertilityAuxDetect",
        "fad-ema-lite": "FertilityAuxDetect",
        "dpd-hier": "Detect",
        "smdg-hier": "Detect",
        "frc": "Detect",
        "nwd": "Detect",
    }
    checks = {}
    for strategy, record in experiments.items():
        experiment_path = ROOT / record["experiment"]
        experiment = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
        check_equal(experiment["train"], {**fixed, "name": record["run_name"]}, f"train contract mismatch: {strategy}")
        run_dir = ROOT / "runs" / "train" / record["run_name"]
        if run_dir.exists():
            raise FileExistsError(f"formal run directory already exists: {run_dir}")

        model_path = ROOT / record["model"]
        yolo = YOLO(str(model_path))
        head = yolo.model.model[-1]
        check_equal(type(head).__name__, expected_heads[strategy], f"wrong head: {strategy}")
        check_equal(int(head.nl), 1, f"not P3-only: {strategy}")
        check_equal([float(value) for value in head.stride.tolist()], [8.0], f"wrong stride: {strategy}")
        modules = list(yolo.model.modules())
        if strategy == "dpd-hier":
            check_equal(sum(isinstance(module, DPD) for module in modules), 2, "wrong DPD count")
        if strategy == "smdg-hier":
            check_equal(sum(isinstance(module, SMDG) for module in modules), 1, "wrong SMDG count")
        checks[strategy] = {
            "experiment_sha256": sha256(experiment_path),
            "model_sha256": sha256(model_path),
            "head": type(head).__name__,
            "levels": int(head.nl),
            "stride": [float(value) for value in head.stride.tolist()],
            "parameters": sum(parameter.numel() for parameter in yolo.model.parameters()),
        }

    for label, reference in contract["existing_valid_references"].items():
        if not Path(reference).is_file():
            raise FileNotFoundError(f"missing valid reference {label}: {reference}")

    source_files = [
        ROOT / "yolov13-main" / "ultralytics" / "nn" / "modules" / "head.py",
        ROOT / "yolov13-main" / "ultralytics" / "nn" / "modules" / "conv.py",
        ROOT / "yolov13-main" / "ultralytics" / "nn" / "tasks.py",
        ROOT / "yolov13-main" / "ultralytics" / "utils" / "loss.py",
        ROOT / "yolov13-main" / "ultralytics" / "engine" / "trainer.py",
        ROOT / "scripts" / "train.py",
        ROOT / "scripts" / "prepare_fig9_p3only_optimizations.py",
        ROOT / "scripts" / "preflight_fig9_p3only_optimizations.py",
        ROOT / "scripts" / "run_fig9_p3only_optimizations_seed3407.py",
    ]
    source_hashes = {str(path): sha256(path) for path in source_files}

    DRY_RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DRY_RUN_LOG.open("w", encoding="utf-8") as log:
        for strategy, record in experiments.items():
            command = [
                sys.executable,
                "scripts/train.py",
                "--config",
                record["experiment"],
                "--dry-run",
            ]
            log.write(f"\n[{strategy}] {' '.join(command)}\n")
            log.flush()
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, env=os.environ.copy())

    report = {
        "schema": "fig9-p3only-preflight-v1",
        "status": "READY",
        "started_at": started,
        "finished_at": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "python_version": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "ultralytics": getattr(ultralytics, "__version__", "unknown"),
        "ultralytics_file": ultralytics.__file__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "contract_sha256": sha256(CONTRACT_PATH),
        "source_hashes": source_hashes,
        "experiments": checks,
        "dry_run_log": str(DRY_RUN_LOG),
    }
    atomic_json(REPORT_PATH, report)
    print(json.dumps({"status": "READY", "report": str(REPORT_PATH), "experiments": len(checks)}, indent=2))


if __name__ == "__main__":
    main()
