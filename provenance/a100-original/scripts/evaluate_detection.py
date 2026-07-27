#!/usr/bin/env python3
"""Export reproducible overall and per-class validation metrics to JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def scalar(value: Any) -> float:
    return float(np.asarray(value).item())


def class_metric(values: Any, class_id: int) -> float:
    """Return zero when a validation run has no predictions for any class."""
    array = np.asarray(values)
    return float(array[class_id]) if class_id < array.size else 0.0


def main() -> None:
    args = parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".config" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_gradients, get_num_params

    weights = resolve(args.weights)
    data = resolve(args.data)
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        max_det=args.max_det,
        plots=False,
        save_json=False,
        verbose=False,
        project=str(PROJECT_ROOT / "runs" / "val"),
        name=f"{weights.parent.parent.name}-{args.split}",
        exist_ok=True,
    )

    names = metrics.names
    per_class = {}
    for class_id in range(len(names)):
        per_class[str(names[class_id])] = {
            "class_id": class_id,
            "precision": class_metric(metrics.box.p, class_id),
            "recall": class_metric(metrics.box.r, class_id),
            "map50": class_metric(metrics.box.ap50, class_id),
            "map50_95": class_metric(metrics.box.maps, class_id),
        }

    layers = len(list(model.model.modules()))
    parameters = get_num_params(model.model)
    gradients = get_num_gradients(model.model)
    gflops = get_flops(model.model, imgsz=args.imgsz)
    output = {
        "weights": str(weights),
        "data": str(data),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "max_det": args.max_det,
        "complexity": {
            "layers": int(layers),
            "parameters": int(parameters),
            "gradients": int(gradients),
            "gflops_at_imgsz": scalar(gflops),
        },
        "overall": {
            "precision": scalar(metrics.box.mp),
            "recall": scalar(metrics.box.mr),
            "map50": scalar(metrics.box.map50),
            "map75": scalar(metrics.box.map75),
            "map50_95": scalar(metrics.box.map),
        },
        "per_class": per_class,
        "speed_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
    }
    destination = resolve(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
