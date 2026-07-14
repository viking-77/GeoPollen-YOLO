#!/usr/bin/env python3
"""Benchmark model-only and end-to-end batch-1 latency on a deployment GPU."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Image directory or newline-delimited path list.")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, required=True)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_images(source: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if source.is_dir():
        paths = sorted(path for path in source.iterdir() if path.suffix.lower() in extensions)
    else:
        paths = [Path(line.strip()) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        paths = [path if path.is_absolute() else (source.parent / path).resolve() for path in paths]
    if not paths:
        raise ValueError(f"No images found in {source}")
    return paths


def distribution(samples_ms: list[float]) -> dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    mean = float(values.mean())
    return {
        "mean_ms": mean,
        "median_ms": float(np.median(values)),
        "std_ms": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "p95_ms": float(np.percentile(values, 95)),
        "fps_from_mean": 1000.0 / mean,
    }


def time_cuda(call: Callable[[], object], runs: int) -> list[float]:
    samples = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def time_wall(call: Callable[[], object], runs: int) -> list[float]:
    samples = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def query_nvidia_smi(device_index: int) -> dict[str, str]:
    """Capture deployment-GPU metadata without making the benchmark depend on NVML."""
    fields = "name,driver_version,memory.total,power.limit"
    for executable in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            output = subprocess.check_output(
                [
                    executable,
                    f"--id={device_index}",
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip()
            values = [value.strip() for value in output.split(",")]
            if len(values) == 4:
                return dict(zip(("gpu", "driver", "memory_mib", "power_limit_w"), values, strict=True))
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
    return {}


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this benchmark")
    if args.precision == "fp16" and not args.device.startswith("0") and args.device == "cpu":
        raise SystemExit("FP16 benchmarking requires CUDA")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".config" / "ultralytics"))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    torch.backends.cudnn.benchmark = True

    from ultralytics import YOLO

    weights = resolve(args.weights)
    image_paths = load_images(resolve(args.images))
    half = args.precision == "fp16"
    device_index = int(str(args.device).replace("cuda:", "").split(",")[0])
    detector = YOLO(str(weights))

    # Initialize the predictor once so setup/fusion is excluded from steady-state latency.
    detector.predict(
        source=str(image_paths[0]),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        agnostic_nms=args.agnostic_nms,
        max_det=args.max_det,
        device=args.device,
        half=half,
        verbose=False,
    )
    network = detector.predictor.model
    dtype = torch.float16 if half else torch.float32
    tensor = torch.rand(1, 3, args.imgsz, args.imgsz, device=f"cuda:{device_index}", dtype=dtype)

    @torch.inference_mode()
    def model_call() -> object:
        return network(tensor)
    image_index = 0

    def end_to_end_call() -> object:
        nonlocal image_index
        path = image_paths[image_index % len(image_paths)]
        image_index += 1
        return detector.predict(
            source=str(path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            agnostic_nms=args.agnostic_nms,
            max_det=args.max_det,
            device=args.device,
            half=half,
            verbose=False,
        )

    for _ in range(args.warmup):
        model_call()
    torch.cuda.synchronize()
    for _ in range(min(args.warmup, len(image_paths) * 2)):
        end_to_end_call()
    torch.cuda.synchronize()

    trial_rows = []
    for trial in range(args.trials):
        model_samples = time_cuda(model_call, args.runs)
        end_to_end_samples = time_wall(end_to_end_call, args.runs)
        trial_rows.append(
            {
                "trial": trial + 1,
                "model_only": distribution(model_samples),
                "end_to_end": distribution(end_to_end_samples),
            }
        )

    model_means = [row["model_only"]["mean_ms"] for row in trial_rows]
    end_to_end_means = [row["end_to_end"]["mean_ms"] for row in trial_rows]
    result = {
        "weights": str(weights),
        "images": str(resolve(args.images)),
        "image_count": len(image_paths),
        "imgsz": args.imgsz,
        "batch": 1,
        "precision": args.precision,
        "confidence": args.conf,
        "iou": args.iou,
        "agnostic_nms": args.agnostic_nms,
        "max_det": args.max_det,
        "warmup": args.warmup,
        "runs_per_trial": args.runs,
        "trials": trial_rows,
        "aggregate": {
            "model_only_mean_ms": statistics.mean(model_means),
            "model_only_mean_ms_std_across_trials": statistics.stdev(model_means) if len(model_means) > 1 else 0.0,
            "model_only_fps": 1000.0 / statistics.mean(model_means),
            "end_to_end_mean_ms": statistics.mean(end_to_end_means),
            "end_to_end_mean_ms_std_across_trials": statistics.stdev(end_to_end_means)
            if len(end_to_end_means) > 1
            else 0.0,
            "end_to_end_fps": 1000.0 / statistics.mean(end_to_end_means),
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(device_index),
            "cuda_capability": list(torch.cuda.get_device_capability(device_index)),
            "total_memory_mib": round(torch.cuda.get_device_properties(device_index).total_memory / 2**20),
            "nvidia_smi": query_nvidia_smi(device_index),
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    }
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
