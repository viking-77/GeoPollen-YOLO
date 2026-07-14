#!/usr/bin/env python3
"""Run one reproducible Ultralytics training experiment from a YAML config."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--name")
    parser.add_argument("--device")
    return parser.parse_args()


def resolve(project: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (project / path).resolve())


def main() -> None:
    args = parse_args()
    project = Path(__file__).resolve().parents[1]
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project / ".config" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(project / ".cache" / "matplotlib"))
    os.environ.setdefault("TORCH_HOME", str(project / ".cache" / "torch"))
    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from ultralytics import YOLO

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_args = dict(config["train"])
    train_args["data"] = resolve(project, train_args["data"])
    train_args["project"] = resolve(project, train_args.get("project", "runs/train"))
    if args.seed is not None:
        train_args["seed"] = args.seed
    if args.epochs is not None:
        train_args["epochs"] = args.epochs
    if args.name is not None:
        train_args["name"] = args.name
    if args.device is not None:
        train_args["device"] = args.device

    model = YOLO(resolve(project, config["model"]))
    pretrained = config.get("pretrained")
    if pretrained:
        model.load(resolve(project, pretrained))
    model.train(**train_args)


if __name__ == "__main__":
    main()
