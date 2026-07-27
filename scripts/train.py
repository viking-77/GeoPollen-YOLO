#!/usr/bin/env python3
"""Run one reproducible Ultralytics training experiment from a YAML config."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--name")
    parser.add_argument("--device")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve(project: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (project / path).resolve())


def remap_state_dict(
    source_state: dict[str, Any],
    target_state: dict[str, Any],
    rules: list[dict[str, str]],
) -> dict[str, Any]:
    """Map compatible pretrained tensors between renamed or shifted model branches."""
    remapped: dict[str, Any] = {}
    for rule in rules:
        source_prefix = rule["source"]
        target_prefix = rule["target"]
        for source_key, source_value in source_state.items():
            if not source_key.startswith(source_prefix):
                continue
            target_key = target_prefix + source_key[len(source_prefix) :]
            target_value = target_state.get(target_key)
            if target_value is not None and target_value.shape == source_value.shape:
                remapped[target_key] = source_value
    return remapped


def load_remapped_pretrained(
    model: Any,
    pretrained: str,
    rules: list[dict[str, str]],
    yolo_cls: Any,
) -> int:
    """Load only shape-compatible tensors selected by explicit prefix mapping rules."""
    source_model = yolo_cls(pretrained).model
    source_state = source_model.state_dict()
    target_state = model.model.state_dict()
    remapped = remap_state_dict(source_state, target_state, rules)
    model.model.load_state_dict(remapped, strict=False)
    print(f"Scale-aware remap transferred {len(remapped)} tensors from {len(rules)} rules")
    return len(remapped)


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
        pretrained = resolve(project, pretrained)
        model.load(pretrained)
        remap_rules = config.get("pretrained_remap", [])
        if remap_rules:
            transferred = load_remapped_pretrained(model, pretrained, remap_rules, YOLO)
            expected = config.get("pretrained_remap_expected")
            if expected is not None and transferred != int(expected):
                raise RuntimeError(
                    f"Expected {expected} remapped tensors, transferred {transferred}. "
                    "Refusing to train with a silently changed initialization."
                )
    if args.dry_run:
        model.model.info(imgsz=train_args.get("imgsz", 640))
        return
    model.train(**train_args)


if __name__ == "__main__":
    main()
