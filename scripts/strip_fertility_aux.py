#!/usr/bin/env python3
"""Migrate a training-only FertilityAuxDetect checkpoint into the clean deployment architecture."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--clean-model",
        type=Path,
        default=Path("configs/models/yolov13n-p3-only-hier.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT / path).resolve()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".config" / "ultralytics"))
    from ultralytics import YOLO

    source = YOLO(str(resolve(args.weights)))
    clean = YOLO(str(resolve(args.clean_model)))
    source_state = source.model.state_dict()
    target_state = clean.model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and target_state[key].shape == value.shape and ".aux_cv3." not in key
    }
    incompatibility = clean.model.load_state_dict(compatible, strict=False)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise SystemExit(
            f"Clean migration mismatch: missing={incompatibility.missing_keys}, "
            f"unexpected={incompatibility.unexpected_keys}"
        )
    clean.model.names = source.model.names
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    clean.save(str(output))

    reloaded = YOLO(str(output))
    if hasattr(reloaded.model.model[-1], "aux_cv3"):
        raise SystemExit("Auxiliary branch remained in the stripped deployment checkpoint")
    clean_parameters = sum(parameter.numel() for parameter in reloaded.model.parameters())
    print(f"Transferred {len(compatible)}/{len(target_state)} tensors")
    print(f"Saved clean checkpoint to {output} with {clean_parameters:,} parameters")


if __name__ == "__main__":
    main()
