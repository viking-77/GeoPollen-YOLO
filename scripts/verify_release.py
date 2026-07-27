#!/usr/bin/env python3
"""Verify the frozen release checkpoint without modifying it."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "artifacts/models/geopollen-yolo-p3-fad-seed3407.pt"
EXPECTED_SHA256 = "b3b7b5cf5af851fbd233350f9d2985cb033c2537a55c1d4cf710065daa1fb995"
EXPECTED_FUSED_PARAMETERS = 1_487_257


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    observed = sha256(WEIGHTS)
    if observed != EXPECTED_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: expected {EXPECTED_SHA256}, got {observed}")

    wrapper = YOLO(str(WEIGHTS))
    model = wrapper.model
    if type(model.model[-1]).__name__ != "Detect":
        raise RuntimeError("Release checkpoint still contains the training-only FAD head")
    if model.stride.tolist() != [8.0]:
        raise RuntimeError(f"Expected P3-only stride [8.0], got {model.stride.tolist()}")
    if tuple(model.names.values()) != ("fertile", "typical", "stain", "circle"):
        raise RuntimeError(f"Unexpected class mapping: {model.names}")

    model.fuse(verbose=False)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != EXPECTED_FUSED_PARAMETERS:
        raise RuntimeError(
            f"Expected {EXPECTED_FUSED_PARAMETERS} fused parameters, got {parameters}"
        )
    print(f"Release checkpoint verified: {observed}")
    print(f"Architecture: P3-only Detect; fused parameters: {parameters}")


if __name__ == "__main__":
    main()
