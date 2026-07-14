#!/usr/bin/env python3
"""Exercise the real packaged model through the Flask prediction endpoint."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    manifest = resolve(args.manifest)
    image = resolve(args.image)
    os.environ["POLLEN_MODEL_MANIFEST"] = str(manifest)

    from backend.app import create_app

    cache_dir = PROJECT_ROOT / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as directory:
        app = create_app(base_dir=Path(directory))
        app.testing = True
        client = app.test_client()
        health = client.get("/health")
        if health.status_code != 200:
            raise SystemExit(f"Health endpoint failed: {health.status_code} {health.get_data(as_text=True)}")
        with image.open("rb") as stream:
            response = client.post(
                "/predict",
                data={"file": (io.BytesIO(stream.read()), image.name)},
                content_type="multipart/form-data",
            )
        if response.status_code != 200:
            raise SystemExit(f"Prediction endpoint failed: {response.status_code} {response.get_data(as_text=True)}")
        payload = response.get_json()
        required = {
            "fertile_count",
            "typical_count",
            "stain_count",
            "circle_count",
            "sterile_total",
            "total_count",
            "fertile_rate",
            "image_uuid",
        }
        missing = required.difference(payload)
        if missing:
            raise SystemExit(f"Prediction response is missing fields: {sorted(missing)}")
        expected_sterile = payload["typical_count"] + payload["stain_count"] + payload["circle_count"]
        if payload["sterile_total"] != expected_sterile:
            raise SystemExit("Sterile total is inconsistent with the three sterile subtypes")
        if payload["total_count"] != payload["fertile_count"] + payload["sterile_total"]:
            raise SystemExit("Total count is inconsistent")
        annotations = client.get("/annotation/list", query_string={"image_uuid": payload["image_uuid"]})
        if annotations.status_code != 200 or len(annotations.get_json()) != payload["total_count"]:
            raise SystemExit("Annotation list count does not match prediction total")

        summary = {
            "health": health.get_json(),
            "image": image.name,
            "counts": {key: payload[key] for key in sorted(required - {"image_uuid"})},
            "annotation_count": len(annotations.get_json()),
            "speed_ms": payload.get("speed_ms", {}),
        }
        text = json.dumps(summary, ensure_ascii=False, indent=2)
        if args.output is not None:
            output = resolve(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
