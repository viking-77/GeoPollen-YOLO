#!/usr/bin/env python3
"""Audit a YOLO detection dataset without modifying it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--names",
        nargs="+",
        default=["fertile", "typical", "stain", "circle"],
    )
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640, 960, 1280])
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": median(values),
        "mean": sum(values) / len(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    image_dir = dataset / "images"
    label_dir = dataset / "labels"
    output = args.output.resolve()

    images = sorted(
        path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    labels = sorted(path for path in label_dir.glob("*.txt") if path.name.lower() != "classes.txt")
    image_by_stem = {path.stem: path for path in images}
    label_by_stem = {path.stem: path for path in labels}

    report: dict[str, object] = {
        "dataset": str(dataset),
        "class_names": args.names,
        "image_count": len(images),
        "label_file_count": len(labels),
        "missing_label_files": sorted(set(image_by_stem) - set(label_by_stem)),
        "orphan_label_files": sorted(set(label_by_stem) - set(image_by_stem)),
        "errors": [],
        "warnings": [],
    }

    class_counts: Counter[int] = Counter()
    per_image_counts: dict[str, dict[str, int]] = {}
    image_sizes: Counter[str] = Counter()
    bbox_width_px: list[float] = []
    bbox_height_px: list[float] = []
    bbox_area_fraction: list[float] = []
    resized_bbox_sizes: dict[int, dict[str, list[float]]] = {
        size: {"width": [], "height": []} for size in args.imgsz
    }
    instances_per_image: list[float] = []
    hashes: dict[str, list[str]] = {}

    for image in images:
        try:
            with Image.open(image) as pil_image:
                width, height = pil_image.size
                pil_image.verify()
        except Exception as exc:  # noqa: BLE001 - report corrupt inputs instead of aborting
            report["errors"].append(f"Unreadable image {image.name}: {exc}")
            continue

        image_sizes[f"{width}x{height}"] += 1
        hashes.setdefault(sha256(image), []).append(image.name)
        label_path = label_by_stem.get(image.stem)
        image_counter: Counter[int] = Counter()

        if label_path is not None:
            for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
                line = raw_line.strip()
                if not line:
                    continue
                fields = line.split()
                if len(fields) != 5:
                    report["errors"].append(
                        f"{label_path.name}:{line_number}: expected 5 fields, found {len(fields)}"
                    )
                    continue
                try:
                    class_id_float, x, y, box_width, box_height = map(float, fields)
                except ValueError:
                    report["errors"].append(f"{label_path.name}:{line_number}: non-numeric value")
                    continue
                class_id = int(class_id_float)
                if not math.isclose(class_id_float, class_id):
                    report["errors"].append(f"{label_path.name}:{line_number}: non-integer class id")
                    continue
                if class_id < 0 or class_id >= len(args.names):
                    report["errors"].append(
                        f"{label_path.name}:{line_number}: class id {class_id} outside valid range"
                    )
                    continue
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < box_width <= 1 and 0 < box_height <= 1):
                    report["errors"].append(
                        f"{label_path.name}:{line_number}: invalid normalized box {fields[1:]}"
                    )
                    continue
                if x - box_width / 2 < -1e-6 or x + box_width / 2 > 1 + 1e-6:
                    report["warnings"].append(f"{label_path.name}:{line_number}: box crosses horizontal boundary")
                if y - box_height / 2 < -1e-6 or y + box_height / 2 > 1 + 1e-6:
                    report["warnings"].append(f"{label_path.name}:{line_number}: box crosses vertical boundary")

                class_counts[class_id] += 1
                image_counter[class_id] += 1
                bbox_width_px.append(box_width * width)
                bbox_height_px.append(box_height * height)
                bbox_area_fraction.append(box_width * box_height)
                for size in args.imgsz:
                    gain = size / max(width, height)
                    resized_bbox_sizes[size]["width"].append(box_width * width * gain)
                    resized_bbox_sizes[size]["height"].append(box_height * height * gain)

        per_image_counts[image.name] = {
            args.names[class_id]: image_counter[class_id] for class_id in range(len(args.names))
        }
        instances_per_image.append(float(sum(image_counter.values())))

    duplicates = [names for names in hashes.values() if len(names) > 1]
    report.update(
        {
            "total_instances": sum(class_counts.values()),
            "class_counts": {
                args.names[class_id]: class_counts[class_id] for class_id in range(len(args.names))
            },
            "image_sizes": dict(sorted(image_sizes.items())),
            "instances_per_image": describe(instances_per_image),
            "bbox_width_pixels": describe(bbox_width_px),
            "bbox_height_pixels": describe(bbox_height_px),
            "bbox_area_fraction": describe(bbox_area_fraction),
            "resized_bbox_pixels": {
                str(size): {
                    "width": describe(values["width"]),
                    "height": describe(values["height"]),
                }
                for size, values in resized_bbox_sizes.items()
            },
            "exact_duplicate_image_groups": duplicates,
            "per_image_counts": per_image_counts,
        }
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {key: value for key, value in report.items() if key != "per_image_counts"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if report["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
