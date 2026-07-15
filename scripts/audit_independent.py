#!/usr/bin/env python3
"""Audit an external image set for labels and exact reference-set leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-images", type=Path, default=Path("dataset/images"))
    parser.add_argument("--candidate", type=Path, default=Path("single_dataset"))
    parser.add_argument("--output", type=Path, default=Path("reports/independent-data-audit.json"))
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def image_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_for(image: Path, candidate_root: Path) -> Path:
    if image.parent.name == "images":
        return image.parent.parent / "labels" / f"{image.stem}.txt"
    return candidate_root / "labels" / f"{image.stem}.txt"


def audit_label(path: Path, class_count: int = 4) -> list[dict[str, object]]:
    """Return format/range errors without exposing blind-set class statistics."""
    errors: list[dict[str, object]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            errors.append({"line": line_number, "reason": "expected_5_fields"})
            continue
        try:
            class_value = float(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError:
            errors.append({"line": line_number, "reason": "non_numeric_value"})
            continue
        if not class_value.is_integer() or not 0 <= int(class_value) < class_count:
            errors.append({"line": line_number, "reason": "class_out_of_range"})
        if not all(math.isfinite(value) for value in coordinates):
            errors.append({"line": line_number, "reason": "non_finite_coordinate"})
        elif not all(0.0 <= value <= 1.0 for value in coordinates):
            errors.append({"line": line_number, "reason": "coordinate_out_of_range"})
        elif coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
            errors.append({"line": line_number, "reason": "non_positive_box_size"})
    return errors


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    reference_root = resolve(args.reference_images)
    candidate_root = resolve(args.candidate)
    references = image_paths(reference_root)
    # Prefer the canonical YOLO layout and ignore legacy files placed directly in
    # the candidate root. This prevents stale uploads from silently entering an audit.
    candidate_images_root = candidate_root / "images"
    candidates = image_paths(candidate_images_root if candidate_images_root.is_dir() else candidate_root)
    reference_by_hash: dict[str, list[Path]] = defaultdict(list)
    for path in references:
        reference_by_hash[sha256(path)].append(path)

    duplicate_rows = []
    missing_labels = []
    invalid_labels = []
    labelled_novel = 0
    dimensions: dict[str, int] = defaultdict(int)
    for path in candidates:
        digest = sha256(path)
        with Image.open(path) as image:
            dimensions[f"{image.width}x{image.height}"] += 1
        reference_matches = reference_by_hash.get(digest, [])
        if reference_matches:
            duplicate_rows.append(
                {
                    "candidate": relative(path),
                    "reference": [relative(reference) for reference in reference_matches],
                    "sha256": digest,
                }
            )
        label = label_for(path, candidate_root)
        if not label.is_file():
            missing_labels.append(relative(path))
        else:
            errors = audit_label(label)
            if errors:
                invalid_labels.append({"label": relative(label), "errors": errors})
            elif not reference_matches:
                labelled_novel += 1

    label_root = candidate_root / "labels"
    candidate_stems = {path.stem for path in candidates}
    orphan_labels = sorted(
        relative(path)
        for path in label_root.glob("*.txt")
        if path.stem.lower() not in {"classes", "class"} and path.stem not in candidate_stems
    ) if label_root.is_dir() else []

    report = {
        "reference_images": relative(reference_root),
        "candidate_root": relative(candidate_root),
        "reference_image_count": len(references),
        "candidate_image_count": len(candidates),
        "candidate_dimensions": dict(sorted(dimensions.items())),
        "exact_cross_set_duplicate_count": len(duplicate_rows),
        "exact_cross_set_duplicates": duplicate_rows,
        "missing_label_count": len(missing_labels),
        "missing_labels": missing_labels,
        "invalid_label_count": len(invalid_labels),
        "invalid_labels": invalid_labels,
        "orphan_label_count": len(orphan_labels),
        "orphan_labels": orphan_labels,
        "novel_labelled_image_count": labelled_novel,
        "eligible_for_labelled_independent_evaluation": (
            len(duplicate_rows) == 0 and not missing_labels and not invalid_labels and not orphan_labels
        ),
        "notes": [
            "Exact duplicates are detected by SHA-256 and must not enter independent metrics.",
            "This audit does not establish biological-material independence or detect near-duplicate fields of view.",
        ],
    }
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
