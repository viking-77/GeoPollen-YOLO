#!/usr/bin/env python3
"""Create deterministic, balanced five-fold splits for the pollen dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import yaml


NAMES = ["fertile", "typical", "stain", "circle"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--trials", type=int, default=30000)
    return parser.parse_args()


def load_records(project: Path) -> list[dict[str, object]]:
    images = project / "dataset" / "images"
    labels = project / "dataset" / "labels"
    records = []
    for image_path in sorted(
        path for path in images.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ):
        counts = np.zeros(len(NAMES), dtype=np.int64)
        for line in (labels / f"{image_path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
        with Image.open(image_path) as image:
            resolution = f"{image.width}x{image.height}"
        records.append(
            {
                "path": image_path.resolve(),
                "counts": counts,
                "presence": (counts > 0).astype(np.int64),
                "total": int(counts.sum()),
                "resolution": resolution,
            }
        )
    return records


def assignment_score(folds: list[np.ndarray], records: list[dict[str, object]]) -> float:
    k = len(folds)
    class_matrix = np.stack([record["counts"] for record in records])
    presence_matrix = np.stack([record["presence"] for record in records])
    totals = np.array([record["total"] for record in records], dtype=np.float64)
    resolutions = sorted({str(record["resolution"]) for record in records})

    def relative_mse(values: np.ndarray, target: np.ndarray) -> float:
        return float(np.mean(np.square((values - target) / np.maximum(target, 1.0))))

    class_by_fold = np.stack([class_matrix[fold].sum(axis=0) for fold in folds])
    presence_by_fold = np.stack([presence_matrix[fold].sum(axis=0) for fold in folds])
    total_by_fold = np.array([totals[fold].sum() for fold in folds])
    score = 3.0 * relative_mse(class_by_fold, class_matrix.sum(axis=0) / k)
    score += 1.5 * relative_mse(presence_by_fold, presence_matrix.sum(axis=0) / k)
    score += relative_mse(total_by_fold, np.array([totals.sum() / k]))

    for resolution in resolutions:
        indicators = np.array([record["resolution"] == resolution for record in records], dtype=np.int64)
        values = np.array([indicators[fold].sum() for fold in folds])
        score += 2.0 * relative_mse(values, np.array([indicators.sum() / k]))
    return score


def find_best_folds(records: list[dict[str, object]], k: int, seed: int, trials: int) -> tuple[list[np.ndarray], float]:
    if len(records) % k:
        raise ValueError(f"{len(records)} images cannot be divided equally into {k} folds")
    rng = np.random.default_rng(seed)
    fold_size = len(records) // k
    best_folds: list[np.ndarray] | None = None
    best_score = float("inf")
    for _ in range(trials):
        permutation = rng.permutation(len(records))
        folds = [np.sort(permutation[i * fold_size : (i + 1) * fold_size]) for i in range(k)]
        score = assignment_score(folds, records)
        if score < best_score:
            best_folds, best_score = folds, score
    assert best_folds is not None
    return best_folds, best_score


def main() -> None:
    args = parse_args()
    project = args.project.resolve()
    records = load_records(project)
    folds, score = find_best_folds(records, args.folds, args.seed, args.trials)
    split_root = project / "splits"
    config_root = project / "configs" / "data"
    split_root.mkdir(parents=True, exist_ok=True)
    config_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "seed": args.seed,
        "trials": args.trials,
        "balance_score": score,
        "folds": {},
    }
    all_indices = set(range(len(records)))

    for fold_id, val_indices_array in enumerate(folds):
        val_indices = set(map(int, val_indices_array))
        train_indices = sorted(all_indices - val_indices)
        val_indices_sorted = sorted(val_indices)
        fold_dir = split_root / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_file = fold_dir / "train.txt"
        val_file = fold_dir / "val.txt"
        train_file.write_text(
            "".join(f"{records[index]['path']}\n" for index in train_indices), encoding="utf-8"
        )
        val_file.write_text(
            "".join(f"{records[index]['path']}\n" for index in val_indices_sorted), encoding="utf-8"
        )

        fold_counts = np.stack([records[index]["counts"] for index in val_indices_sorted]).sum(axis=0)
        resolution_counts = Counter(str(records[index]["resolution"]) for index in val_indices_sorted)
        summary["folds"][str(fold_id)] = {
            "images": len(val_indices_sorted),
            "instances": int(fold_counts.sum()),
            "class_counts": {NAMES[i]: int(fold_counts[i]) for i in range(len(NAMES))},
            "resolution_counts": dict(sorted(resolution_counts.items())),
            "files": [records[index]["path"].name for index in val_indices_sorted],
        }

        data_config = {
            "path": str(project),
            "train": str(train_file.relative_to(project)),
            "val": str(val_file.relative_to(project)),
            "names": {index: name for index, name in enumerate(NAMES)},
        }
        (config_root / f"pollen-fold{fold_id}.yaml").write_text(
            yaml.safe_dump(data_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    (project / "reports" / "split-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
