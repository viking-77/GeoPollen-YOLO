#!/usr/bin/env python3
"""Evaluate four-class pollen detection and fertile/sterile counting outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pollen_yolo.metrics import detection_confusion, regression_metrics, summarize_detection  # noqa: E402


FOUR_NAMES = ["fertile", "typical", "stain", "circle"]
BINARY_NAMES = ["fertile", "sterile"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--threshold", default="auto", help="A float or 'auto'.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve_from_project(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_image_paths(data_path: Path, split: str) -> list[Path]:
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_path.parent))
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    source = Path(data[split])
    if not source.is_absolute():
        source = root / source
    if source.suffix.lower() == ".txt":
        paths = []
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                image_path = Path(line.strip())
                paths.append(image_path if image_path.is_absolute() else (source.parent / image_path).resolve())
        return paths
    return sorted(path for path in source.iterdir() if path.is_file())


def load_ground_truth(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    with Image.open(image_path) as image:
        width, height = image.size
    boxes: list[list[float]] = []
    classes: list[int] = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        class_id, x, y, box_width, box_height = map(float, line.split())
        boxes.append(
            [
                (x - box_width / 2) * width,
                (y - box_height / 2) * height,
                (x + box_width / 2) * width,
                (y + box_height / 2) * height,
            ]
        )
        classes.append(int(class_id))
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(classes, dtype=np.int64)


def add_confusion(total: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> None:
    for key in ("tp", "fp", "fn"):
        total[key] += current[key]


def evaluate(
    records: list[dict[str, np.ndarray | str]],
    threshold: float,
    match_iou: float,
    include_detection: bool = True,
) -> dict[str, object]:
    four_confusion = {key: np.zeros(4, dtype=np.int64) for key in ("tp", "fp", "fn")}
    binary_confusion = {key: np.zeros(2, dtype=np.int64) for key in ("tp", "fp", "fn")}
    rows: list[dict[str, object]] = []

    for record in records:
        keep = record["pred_conf"] >= threshold
        pred_boxes = record["pred_boxes"][keep]
        pred_classes = record["pred_classes"][keep]
        gt_boxes = record["gt_boxes"]
        gt_classes = record["gt_classes"]

        if include_detection:
            add_confusion(
                four_confusion,
                detection_confusion(gt_boxes, gt_classes, pred_boxes, pred_classes, 4, match_iou),
            )
            binary_gt_classes = np.where(gt_classes == 0, 0, 1)
            binary_pred_classes = np.where(pred_classes == 0, 0, 1)
            add_confusion(
                binary_confusion,
                detection_confusion(gt_boxes, binary_gt_classes, pred_boxes, binary_pred_classes, 2, match_iou),
            )

        gt_counts = np.bincount(gt_classes, minlength=4)
        pred_counts = np.bincount(pred_classes, minlength=4)
        gt_fertile = int(gt_counts[0])
        pred_fertile = int(pred_counts[0])
        gt_sterile = int(gt_counts[1:].sum())
        pred_sterile = int(pred_counts[1:].sum())
        gt_total = gt_fertile + gt_sterile
        pred_total = pred_fertile + pred_sterile
        gt_rate = 100.0 * gt_fertile / gt_total if gt_total else 0.0
        pred_rate = 100.0 * pred_fertile / pred_total if pred_total else 0.0
        row: dict[str, object] = {
            "image": record["image"],
            "gt_fertile": gt_fertile,
            "pred_fertile": pred_fertile,
            "gt_sterile": gt_sterile,
            "pred_sterile": pred_sterile,
            "gt_total": gt_total,
            "pred_total": pred_total,
            "gt_fertility_rate_percent": gt_rate,
            "pred_fertility_rate_percent": pred_rate,
            "fertility_rate_error_pp": pred_rate - gt_rate,
        }
        for class_id, name in enumerate(FOUR_NAMES):
            row[f"gt_{name}"] = int(gt_counts[class_id])
            row[f"pred_{name}"] = int(pred_counts[class_id])
        rows.append(row)

    count_metrics = {
        target: regression_metrics(
            [float(row[f"gt_{target}"]) for row in rows],
            [float(row[f"pred_{target}"]) for row in rows],
        )
        for target in [*FOUR_NAMES, "sterile", "total"]
    }
    rate_metrics = regression_metrics(
        [float(row["gt_fertility_rate_percent"]) for row in rows],
        [float(row["pred_fertility_rate_percent"]) for row in rows],
    )
    summary = {
        "threshold": threshold,
        "image_count": len(rows),
        "count_metrics": count_metrics,
        "fertility_rate_percentage_point_metrics": rate_metrics,
        "rows": rows,
    }
    if include_detection:
        summary["four_class_detection_at_iou"] = summarize_detection(four_confusion, FOUR_NAMES)
        summary["binary_detection_at_iou"] = summarize_detection(binary_confusion, BINARY_NAMES)
    return summary


def threshold_objective(summary: dict[str, object]) -> float:
    rate_mae = float(summary["fertility_rate_percentage_point_metrics"]["mae"])
    fertile_nmae = summary["count_metrics"]["fertile"]["normalized_mae_percent"]
    sterile_nmae = summary["count_metrics"]["sterile"]["normalized_mae_percent"]
    return rate_mae + 0.5 * float(fertile_nmae or 0.0) + 0.5 * float(sterile_nmae or 0.0)


def write_outputs(output: Path, summary: dict[str, object], sweep: list[dict[str, float]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = summary.pop("rows")
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "per-image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]) if rows else ["image"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    if sweep:
        with (output / "threshold-sweep.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sweep[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sweep)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".config" / "ultralytics"))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    from ultralytics import YOLO

    weights = resolve_from_project(args.weights)
    data = resolve_from_project(args.data)
    images = load_image_paths(data, args.split)
    model = YOLO(str(weights))
    predictions = model.predict(
        source=[str(path) for path in images],
        imgsz=args.imgsz,
        conf=0.001,
        iou=args.iou,
        agnostic_nms=args.agnostic_nms,
        max_det=args.max_det,
        device=args.device,
        batch=1,
        stream=False,
        verbose=False,
    )
    records = []
    for image_path, result in zip(images, predictions, strict=True):
        gt_boxes, gt_classes = load_ground_truth(image_path)
        records.append(
            {
                "image": image_path.name,
                "gt_boxes": gt_boxes,
                "gt_classes": gt_classes,
                "pred_boxes": result.boxes.xyxy.cpu().numpy(),
                "pred_classes": result.boxes.cls.cpu().numpy().astype(np.int64),
                "pred_conf": result.boxes.conf.cpu().numpy(),
            }
        )

    sweep: list[dict[str, float]] = []
    if args.threshold == "auto":
        candidates = np.round(np.arange(0.05, 0.901, 0.01), 2)
        best_threshold = None
        best_objective = float("inf")
        for threshold in candidates:
            candidate = evaluate(records, float(threshold), args.match_iou, include_detection=False)
            objective = threshold_objective(candidate)
            sweep.append(
                {
                    "threshold": float(threshold),
                    "objective": objective,
                    "fertility_rate_mae_pp": float(
                        candidate["fertility_rate_percentage_point_metrics"]["mae"]
                    ),
                }
            )
            if objective < best_objective:
                best_threshold, best_objective = float(threshold), objective
        assert best_threshold is not None
        summary = evaluate(records, best_threshold, args.match_iou, include_detection=True)
        summary["threshold_selection_objective"] = best_objective
    else:
        summary = evaluate(records, float(args.threshold), args.match_iou)

    summary["weights"] = str(weights)
    summary["data"] = str(data)
    summary["split"] = args.split
    summary["imgsz"] = args.imgsz
    summary["nms_iou"] = args.iou
    summary["agnostic_nms"] = args.agnostic_nms
    summary["match_iou"] = args.match_iou
    summary["max_det"] = args.max_det
    write_outputs(resolve_from_project(args.output), summary, sweep)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
