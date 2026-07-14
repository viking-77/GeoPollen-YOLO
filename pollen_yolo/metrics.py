"""Application-level detection and counting metrics for rice pollen."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Return the pairwise IoU matrix for two xyxy box arrays."""
    boxes1 = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    boxes2 = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    if not len(boxes1) or not len(boxes2):
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float64)
    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_wh = np.clip(bottom_right - top_left, 0.0, None)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0.0, None) * np.clip(
        boxes1[:, 3] - boxes1[:, 1], 0.0, None
    )
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0.0, None) * np.clip(
        boxes2[:, 3] - boxes2[:, 1], 0.0, None
    )
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / np.maximum(union, np.finfo(np.float64).eps)


def greedy_class_matches(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Greedily match same-class predictions and targets in descending IoU order."""
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)
    pred_classes = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
    if not len(gt_boxes) or not len(pred_boxes):
        return []

    ious = box_iou(gt_boxes, pred_boxes)
    valid = (ious >= iou_threshold) & (gt_classes[:, None] == pred_classes[None, :])
    gt_indices, pred_indices = np.nonzero(valid)
    if not len(gt_indices):
        return []
    order = np.argsort(ious[gt_indices, pred_indices])[::-1]
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for index in order:
        gt_index = int(gt_indices[index])
        pred_index = int(pred_indices[index])
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index, float(ious[gt_index, pred_index])))
    return matches


def detection_confusion(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    class_count: int,
    iou_threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Return per-class TP, FP and FN after same-class IoU matching."""
    matches = greedy_class_matches(gt_boxes, gt_classes, pred_boxes, pred_classes, iou_threshold)
    matched_gt = {match[0] for match in matches}
    matched_pred = {match[1] for match in matches}
    tp = np.zeros(class_count, dtype=np.int64)
    fp = np.zeros(class_count, dtype=np.int64)
    fn = np.zeros(class_count, dtype=np.int64)
    for gt_index, _, _ in matches:
        tp[int(gt_classes[gt_index])] += 1
    for index, class_id in enumerate(gt_classes):
        if index not in matched_gt:
            fn[int(class_id)] += 1
    for index, class_id in enumerate(pred_classes):
        if index not in matched_pred:
            fp[int(class_id)] += 1
    return {"tp": tp, "fp": fp, "fn": fn}


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def summarize_detection(confusion: dict[str, np.ndarray], names: Sequence[str]) -> dict[str, object]:
    tp = confusion["tp"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    per_class: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(names):
        precision = safe_divide(float(tp[index]), float(tp[index] + fp[index]))
        recall = safe_divide(float(tp[index]), float(tp[index] + fn[index]))
        per_class[name] = {
            "tp": int(tp[index]),
            "fp": int(fp[index]),
            "fn": int(fn[index]),
            "precision": precision,
            "recall": recall,
            "f1": safe_divide(2 * precision * recall, precision + recall),
        }
    total_tp, total_fp, total_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    micro_precision = safe_divide(total_tp, total_tp + total_fp)
    micro_recall = safe_divide(total_tp, total_tp + total_fn)
    return {
        "per_class": per_class,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": safe_divide(2 * micro_precision * micro_recall, micro_precision + micro_recall),
        "macro_f1": float(np.mean([entry["f1"] for entry in per_class.values()])),
    }


def regression_metrics(reference: Sequence[float], prediction: Sequence[float]) -> dict[str, float | None]:
    reference_array = np.asarray(reference, dtype=np.float64)
    prediction_array = np.asarray(prediction, dtype=np.float64)
    errors = prediction_array - reference_array
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    denominator = float(np.sum(np.abs(reference_array)))
    normalized_mae_percent = 100.0 * float(np.sum(np.abs(errors))) / denominator if denominator else None
    centered = reference_array - reference_array.mean()
    total_variation = float(np.sum(np.square(centered)))
    r2 = 1.0 - float(np.sum(np.square(errors))) / total_variation if total_variation else None
    if len(reference_array) > 1 and np.std(reference_array) > 0 and np.std(prediction_array) > 0:
        correlation = float(np.corrcoef(reference_array, prediction_array)[0, 1])
    else:
        correlation = None
    return {
        "mae": mae,
        "rmse": rmse,
        "bias": float(np.mean(errors)),
        "normalized_mae_percent": normalized_mae_percent,
        "r2": r2,
        "pearson_r": correlation,
    }


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None

