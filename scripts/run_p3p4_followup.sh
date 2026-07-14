#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

run_one() {
    local config=$1
    local experiment=$2
    local log="reports/${experiment}.log"
    echo "Training $experiment"
    PYTHONUNBUFFERED=1 python scripts/train.py --config "$config" > "$log" 2>&1
    local weights="runs/train/${experiment}/weights/best.pt"
    [[ -s "$weights" ]] || { echo "Missing $weights" >&2; exit 1; }
    python scripts/evaluate_detection.py \
        --weights "$weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --batch 16 --max-det 1000 \
        --output "reports/detection/${experiment}.json" \
        > "reports/${experiment}-detection-eval.log" 2>&1
    python scripts/evaluate_application.py \
        --weights "$weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --threshold auto --iou 0.7 --agnostic-nms \
        --match-iou 0.5 --max-det 1000 \
        --output "reports/application/${experiment}" \
        > "reports/${experiment}-application-eval.log" 2>&1
}

run_one configs/experiments/followup-p3p4-remap-fold0.yaml followup-p3p4-remap-fold0-seed42
run_one configs/experiments/followup-p3p4-remap-hier-fold0.yaml followup-p3p4-remap-hier-fold0-seed42
python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
echo "P3/P4 follow-up complete"
