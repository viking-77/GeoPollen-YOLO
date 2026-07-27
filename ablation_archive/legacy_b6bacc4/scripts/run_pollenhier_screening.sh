#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

run_one() {
    local config=$1
    local experiment=$2
    local log="reports/${experiment}.log"
    local weights="runs/train/${experiment}/weights/best.pt"

    if [[ ! -s "$weights" ]] || ! grep -q "Results saved" "$log" 2>/dev/null; then
        echo "Training ${experiment}"
        PYTHONUNBUFFERED=1 python scripts/train.py \
            --config "$config" --seed 42 --name "$experiment" \
            > "$log" 2>&1
    else
        echo "Training already complete: ${experiment}"
    fi
    [[ -s "$weights" ]] || { echo "Missing ${weights}" >&2; exit 1; }

    echo "Evaluating detection: ${experiment}"
    python scripts/evaluate_detection.py \
        --weights "$weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --batch 16 --max-det 1000 \
        --output "reports/detection/${experiment}.json" \
        > "reports/${experiment}-detection-eval.log" 2>&1

    echo "Evaluating application outcomes: ${experiment}"
    python scripts/evaluate_application.py \
        --weights "$weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --threshold auto --iou 0.7 --agnostic-nms \
        --match-iou 0.5 --max-det 1000 \
        --output "reports/application/${experiment}" \
        > "reports/${experiment}-application-eval.log" 2>&1
}

run_one configs/experiments/followup-p3p4-remap-cfh-fold0.yaml research-p3p4-cfh-seed42
run_one configs/experiments/followup-p3p4-dpd-hier-fold0.yaml research-p3p4-dpd-hier-seed42
run_one configs/experiments/followup-p3p4-smdg-hier-fold0.yaml research-p3p4-smdg-hier-seed42

python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
echo "PollenHier single-module screening complete"
