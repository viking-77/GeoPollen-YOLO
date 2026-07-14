#!/usr/bin/env bash
set -eo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 CONFIG EXPERIMENT_PREFIX IMGSZ" >&2
    exit 2
fi

config=$1
prefix=$2
imgsz=$3
seeds=(42 3407 20260714)

cd "$(dirname "$0")/.."
source scripts/activate.sh

for seed in "${seeds[@]}"; do
    experiment="${prefix}-seed${seed}"
    log="reports/${experiment}.log"
    weights="runs/train/${experiment}/weights/best.pt"
    if [[ ! -s "$weights" ]] || ! grep -q "Results saved" "$log" 2>/dev/null; then
        echo "Training $experiment"
        PYTHONUNBUFFERED=1 python scripts/train.py \
            --config "$config" \
            --seed "$seed" \
            --name "$experiment" \
            > "$log" 2>&1
    else
        echo "Training already complete: $experiment"
    fi
    [[ -s "$weights" ]] || { echo "Missing $weights" >&2; exit 1; }

    python scripts/evaluate_detection.py \
        --weights "$weights" \
        --data configs/data/pollen-fold0.yaml \
        --imgsz "$imgsz" \
        --batch 16 \
        --max-det 1000 \
        --output "reports/detection/${experiment}.json" \
        > "reports/${experiment}-detection-eval.log" 2>&1
    python scripts/evaluate_application.py \
        --weights "$weights" \
        --data configs/data/pollen-fold0.yaml \
        --imgsz "$imgsz" \
        --threshold auto \
        --iou 0.7 \
        --match-iou 0.5 \
        --max-det 1000 \
        --output "reports/application/${experiment}" \
        > "reports/${experiment}-application-eval.log" 2>&1
done

python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
