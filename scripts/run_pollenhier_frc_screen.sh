#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

config=configs/experiments/followup-p3p4-frc-fold0.yaml
seed=42
experiment=research-p3p4-frc-seed${seed}
weights=runs/train/${experiment}/weights/best.pt
log=reports/${experiment}.log

if [[ ! -s "$weights" ]] || ! grep -q "Results saved" "$log" 2>/dev/null; then
    PYTHONUNBUFFERED=1 python scripts/train.py \
        --config "$config" --seed "$seed" --name "$experiment" \
        > "$log" 2>&1
fi
[[ -s "$weights" ]] || { echo "Missing ${weights}" >&2; exit 1; }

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

python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
python scripts/compare_final.py \
    --baseline followup-p3p4-remap-hier-fold0 \
    --final research-p3p4-frc \
    --output reports/pollenhier-frc-screening
echo "FRC seed-42 screening complete"
