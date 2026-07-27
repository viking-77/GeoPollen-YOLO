#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

experiments=(
    baseline-yolov13n-fold0-seed42
    ablation-p2p4-fold0-seed42
    ablation-p2p4-remap-fold0-seed42
    ablation-p2p4-remap-hier-fold0-seed42
)

for experiment in "${experiments[@]}"; do
    echo "Re-evaluating $experiment with class-agnostic NMS"
    python scripts/evaluate_application.py \
        --weights "runs/train/${experiment}/weights/best.pt" \
        --data configs/data/pollen-fold0.yaml \
        --imgsz 960 \
        --threshold auto \
        --iou 0.7 \
        --agnostic-nms \
        --match-iou 0.5 \
        --max-det 1000 \
        --output "reports/application/${experiment}" \
        > "reports/${experiment}-application-agnostic-eval.log" 2>&1
done

python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
echo "Class-agnostic application re-evaluation complete"
