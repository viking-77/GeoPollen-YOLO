#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

config=configs/experiments/followup-p3p4-fad-fold0.yaml
for seed in 42 3407 20260714; do
    experiment="research-p3p4-fad-seed${seed}"
    training_weights="runs/train/${experiment}/weights/best.pt"
    clean_weights="runs/train/${experiment}/weights/best-clean.pt"
    log="reports/${experiment}.log"

    if [[ ! -s "$training_weights" ]] || ! grep -q "Results saved" "$log" 2>/dev/null; then
        PYTHONUNBUFFERED=1 python scripts/train.py \
            --config "$config" --seed "$seed" --name "$experiment" \
            > "$log" 2>&1
    fi
    [[ -s "$training_weights" ]] || { echo "Missing ${training_weights}" >&2; exit 1; }

    python scripts/strip_fertility_aux.py \
        --weights "$training_weights" \
        --clean-model configs/models/yolov13n-p3p4-hier.yaml \
        --output "$clean_weights" \
        > "reports/${experiment}-strip.log" 2>&1

    python scripts/evaluate_detection.py \
        --weights "$clean_weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --batch 16 --max-det 1000 \
        --output "reports/detection/${experiment}.json" \
        > "reports/${experiment}-detection-eval.log" 2>&1

    python scripts/evaluate_application.py \
        --weights "$clean_weights" --data configs/data/pollen-fold0.yaml \
        --imgsz 960 --threshold auto --iou 0.7 --agnostic-nms \
        --match-iou 0.5 --max-det 1000 \
        --output "reports/application/${experiment}" \
        > "reports/${experiment}-application-eval.log" 2>&1
done

python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
python scripts/compare_final.py \
    --baseline followup-p3p4-remap-hier-fold0 \
    --final research-p3p4-fad \
    --output reports/pollenhier-fad-three-seed-comparison
echo "FAD three-seed replication complete"
