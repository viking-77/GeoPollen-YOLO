#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."
source scripts/activate.sh

screening_pid="$(<runs/pollenhier-screening.pid)"
while kill -0 "$screening_pid" 2>/dev/null; do
    state="$(ps -p "$screening_pid" -o stat= 2>/dev/null || true)"
    [[ "$state" == Z* ]] && break
    sleep 30
done

experiment=research-p3p4-cfh-aux-seed42
weights="runs/train/${experiment}/weights/best.pt"
PYTHONUNBUFFERED=1 python scripts/train.py \
    --config configs/experiments/research-p3p4-cfh-aux-fold0.yaml \
    --seed 42 --name "$experiment" \
    > "reports/${experiment}.log" 2>&1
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

python scripts/compare_pollenhier_screening.py \
    --candidates \
        research-p3p4-cfh-seed42 \
        research-p3p4-cfh-aux-seed42 \
        research-p3p4-dpd-hier-seed42 \
        research-p3p4-smdg-hier-seed42 \
    --output reports/pollenhier-screening-comparison
echo "CFH explicit-supervision follow-up complete"
