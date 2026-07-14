#!/usr/bin/env bash
set -eo pipefail

cd /home/a100/mystudy/enyolov13
source scripts/activate.sh

wait_for_pid_file() {
    local pid_file=$1
    [[ -f "$pid_file" ]] || return 0
    local pid
    pid="$(<"$pid_file")"
    while kill -0 "$pid" 2>/dev/null; do
        local state
        state="$(ps -p "$pid" -o stat= 2>/dev/null || true)"
        [[ "$state" == Z* ]] && break
        sleep 30
    done
}

require_weights() {
    local experiment=$1
    local weights="runs/train/${experiment}/weights/best.pt"
    if [[ ! -s "$weights" ]]; then
        echo "Missing weights after training: $weights" >&2
        exit 1
    fi
}

train_if_needed() {
    local config=$1
    local experiment=$2
    local log="reports/${experiment}.log"
    if [[ -s "runs/train/${experiment}/weights/best.pt" ]] && grep -q "Results saved" "$log" 2>/dev/null; then
        echo "Training already complete: $experiment"
        return 0
    fi
    echo "Starting training: $experiment"
    PYTHONUNBUFFERED=1 python scripts/train.py --config "$config" > "$log" 2>&1
    require_weights "$experiment"
}

evaluate_experiment() {
    local experiment=$1
    local imgsz=$2
    local weights="runs/train/${experiment}/weights/best.pt"
    require_weights "$experiment"
    echo "Evaluating detection: $experiment"
    python scripts/evaluate_detection.py \
        --weights "$weights" \
        --data configs/data/pollen-fold0.yaml \
        --imgsz "$imgsz" \
        --batch 16 \
        --max-det 1000 \
        --output "reports/detection/${experiment}.json" \
        > "reports/${experiment}-detection-eval.log" 2>&1
    echo "Evaluating application metrics: $experiment"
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
}

echo "Waiting for current P2/P4 experiment"
wait_for_pid_file runs/ablation-p2p4-fold0-seed42.pid
require_weights ablation-p2p4-fold0-seed42
evaluate_experiment ablation-p2p4-fold0-seed42 960

train_if_needed \
    configs/experiments/ablation-p2p4-remap-fold0.yaml \
    ablation-p2p4-remap-fold0-seed42
evaluate_experiment ablation-p2p4-remap-fold0-seed42 960

train_if_needed \
    configs/experiments/ablation-p2p4-remap-hier-fold0.yaml \
    ablation-p2p4-remap-hier-fold0-seed42
evaluate_experiment ablation-p2p4-remap-hier-fold0-seed42 960

train_if_needed \
    configs/experiments/ablation-p2p4-remap-800-fold0.yaml \
    ablation-p2p4-remap-800-fold0-seed42
evaluate_experiment ablation-p2p4-remap-800-fold0-seed42 800

echo "Ablation queue complete"
