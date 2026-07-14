#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")/.."

echo "[$(date --iso-8601=seconds)] Baseline replicates"
bash scripts/run_replicates.sh \
    configs/experiments/baseline-yolov13n-fold0.yaml \
    baseline-yolov13n-fold0 \
    960

echo "[$(date --iso-8601=seconds)] Final P3/P4 hierarchy replicates"
bash scripts/run_replicates.sh \
    configs/experiments/followup-p3p4-remap-hier-fold0.yaml \
    followup-p3p4-remap-hier-fold0 \
    960

echo "[$(date --iso-8601=seconds)] Final replicate queue complete"
