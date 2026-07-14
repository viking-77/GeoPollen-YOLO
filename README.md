# Rice pollen fertility detection with YOLOv13

Project root on the A100 server: `/home/a100/mystudy/enyolov13`.

The system detects four pollen classes: `fertile`, `typical`, `stain`, and `circle`.
Application-level evaluation merges the latter three classes into `sterile` while retaining all
four outputs. The selected model keeps the YOLOv13 HyperACE backbone, removes the large-object P5
detection branch, retains P3/P4 detection, remaps compatible pretrained head tensors, and adds a
fertile-versus-sterile hierarchy loss during training.

The current packaged release is `followup-p3p4-remap-hier-fold0-seed42` at 960 pixels with a
validation-frozen confidence threshold of 0.45. The three-seed paired comparison is in
`reports/final-comparison.md`, the deployment choice audit is in
`reports/deployment-selection.json`, and `artifacts/models/current.json` is the backend manifest.

## Environment

The isolated environment is stored inside the project:

```bash
source scripts/activate.sh
```

## Data audit and split

```bash
python scripts/audit_dataset.py --dataset dataset --output reports/dataset-audit.json
python scripts/make_splits.py --project /home/a100/mystudy/enyolov13
```

## Training

```bash
python scripts/train.py \
  --config configs/experiments/baseline-yolov13n-fold0.yaml \
  --epochs 1 \
  --name smoke-yolov13n-fold0
```

The full experiment omits the two overrides. Validation and inference use `max_det=1000` because
individual images contain up to 407 annotated pollen grains.

The fixed seed-42 ablation queue is:

```bash
nohup bash scripts/run_ablation_queue.sh > reports/ablation-queue.log 2>&1 &
```

Scale-aware pretraining mappings can be audited without training:

```bash
python scripts/train.py \
  --config configs/experiments/ablation-p2p4-remap-fold0.yaml \
  --dry-run
```

After selecting a final architecture, run all fixed seeds with:

```bash
bash scripts/run_replicates.sh CONFIG EXPERIMENT_PREFIX IMGSZ
```

The fixed seeds are 42, 3407 and 20260714. The selection rules and outcome priority are frozen in
`reports/experiment-protocol.md`.

The complete baseline/final replication queue is:

```bash
bash scripts/run_final_replicates.sh
```

## Evaluation

Export detector metrics and actual-input-size FLOPs:

```bash
python scripts/evaluate_detection.py \
  --weights runs/train/EXPERIMENT/weights/best.pt \
  --data configs/data/pollen-fold0.yaml \
  --imgsz 960 --batch 16 --max-det 1000 \
  --output reports/detection/EXPERIMENT.json
```

Select the application confidence on validation data and export four-class, binary, count and
fertility-rate outcomes:

```bash
python scripts/evaluate_application.py \
  --weights runs/train/EXPERIMENT/weights/best.pt \
  --data configs/data/pollen-fold0.yaml \
  --imgsz 960 --threshold auto --iou 0.7 --match-iou 0.5 --max-det 1000 \
  --output reports/application/EXPERIMENT
python scripts/summarize_experiments.py
python scripts/summarize_replicates.py
```

For the independent human/ImageJ/model experiment, fill a copy of
`reports/agreement-input-template.csv` and run:

```bash
python scripts/analyze_method_agreement.py \
  --input PATH/independent-method-counts.csv \
  --output reports/agreement-independent
```

Place the untouched independent images and YOLO labels in
`single_dataset/images/` and `single_dataset/labels/`. After packaging the selected model,
run the blind evaluation from its frozen manifest:

```bash
python scripts/evaluate_independent.py \
  --manifest artifacts/models/current.json \
  --data configs/data/pollen-independent.yaml
```

This command verifies the packaged weight hash and uses the validation-frozen confidence,
resolution and NMS settings. It never searches a threshold on the independent set.

## Deployment benchmark

Run FP32 and FP16 separately on the RTX 3070 Laptop GPU. This reports both model-only and
end-to-end batch-1 latency after warm-up:

```bash
python scripts/benchmark_inference.py \
  --weights artifacts/models/SELECTED.pt \
  --images PATH/independent-images \
  --imgsz 960 --precision fp16 --device 0 \
  --conf VALIDATION_THRESHOLD --iou 0.7 --max-det 1000 \
  --warmup 50 --runs 200 --trials 3 \
  --output reports/benchmark/selected-rtx3070-fp16.json
```

Do not use A100 training/validation timing as the deployment FPS result.
The fixed RTX 3070 Laptop GPU benchmark and raw trial measurements are recorded in
`reports/rtx3070-benchmark.md` and `reports/benchmark/`.

## Backend

Package the selected model and its frozen validation settings:

```bash
python scripts/package_model.py \
  --experiment EXPERIMENT \
  --weights runs/train/EXPERIMENT/weights/best.pt \
  --detection-report reports/detection/EXPERIMENT.json \
  --application-report reports/application/EXPERIMENT/summary.json
```

Then place the existing frontend at `templates/index.html` and run:

```bash
export POLLEN_MODEL_MANIFEST=artifacts/models/current.json
python backend/app.py
```

The backend keeps all four output classes and additionally returns sterile count, total count and
fertility percentage. Breeding-line thresholds are intentionally not hard-coded until they have
been biologically validated.

## Verification

```bash
python -m unittest discover -s tests
git diff --check
```

Literature-based positioning is recorded in `reports/literature-positioning.md`.
