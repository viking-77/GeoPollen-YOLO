# Rice pollen fertility detection with YOLOv13

Project root on the A100 server: `/home/a100/mystudy/enyolov13`.

The current phase establishes a reproducible YOLOv13n baseline for four pollen classes:
`fertile`, `typical`, `stain`, and `circle`. Application-level evaluation merges the latter three
classes into `sterile` while retaining all four outputs.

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

## Baseline smoke test

```bash
python scripts/train.py \
  --config configs/experiments/baseline-yolov13n-fold0.yaml \
  --epochs 1 \
  --name smoke-yolov13n-fold0
```

The full experiment omits the two overrides. Validation and inference use `max_det=1000` because
individual images contain up to 407 annotated pollen grains.
