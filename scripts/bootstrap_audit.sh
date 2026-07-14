#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-/home/a100/mystudy/enyolov13}"
OLD_ENV="/home/a100/miniconda3/envs/yolov13"
NEW_ENV="${PROJECT_ROOT}/.conda/envs/enyolov13"

cd "${PROJECT_ROOT}"

echo "=== MODEL CONFIGS ==="
find yolov13-main/ultralytics/cfg/models -type f -name '*.yaml' \
  | grep -E 'v13|yolo13' \
  | sort || true

echo "=== WEIGHTS AND WHEELS ==="
find . -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.whl' \) \
  -printf '%p %s_bytes\n' \
  | sort \
  | head -80

echo "=== SOURCE TREE HASH ==="
find yolov13-main -type f \
  -not -path '*/.git/*' \
  -not -path '*/__pycache__/*' \
  -not -path '*/ultralytics.egg-info/*' \
  -not -name '*.pyc' \
  -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  | sha256sum

echo "=== OLD ENVIRONMENT ==="
"${OLD_ENV}/bin/python" - <<'PY'
import sys
import torch
import torchvision
import ultralytics

print(sys.version)
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("ultralytics", ultralytics.__version__, ultralytics.__file__)
PY
"${OLD_ENV}/bin/pip" show timm albumentations flash-attn 2>/dev/null \
  | grep -E '^(Name|Version):' || true

echo "=== NEW ENVIRONMENT ==="
"${NEW_ENV}/bin/python" - <<'PY'
import sys
import torch
import torchvision
import ultralytics

print(sys.version)
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("ultralytics", ultralytics.__version__, ultralytics.__file__)
PY
