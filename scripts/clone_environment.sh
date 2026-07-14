#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-/home/a100/mystudy/enyolov13}"
SOURCE_ENV="${2:-/home/a100/miniconda3/envs/yolov13}"
TARGET_ENV="${PROJECT_ROOT}/.conda/envs/enyolov13"

if [[ -e "${TARGET_ENV}/bin/python" ]]; then
  echo "Refusing to overwrite existing environment: ${TARGET_ENV}" >&2
  exit 2
fi

mkdir -p "${PROJECT_ROOT}/.conda/envs" "${PROJECT_ROOT}/reports"
conda create --clone "${SOURCE_ENV}" --prefix "${TARGET_ENV}" -y
"${TARGET_ENV}/bin/python" -m pip install --no-deps --editable "${PROJECT_ROOT}/yolov13-main"
"${TARGET_ENV}/bin/pip" check
conda list --prefix "${TARGET_ENV}" --explicit > "${PROJECT_ROOT}/reports/conda-explicit-lock.txt"
"${TARGET_ENV}/bin/pip" freeze --all > "${PROJECT_ROOT}/reports/requirements-lock.txt"
