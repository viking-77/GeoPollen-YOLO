#!/usr/bin/env bash
set -euo pipefail

root=/home/a100/mystudy/pollen_insight_a100_controls
main=/home/a100/mystudy/pollen_insight_a100_final
h200=/home/a100/mystudy/pollen_insight_a100_controls

test -d "$root/yolov13-main/ultralytics"
grep -RIl "$h200" "$root/configs" "$root/scripts" 2>/dev/null \
  | while IFS= read -r file; do
      sed -i "s|$h200|$root|g" "$file"
    done
grep -RIl /home/a100/mystudy/pollen_insight_a100_controls "$root/configs" "$root/scripts" 2>/dev/null \
  | while IFS= read -r file; do
      sed -i "s|/home/a100/mystudy/pollen_insight_a100_controls|$root|g" "$file"
    done

# The data and pretrained artifacts are read-only links to the frozen main
# project. Runs, logs and evidence remain physically separate.
test "$(readlink -f "$root/dataset")" = "$main/dataset"
test "$(readlink -f "$root/splits")" = "$main/splits"
mkdir -p "$root"/{runs/train,evidence,logs,state,.cache/matplotlib,.config/ultralytics}

if [ ! -x "$root/.venv/bin/python" ]; then
  /home/a100/miniconda3/envs/yolov13/bin/python -m venv --system-site-packages "$root/.venv"
fi
"$root/.venv/bin/python" -m pip install --no-deps --no-build-isolation -e "$root/yolov13-main"

find "$root/yolov13-main/ultralytics" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$root/evidence/control_source_sha256.txt"
echo A100_CONTROLS_SETUP_COMPLETE
