"""Audit the two Table S5 rows from the staged public evaluation evidence."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent

def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12), (a, b)

reference = None
for row in read(root / "metrics.csv"):
    arm = root / "evaluation" / row["variant"]
    records = read(arm / "per-image.csv")
    assert len(records) == len({r["image_id"] for r in records}) == 20
    gt = {r["image_id"]: tuple(r[k] for k in r if k.startswith("gt_")) for r in records}
    assert reference is None or reference == gt
    reference = gt
    errors = [float(r["pred_fertility_rate_percent"]) - float(r["gt_fertility_rate_percent"])
              for r in records]
    for r, err in zip(records, errors):
        close(r["fertility_rate_error_pp"], err)
    close(row["fertility_mae_pp"], mean(map(abs, errors)))
    close(row["count_mae"], mean(abs(int(r["gt_total"]) - int(r["pred_total"])) for r in records))
    summary = json.loads((arm / "summary.json").read_text())
    scores = summary["binary_detection_at_iou"]["per_class"]
    close(row["binary_macro_f1"], mean(2*v["tp"]/(2*v["tp"]+v["fp"]+v["fn"]) for v in scores.values()))
    best = min(read(arm / "threshold-sweep.csv"), key=lambda r: float(r["objective"]))
    close(row["threshold"], best["threshold"])
    close(row["threshold"], summary["threshold"])
    print(row)
