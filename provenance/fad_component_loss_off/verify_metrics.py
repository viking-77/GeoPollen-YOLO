"""Verify the published loss-off metrics; requires only the standard library."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
MAE = "fertility_mae_pp"
COUNT = "count_mae"
F1 = "binary_macro_f1"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12), (a, b)


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    status = [json.loads(line) for line in (ROOT / "run_status.jsonl").read_text().splitlines()]
    assert status[-1]["stage"] == "complete"
    completed = {r["variant"]: r for r in status if r["stage"] == "evaluated"}
    metrics = read_csv(ROOT / "metrics.csv")
    assert len(metrics) == 4 and metrics[0]["configuration"] == "full-fad"
    assert {r["configuration"] for r in metrics} == set(protocol["variants"]) == set(completed)
    reference_gt = None
    for row in metrics:
        arm = row["configuration"]
        status_row = completed[arm]
        assert status_row["epochs"] == 300
        for key, expected in zip(("hierarchy_weight", "auxiliary_weight", "distillation_weight"),
                                 protocol["variants"][arm]):
            close(row[key], expected)
        evidence = ROOT / "evaluation" / arm
        per_image = read_csv(evidence / "per-image.csv")
        assert len(per_image) == len({r["image_id"] for r in per_image}) == 20
        gt = {r["image_id"]: tuple(v for k, v in r.items() if k.startswith("gt_"))
              for r in per_image}
        if reference_gt is None:
            reference_gt = gt
        assert gt == reference_gt
        errors = []
        for r in per_image:
            delta = float(r["pred_fertility_rate_percent"]) - float(r["gt_fertility_rate_percent"])
            close(delta, r["fertility_rate_error_pp"])
            errors.append(abs(delta))
        count = mean(abs(int(r["pred_total"]) - int(r["gt_total"])) for r in per_image)
        summary = json.loads((evidence / "summary.json").read_text(encoding="utf-8"))
        scores = summary["binary_detection_at_iou"]["per_class"]
        binary_f1 = mean(2 * v["tp"] / (2 * v["tp"] + v["fp"] + v["fn"])
                         for v in scores.values())
        assert set(scores) == {"fertile", "sterile"}
        chosen = min(read_csv(evidence / "threshold-sweep.csv"),
                     key=lambda r: float(r["objective"]))
        close(chosen["threshold"], summary["threshold"])
        close(chosen["objective"], summary["threshold_selection_objective"])
        close(chosen["fertility_rate_mae_pp"], row[MAE])
        close(summary["threshold"], row["confidence_threshold"])
        close(status_row["threshold"], row["confidence_threshold"])
        for metric, value, archived in [
            (MAE, mean(errors), summary["fertility_rate_percentage_point_metrics"]["mae"]),
            (COUNT, count, summary["count_metrics"]["total"]["mae"]),
            (F1, binary_f1, summary["binary_detection_at_iou"]["macro_f1"]),
        ]:
            close(value, row[metric])
            close(archived, row[metric])
            close(status_row[metric], row[metric])
            close(float(row[metric]) - float(metrics[0][metric]), row["delta_" + metric])
        print(f"{arm}: fertility-rate MAE {float(row[MAE]):.3f} pp, "
              f"count MAE {float(row[COUNT]):.2f} grains/image, "
              f"binary macro-F1 {float(row[F1]):.4f}")
    print("Verified all four arms on the same 20 development validation images.")


if __name__ == "__main__":
    main()
