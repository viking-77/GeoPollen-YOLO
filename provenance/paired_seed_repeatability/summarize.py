"""Recalculate the fixed-split paired-seed analysis (Python >= 3.8)."""

import csv
import json
from math import comb, isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

# Two-sided 95% Student t critical values, keyed by df = n_pairs - 1.
T_CRITICAL = {2: 4.3026527297, 6: 2.4469118511, 9: 2.2621571629}


def summarize(rows):
    deltas = [float(row["delta_fad_minus_hierarchy_pp"]) for row in rows]
    n = len(deltas)
    center, sd = mean(deltas), stdev(deltas)
    half_width = T_CRITICAL[n - 1] * sd / sqrt(n)
    better = sum(delta < 0 for delta in deltas)
    worse = sum(delta > 0 for delta in deltas)
    non_ties = better + worse
    sign_p = 2 * sum(comb(non_ties, i) for i in range(min(better, worse) + 1))
    return {
        "pairs": n,
        "hierarchy_mean_mae_pp": mean(float(row["hierarchy_mae_pp"]) for row in rows),
        "fad_mean_mae_pp": mean(float(row["fad_mae_pp"]) for row in rows),
        "mean_delta_pp": center,
        "sd_delta_pp": sd,
        "approximate_95_percent_ci_pp": [center - half_width, center + half_width],
        "better_worse_ties": [better, worse, n - non_ties],
        "exact_two_sided_sign_test_p": min(1.0, sign_p / 2**non_ties),
    }


def main():
    path = Path(__file__).with_name("paired_seed_metrics.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    archived = [row for row in rows if row["source"] == "archived"]
    new = [row for row in rows if row["source"] == "new"]
    if (len(rows), len(archived), len(new)) != (10, 3, 7):
        raise ValueError("Expected 10 distinct pairs (3 archived and 7 new)")
    if len({int(row["seed"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate seed")
    for row in rows:
        difference = float(row["fad_mae_pp"]) - float(row["hierarchy_mae_pp"])
        if not isclose(difference, float(row["delta_fad_minus_hierarchy_pp"]),
                       rel_tol=0, abs_tol=1.5e-6):
            raise ValueError(f"Inconsistent paired delta for seed {row['seed']}")
    print(json.dumps({"all": summarize(rows), "new_only": summarize(new),
                      "archived_only": summarize(archived)}, indent=2))


if __name__ == "__main__":
    main()
