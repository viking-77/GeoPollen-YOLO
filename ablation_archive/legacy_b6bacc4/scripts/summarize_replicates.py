#!/usr/bin/env python3
"""Summarize fixed-seed experiment reports as mean ± sample standard deviation."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("reports/experiment-summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/replicate-summary.csv"))
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    with resolve(args.input).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[re.sub(r"-seed\d+$", "", row["experiment"])].append(row)

    output_rows = []
    ignored = {"experiment"}
    for group, members in sorted(groups.items()):
        row = {"experiment_group": group, "runs": len(members)}
        for column in rows[0]:
            if column in ignored:
                continue
            values = []
            for member in members:
                try:
                    values.append(float(member[column]))
                except (TypeError, ValueError):
                    pass
            if values:
                row[f"{column}_mean"] = float(np.mean(values))
                row[f"{column}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output_rows.append(row)

    fieldnames = []
    for row in output_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} replicate groups to {output}")


if __name__ == "__main__":
    main()
