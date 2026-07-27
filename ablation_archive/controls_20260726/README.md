# Archived Fig. 9 controls

This directory preserves the later seed-3407 P3-only control experiments for EMA, lightweight EMA,
NWD, SMDG, DPD, conditional heads, auxiliary heads and fertility-rate consistency.

These files were copied from:

`/home/a100/mystudy/pollen_insight_a100_controls`

They are **not** part of the default GeoPollen-YOLO training or inference path.

Directory contents:

- `configs/experiments/`: exact control schedules.
- `configs/models/`: exact control model graphs.
- `scripts/`: preparation, preflight, runner and evaluation scripts.
- `source_overlay/`: only the Ultralytics files that differed from base commit `b6bacc4`.

The archived runners retain A100-specific paths for provenance. To reproduce a control, copy the
overlay into a disposable checkout, rewrite its paths for that checkout and run its preflight.
Do not apply this overlay to the default release branch: it postdates the published seed-3407
P3-only + FAD checkpoint.
