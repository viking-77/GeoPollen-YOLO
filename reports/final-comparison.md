# Final seed-paired comparison

Baseline: `baseline-yolov13n-fold0`; final: `followup-p3p4-remap-hier-fold0`; paired seeds: 42, 3407, 20260714.

| Metric | Baseline mean +/- SD | Final mean +/- SD | Paired delta (final - baseline) | Relative improvement |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 2,448,675 +/- 0.0000 | 1,743,966 +/- 0.0000 | -704,709 +/- 0.0000 | 28.78% |
| GFLOPs at 960 | 13.9620 +/- 0.0000 | 12.6946 +/- 0.0000 | -1.2674 +/- 0.0000 | 9.08% |
| mAP50 | 0.8943 +/- 0.0041 | 0.9025 +/- 0.0064 | 0.0082 +/- 0.0099 | 0.92% |
| mAP50-95 | 0.5946 +/- 0.0037 | 0.6005 +/- 0.0030 | 0.0059 +/- 0.0068 | 1.00% |
| Binary macro-F1 | 0.9276 +/- 0.0023 | 0.9321 +/- 0.0002 | 0.0044 +/- 0.0021 | 0.48% |
| Fertile count NMAE (%) | 7.0653 +/- 0.5075 | 6.6888 +/- 0.3893 | -0.3765 +/- 0.8120 | 5.33% |
| Sterile count NMAE (%) | 8.4144 +/- 0.6672 | 6.9189 +/- 0.0541 | -1.4955 +/- 0.6311 | 17.77% |
| Total count NMAE (%) | 3.3582 +/- 0.2094 | 3.0402 +/- 0.1490 | -0.3179 +/- 0.3187 | 9.47% |
| Fertility-rate MAE (pp) | 2.5795 +/- 0.0862 | 2.2160 +/- 0.0996 | -0.3635 +/- 0.1349 | 14.09% |
| Fertility-rate R2 | 0.9891 +/- 0.0011 | 0.9914 +/- 0.0009 | 0.0023 +/- 0.0014 | 0.23% |

Positive relative improvement denotes a favorable change for every row. The paired delta retains its
algebraic sign, so negative deltas are favorable for error, parameter and FLOP metrics.
