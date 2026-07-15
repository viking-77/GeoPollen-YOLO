# Final seed-paired comparison

Baseline: `followup-p3p4-remap-hier-fold0`; final: `research-p3p4-fad`; paired seeds: 42, 3407, 20260714.

| Metric | Baseline mean +/- SD | Final mean +/- SD | Paired delta (final - baseline) | Relative improvement |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 1,743,966 +/- 0.0000 | 1,743,966 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.00% |
| GFLOPs at 960 | 12.6946 +/- 0.0000 | 12.6946 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.00% |
| mAP50 | 0.9025 +/- 0.0064 | 0.8927 +/- 0.0083 | -0.0098 +/- 0.0141 | -1.09% |
| mAP50-95 | 0.6005 +/- 0.0030 | 0.5910 +/- 0.0055 | -0.0095 +/- 0.0084 | -1.58% |
| Binary macro-F1 | 0.9321 +/- 0.0002 | 0.9341 +/- 0.0024 | 0.0021 +/- 0.0023 | 0.22% |
| Fertile count NMAE (%) | 6.6888 +/- 0.3893 | 6.2237 +/- 0.2516 | -0.4651 +/- 0.3516 | 6.95% |
| Sterile count NMAE (%) | 6.9189 +/- 0.0541 | 6.3604 +/- 0.6147 | -0.5586 +/- 0.6672 | 8.07% |
| Total count NMAE (%) | 3.0402 +/- 0.1490 | 2.7819 +/- 0.3556 | -0.2583 +/- 0.2705 | 8.50% |
| Fertility-rate MAE (pp) | 2.2160 +/- 0.0996 | 2.1339 +/- 0.1318 | -0.0821 +/- 0.1818 | 3.70% |
| Fertility-rate R2 | 0.9914 +/- 0.0009 | 0.9917 +/- 0.0010 | 0.0003 +/- 0.0014 | 0.03% |

Positive relative improvement denotes a favorable change for every row. The paired delta retains its
algebraic sign, so negative deltas are favorable for error, parameter and FLOP metrics.
