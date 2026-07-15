# Final seed-paired comparison

Baseline: `followup-p3p4-remap-hier-fold0`; final: `research-p3p4-smdg-hier`; paired seeds: 42, 3407, 20260714.

| Metric | Baseline mean +/- SD | Final mean +/- SD | Paired delta (final - baseline) | Relative improvement |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 1,743,966 +/- 0.0000 | 1,745,822 +/- 0.0000 | 1,856 +/- 0.0000 | -0.11% |
| GFLOPs at 960 | 12.6946 +/- 0.0000 | 12.7317 +/- 0.0000 | 0.0371 +/- 0.0000 | -0.29% |
| mAP50 | 0.9025 +/- 0.0064 | 0.8941 +/- 0.0097 | -0.0083 +/- 0.0086 | -0.92% |
| mAP50-95 | 0.6005 +/- 0.0030 | 0.5914 +/- 0.0078 | -0.0091 +/- 0.0076 | -1.52% |
| Binary macro-F1 | 0.9321 +/- 0.0002 | 0.9334 +/- 0.0009 | 0.0014 +/- 0.0010 | 0.15% |
| Fertile count NMAE (%) | 6.6888 +/- 0.3893 | 6.6888 +/- 0.5651 | 0.0000 +/- 0.8989 | 0.00% |
| Sterile count NMAE (%) | 6.9189 +/- 0.0541 | 7.6757 +/- 0.5695 | 0.7568 +/- 0.6234 | -10.94% |
| Total count NMAE (%) | 3.0402 +/- 0.1490 | 3.6562 +/- 0.0344 | 0.6160 +/- 0.1205 | -20.26% |
| Fertility-rate MAE (pp) | 2.2160 +/- 0.0996 | 2.1648 +/- 0.1632 | -0.0512 +/- 0.2323 | 2.31% |
| Fertility-rate R2 | 0.9914 +/- 0.0009 | 0.9919 +/- 0.0017 | 0.0004 +/- 0.0022 | 0.04% |

Positive relative improvement denotes a favorable change for every row. The paired delta retains its
algebraic sign, so negative deltas are favorable for error, parameter and FLOP metrics.
