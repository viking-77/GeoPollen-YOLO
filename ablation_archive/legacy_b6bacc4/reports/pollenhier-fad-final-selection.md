# FAD final selection report

## Decision

`research-p3p4-fad-seed42` is promoted as the application-oriented deployment model. The previous `followup-p3p4-remap-hier-fold0-seed42` checkpoint is retained for rollback and as the principal ablation reference.

The decision follows the pre-specified task priority: fertility-rate error and fertile-versus-sterile performance are primary; four-class subtype detection is secondary; parameters, FLOPs, and measured latency constrain deployment.

## Three-seed development-set comparison

Seeds were 42, 3407, and 20260714. Values are mean plus or minus sample standard deviation.

| Metric | P3/P4 hierarchy reference | P3/P4 hierarchy + FAD | Relative change |
| --- | ---: | ---: | ---: |
| Binary macro-F1 | 0.9321 +/- 0.0002 | 0.9341 +/- 0.0024 | +0.22% |
| Fertile count NMAE | 6.6888 +/- 0.3893% | 6.2237 +/- 0.2516% | -6.95% |
| Sterile count NMAE | 6.9189 +/- 0.0541% | 6.3604 +/- 0.6147% | -8.07% |
| Total count NMAE | 3.0402 +/- 0.1490% | 2.7819 +/- 0.3556% | -8.50% |
| Fertility-rate MAE | 2.2160 +/- 0.0996 pp | 2.1339 +/- 0.1318 pp | -3.70% |
| mAP50 | 0.9025 +/- 0.0064 | 0.8927 +/- 0.0083 | -1.09% |
| mAP50-95 | 0.6005 +/- 0.0030 | 0.5910 +/- 0.0055 | -1.58% |
| Parameters | 1,743,966 | 1,743,966 | unchanged |
| GFLOPs at 960 px | 12.6946 | 12.6946 | unchanged |

FAD improves every pre-specified application metric and leaves the clean deployment graph unchanged, but it does not dominate the reference on four-class mAP. This trade-off must be disclosed in the manuscript.

## Frozen 30-image independent comparison

The FAD seed-42 checkpoint and its validation-selected confidence threshold of 0.47 were frozen before this evaluation. This dataset had previously been examined for the earlier model, so the result is described as an independent comparison rather than a strictly untouched blind test.

| Metric | Previous deployed model | Frozen FAD model |
| --- | ---: | ---: |
| Binary macro-F1 | 0.9290 | 0.9356 |
| Fertility-rate MAE | 0.2779 pp | 0.2593 pp |
| Fertile count NMAE | 1.9355% | 2.5806% |
| Sterile count NMAE | 5.7332% | 3.5832% |
| Total count NMAE | 5.2311% | 3.3012% |
| Four-class mAP50 | 0.7760 | 0.7885 |
| Four-class mAP50-95 | 0.3116 | 0.3170 |

The independent comparison supports the primary decision and shows improved pooled-sterile, total-count, fertility-rate, and detection outcomes. Fertile count NMAE is the one reported independent metric that worsens.

## Deployment artifact

- Experiment: `research-p3p4-fad-seed42`
- Input: 960 px
- Confidence: 0.47
- NMS IoU: 0.70, class agnostic
- Maximum detections: 1000
- Parameters: 1,743,966
- GFLOPs: 12.6945792
- Weight SHA-256: `9b1f301b48b9bf6fea98cf1326a0e4f7ae2aea6d3cbadd9728e743bed4d87b83`

The auxiliary fertility head exists only during training. The packaged checkpoint uses the clean P3/P4 hierarchy architecture and contains no FAD inference branch.

## Interpretation boundary

FAD should be presented as an application-aligned trade-off, not as a universal improvement on every detection metric. The three sterile subtypes remain available for expert review, while model selection is driven by the biologically relevant fertile-versus-sterile endpoint and sample-level fertility calculation.
