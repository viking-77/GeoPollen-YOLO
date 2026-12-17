# Plain P3-only: direct two-class and four-class training

These are the two matched label-scheme controls reported in Table S5. Both
were trained at seed 3407 using the same fold-0 split (80 training and 20
validation images), P3-only prediction scale, 960 × 960 inputs, pretrained
initialization protocol and early-stopping rule (maximum 300 epochs; patience
80). Neither used the hierarchy or FAD losses. For two-class training, the
three sterile categories were mapped to class 1 without changing any box
coordinates or image assignments. For binary evaluation, the four-class
detector's sterile classes were pooled. Confidence was chosen for each model
on the same development validation subset, using the same procedure.

| Training labels | Epochs completed | Confidence | Fertility-rate MAE (pp) | Count MAE (grains/image) | Binary macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two classes | 274 | 0.47 | 2.265 | 6.00 | 0.9286 |
| Four classes | 300 | 0.49 | 2.524 | 5.85 | 0.9294 |

The directly trained two-class model had lower staining-based fertility-rate
MAE in this matched comparison; the four-class model had slightly lower count
MAE and retained subtype information for review. This comparison does not
establish superiority across seeds or independent datasets.

The [metrics](metrics.csv) and [evaluation](evaluation) folders/files retain
full precision and matched anonymized per-image IDs. Two-class subtype columns
in the original evaluation were not meaningful; only binary endpoints are
retained in the public per-image records and summaries for this comparison.
Run `python verify_metrics.py` to audit both MAEs, the binary F1 and confidence
selection. Model and training YAMLs are under [configs](configs). No raw
images, historical sequential ablations, or model weights are included here.

## Training and evaluation code

See the [shared revision reproduction guide](../revision_reproduction), which
includes a runnable wrapper for the published configurations, dataset staging,
and the original training/evaluation implementation. The archived results can
be checked without retraining.
