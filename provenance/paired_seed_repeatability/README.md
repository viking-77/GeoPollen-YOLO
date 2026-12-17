# GeoPollen-YOLO: paired-seed repeatability of FAD

This archive accompanies the repeatability analysis of fertility-aware auxiliary distillation (FAD). It contains the per-seed results and an analysis script, not training logs, prediction files, or model weights.

## Design and provenance

- Comparison: four-class P3-only detector with hierarchical supervision alone versus the same architecture trained with full FAD. The auxiliary branch was stripped before evaluation for the new FAD runs.
- Evaluation used the same fold-0 development split for all pairs (80 training images, 20 validation images); the independent expert-consensus test set was not used. Both arms used 960 × 960 input, the same pretrained initialization and optimizer settings, and up to 300 epochs with the existing early-stopping configuration.
- Evaluation used the existing automatic confidence-selection rule, class-agnostic non-maximum suppression at IoU 0.70, matching IoU 0.50, and a cap of 1000 detections. Selected confidence thresholds and completed epochs are included for both arms.
- Three seed pairs (3407, 20260714, 42) are historical; seven are newly run. All ten are included in the primary repeatability analysis. The primary seed-3407 checkpoint and manuscript estimates are not replaced by this analysis.
- The CSV was transcribed from the verified 12 December 2026 audit of the 20 evaluation summaries. The audit checked the split and recalculated each MAE from the per-image errors. Values here are reported to six fractional digits; the paired delta was calculated before rounding and can differ from the difference of the two displayed MAEs in the last digit.

The original datasets and deployment checkpoint remain under [Zenodo DOI 10.5281/zenodo.21766564](https://doi.org/10.5281/zenodo.21766564). This record is an additional experiment archive, not a new dataset split or model release. The [source repository](https://github.com/viking-77/GeoPollen-YOLO) contains the release implementation and [fold-0 provenance](https://github.com/viking-77/GeoPollen-YOLO/tree/fb5a25f456ec1225a8dbc4968ab76cb5f9d35272/provenance/a100-original).

## Recalculate the comparison

Run `python summarize.py` with Python 3.8 or later. No additional packages are required. The seed pair is the analysis unit. Delta is full FAD minus hierarchy-only in percentage points (pp), so negative values favor FAD. Approximate 95% confidence intervals use Student's t distribution on the paired seed differences. The exact two-sided sign test omits ties.

| Group | Pairs | Hierarchy-only mean (pp) | Full FAD mean (pp) | Mean delta (pp) | Approx. 95% CI (pp) | Better / worse / tied |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| All | 10 | 2.260 | 2.170 | −0.090 | −0.247 to +0.067 | 7 / 3 / 0 |
| New only (sensitivity) | 7 | 2.309 | 2.123 | −0.186 | −0.325 to −0.047 | 6 / 1 / 0 |
| Archived only (descriptive) | 3 | 2.144 | 2.279 | +0.136 | −0.362 to +0.634 | 1 / 2 / 0 |

The all-pair confidence interval includes zero. The new-only subset does not supersede the all-pair analysis. These intervals quantify between-seed variation conditional on one development split, not uncertainty across new datasets. Fertility-rate error refers to the staining-based endpoint.

## Training and evaluation code

See the [shared revision reproduction guide](../revision_reproduction), which
includes a runnable wrapper for the published configurations, dataset staging,
and the original training/evaluation implementation. The archived results can
be checked without retraining.
