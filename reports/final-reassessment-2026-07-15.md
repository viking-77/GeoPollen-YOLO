# Final optimization reassessment and independent evaluation

Date: 2026-07-15

## Selection decision

The selected model remains `followup-p3p4-remap-hier-fold0-seed42` (P3/P4 detection with the training-only
fertile-versus-sterile hierarchy objective). The packaged SHA-256 is
`ba03d59debcdce3507b15a0446b97ec12c0aa9318ac01c439ae90cb2fe401b78`. None of the newly screened additions met the
pre-specified application gate, so they are reported as negative or mixed ablations rather than being presented as
improvements.

Relative to native YOLOv13n, the selected P3/P4 hierarchy model was already supported by paired three-seed results:

| Metric | Native YOLOv13n | Selected model | Favorable change |
| --- | ---: | ---: | ---: |
| Parameters | 2,448,675 | 1,743,966 | -28.78% |
| GFLOPs at 960 | 13.9620 | 12.6946 | -9.08% |
| mAP50-95 | 0.5946 | 0.6005 | +1.00% relative |
| Binary macro-F1 | 0.9276 | 0.9321 | +0.0044 absolute |
| Total-count NMAE | 3.3582% | 3.0402% | -9.47% relative |
| Fertility-rate MAE | 2.5795 pp | 2.2160 pp | -14.09% relative |

## Re-screened candidates

| Candidate | Evidence | Fertility-rate MAE | Binary macro-F1 | Decision |
| --- | --- | ---: | ---: | --- |
| Frozen P3/P4 hierarchy reference | seed 42 | 2.1396 pp | 0.9321 | Reference |
| SMDG | paired 3 seeds | 2.1648 ± 0.1632 pp | 0.9334 ± 0.0009 | Reject: rate gain unstable; total-count NMAE and mAP worsened |
| FRC, gain 0.2 | seed 42 | 2.4838 pp | 0.9306 | Reject: both primary endpoints worsened |
| NWD-CIoU, gain 0.2, C=32 px | seed 42 | 2.2539 pp | 0.9345 | Reject: binary F1 improved but rate MAE worsened |

FRC and NWD-CIoU are training-only and add no inference parameters or FLOPs. Their implementations remain available
for reproducible negative ablations. The NWD constant was fixed near the diagonal of the median 960-pixel training box
(23.25 by 22.50 pixels), rather than fitted on the external set.

## Independent-set integrity and class dictionary

The external set was standardized to `1.jpg` through `30.jpg`, with synchronized labels and a retained
`filename_mapping.csv`. It contains 30 images at 1280 by 960 pixels and 1,969 labelled pollen grains. The final audit
found no exact development-set duplicates, missing labels, orphan labels, malformed rows, invalid classes, or
out-of-range coordinates.

Before the valid evaluation, the metadata audit identified that the external annotation tool exported the class order
as `typical, fertile, stain, circle`, whereas training used `fertile, typical, stain, circle`. Original labels were
backed up, IDs 0 and 1 were swapped, and `classes.txt` was normalized. The first run under the incorrect dictionary is
invalid for scientific reporting and is retained only as an audit record. No model weight, confidence threshold, NMS
setting, or architecture was changed after observing it.

## Frozen independent evaluation

The valid external evaluation used the packaged model, confidence 0.45, NMS IoU 0.7, agnostic NMS, maximum 1,000
detections, and 960-pixel input. None of these settings was searched on the independent set.

| Application endpoint | Independent result |
| --- | ---: |
| Binary macro-F1 | 0.9290 |
| Fertile precision / recall / F1 | 0.9416 / 0.9355 / 0.9385 |
| Sterile precision / recall / F1 | 0.8951 / 0.9454 / 0.9196 |
| Fertility-rate MAE | 0.2779 pp |
| Fertility-rate R2 | 0.9975 |
| Fertile-count NMAE | 1.9355% |
| Sterile-count NMAE | 5.7332% |
| Total-count NMAE | 5.2311% |
| Total-count R2 | 0.9900 |
| Four-class mAP50 / mAP50-95 | 0.7760 / 0.3116 |

The binary result is close to the development three-seed mean (0.9290 versus 0.9321). The lower four-class
mAP50-95 is not used as the primary biological endpoint: stain and circle are rare in this external sample, while the
breeding decision collapses all three sterile morphologies into one sterile group. Nevertheless, the four-class result
must remain visible as a secondary limitation rather than being omitted.

## Methodological conclusion

The evidence supports the compact P3/P4 hierarchy model, not additional architectural complexity. NWD was motivated by
the sensitivity of IoU to tiny-box displacement, while class-balanced/equalized losses remain reasonable future work
for subtype imbalance. They should not be claimed as improvements without passing the same paired-seed and external
application tests. Relevant primary sources include the
[NWD tiny-object paper](https://arxiv.org/abs/2110.13389),
[class-balanced effective-number loss](https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html), and
[Equalized Focal Loss](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Equalized_Focal_Loss_for_Dense_Long-Tailed_Object_Detection_CVPR_2022_paper.html).
