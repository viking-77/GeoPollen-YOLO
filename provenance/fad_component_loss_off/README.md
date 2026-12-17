# GeoPollen-YOLO: component-wise FAD ablation

This archive records four matched development-set experiments that disable one
fertility-aware auxiliary distillation (FAD) loss at a time. It does not replace
the deployment checkpoint or the [separate ten-seed repeatability analysis](../paired_seed_repeatability).

| Configuration | Hierarchy weight | Auxiliary binary weight | Distillation weight | Fertility-rate MAE (pp) | Count MAE (grains/image) | Binary macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full FAD | 0.50 | 0.50 | 0.25 | 2.168 | 5.65 | 0.9327 |
| Hierarchy loss off | 0 | 0.50 | 0.25 | 2.259 | 6.40 | 0.9282 |
| Auxiliary binary supervision off | 0.50 | 0 | 0.25 | 2.418 | 6.55 | 0.9300 |
| Distillation loss off | 0.50 | 0.50 | 0 | 2.534 | 5.50 | 0.9297 |

Turning off distillation yielded the largest observed increase in staining-based
fertility-rate MAE (+0.367 percentage points), while count MAE decreased by 0.15
grains/image. These are descriptive loss-off contrasts for one training seed and
one development split. They do not estimate component interactions or
between-seed uncertainty. The auxiliary head remained active during training in
all configurations; disabling its direct supervision can change the predictions
used as distillation targets even when the distillation loss stays active.

## Protocol

- Four-class P3-only detector, fixed seed 3407, 960 × 960 inputs, and the same
  pretrained initialization and training schedule. All four runs completed 300
  epochs. Preflight checks verified identical initial trainable parameter hashes
  for the seeded model definitions. Training used an NVIDIA A100 80 GB PCIe
  GPU, Python 3.11.13, PyTorch 2.2.2+cu121, and the project Ultralytics 8.3.63 fork.
- All runs used the same [fold-0 development split](../a100-original/splits)
  (80 training and 20 validation images). The independent expert-consensus
  evaluation set was not used. The auxiliary head was stripped from the selected
  checkpoint before evaluation.
- Application evaluation used the same automatic confidence-selection procedure
  on the 20 development validation images, class-agnostic NMS at IoU 0.70,
  matching at IoU 0.50, and a maximum of 1,000 detections per image. The selected
  confidence thresholds were 0.43, 0.43, 0.40, and 0.46 in the order above.
- The full-FAD reference above was trained alongside the three controls. It is
  not the archived deployment checkpoint. The source datasets and deployment
  checkpoint remain available at [Zenodo](https://doi.org/10.5281/zenodo.21766564).

## Files and verification

- [metrics.csv](metrics.csv): full-precision aggregate values and off-minus-full
  deltas, including the selected confidence thresholds.
- [protocol.json](protocol.json) and [run_status.jsonl](run_status.jsonl):
  tested loss weights, training-time source hashes, preflight fingerprint,
  completion records and evaluated checkpoint hashes. Training-time hashes
  describe the files loaded on the A100, not necessarily the current repository
  copies.
- [configs](configs): model and training YAML for each arm. Site-specific paths
  in the training YAML were replaced with relative placeholders; adapt them to
  the local dataset, output directory and pretrained weights before training.
- [evaluation](evaluation): per-image counts and fertility-rate errors with
  common, anonymized image IDs; confidence sweeps and evaluation summaries
  per arm. The per-image IDs can be matched across arms. Historical `circle`
  columns refer to the round sterile class. Raw microscopy images, full training
  logs and checkpoints are not included.
- [Fig8_Loss_Off.svg](Fig8_Loss_Off.svg): vector copy of the main manuscript panel.

Run `python verify_metrics.py` from any directory to check the two MAEs against
the per-image rows, the binary macro-F1 against the aggregated TP/FP/FN counts,
and the selected confidence against the threshold sweep. The verification script
uses the Python standard library only.

## Training and evaluation code

See the [shared revision reproduction guide](../revision_reproduction), which
includes a runnable wrapper for the published configurations, dataset staging,
and the original training/evaluation implementation. The archived results can
be checked without retraining.
