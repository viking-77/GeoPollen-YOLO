# Pre-specified experiment and model-selection protocol

Version fixed before completing the hierarchy-loss and 800-pixel experiments: 2026-07-14.

## Data roles

- The existing 100 annotated images are partitioned by the fixed, balanced fold-0 split: 80 training images and 20 validation images.
- The validation images are used for architecture selection and confidence-threshold selection.
- The later 20–30 images from other rice material are an independent test set. They must not be inspected, tuned on or used to select a model before the architecture, training settings and confidence threshold are frozen.
- All splits are at image level, never at bounding-box or crop level.

## Fixed seed-42 ablations

1. Native YOLOv13n baseline at 960 pixels.
2. P2/P3/P4 detector with the P5 detection branch removed, trained without explicit detector-head weight remapping at 960 pixels.
3. The same P2/P3/P4 detector with scale-aware, shape-compatible official-pretraining remapping at 960 pixels.
4. Variant 3 plus the fertile-versus-sterile probabilistic logical-OR auxiliary loss at 960 pixels.
5. Variant 3 at 800 pixels as the approximately compute-matched operating point relative to baseline@960.

All train-from-official-pretraining experiments use the same 300-epoch budget, early-stopping patience, optimizer, augmentation, split and seed. Negative ablations remain in the result table.

## Outcome priority

The biological application pools `typical`, `stain` and `circle` as sterile. Outcomes are prioritized as follows:

1. Fertility-rate MAE in percentage points and fertile-versus-sterile macro-F1.
2. Fertile, sterile and total count NMAE.
3. Four-class mAP50–95, mAP50 and per-class results, which remain mandatory transparency outcomes.
4. Parameters, FLOPs at the actual input size and batch-1 deployment latency/FPS.

No single metric is allowed to hide a severe class-specific failure. In particular, rare `circle` results are always reported even though the primary application pools all sterile morphologies.

## Model selection

- Construct the validation Pareto frontier over fertility-rate MAE (lower), binary macro-F1 (higher), parameters (lower) and FLOPs (lower).
- Select one accuracy-first candidate using fertility-rate MAE as the first discriminator and binary macro-F1 as the second.
- If a lower-resolution candidate has statistically similar application accuracy, retain it as the balanced deployment candidate rather than claiming that it is the same model operating point.
- Do not use A100 timing to rank deployment speed. Final FP32 and FP16 latency/FPS are measured on the RTX 3070 Laptop GPU with batch 1, fixed input size, fixed confidence/NMS/`max_det`, 50 warm-up iterations, 200 measured iterations and three trials.

## Replication and final reporting

- After selecting the architecture from seed 42, run baseline and selected model with seeds 42, 3407 and 20260714.
- Report every seed and mean ± sample standard deviation. Do not compare the weakest baseline run with the strongest proposed run.
- Group-level scientific claims always use all three runs. For the single deployment package only, select among the three final-model seeds by the lowest validation fertility-rate MAE, using binary macro-F1 as the tie-breaker; never use the independent set for this choice.
- Select the confidence threshold on validation data and freeze it before independent testing.
- Use class-agnostic NMS at IoU 0.7 for application counting so one physical pollen grain cannot be retained under multiple four-class labels; retain standard class-aware validation for detector mAP comparability.
- On the independent set, report detector metrics, count MAE/RMSE/NMAE/R², fertility-rate MAE, Bland–Altman bias and 95% limits of agreement.
- For three human observers, report per-image CV and ICC(2,1); compare every observer, ImageJ and the model pairwise, and compare ImageJ/model against the three-observer consensus.

## Iterative follow-up after the pre-specified ablations

The 800-pixel P2/P3/P4 model did not improve application accuracy and still required slightly more FLOPs than baseline@960. This result motivated a separately labelled follow-up: remove the P5 large-object detection branch while retaining only the native P3/P4 branches and HyperACE deep-semantic fusion. Evaluate both scale pruning alone and scale pruning plus the already defined hierarchy loss. These experiments are reported as iterative follow-ups rather than retroactively described as pre-specified ablations.
