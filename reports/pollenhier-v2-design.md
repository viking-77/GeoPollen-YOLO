# PollenHier-YOLO v2 implementation design

This document freezes the implementation before the new validation experiments are complete. It does not claim that
an untested module improves performance.

## Frozen reference

The reference is `followup-p3p4-remap-hier-fold0-seed42`, which retains YOLOv13 HyperACE and FullPAD, removes the
P5 detection branch and predicts at P3/P4. Its seed-42 validation outcomes are the paired reference for module
screening. The original YOLOv13n and the three-seed baseline/final comparison remain unchanged.

## CFHDetect

CFHDetect uses five raw logits per spatial location:

- objectness `o`;
- sterile-group membership `g`;
- conditional subtype logits `u_t`, `u_s`, `u_c`.

The four deployed probabilities are reconstructed as

\[
p_f=\sigma(o)(1-\sigma(g)),
\]

\[
(p_t,p_s,p_c)=\sigma(o)\sigma(g)\operatorname{softmax}(u_t,u_s,u_c).
\]

The objectness factor is required because a conditional softmax alone would force every background location to be a
pollen class. Reconstructed probabilities are converted to stable logits and passed to the unchanged YOLO task-aligned
assigner and classification loss. Four-class output compatibility is preserved.

## DPD

DPD replaces only the P1-to-P2 and P2-to-P3 stride-2 convolutions. Its detail path is PixelUnshuffle followed by
pointwise compression and depthwise convolution. Its context path is average pooling followed by pointwise projection.
A channel-wise gate is conditioned on paired global statistics from both paths:

\[
F_{out}=\alpha F_d+(1-\alpha)F_c.
\]

The gate is initialized to an equal blend. No P2 detection output is added.

## SMDG

SMDG is applied once to the P3 detection branch. The P4 branch continues from the unmodified pre-SMDG P3 tensor so
that the module contribution remains localized.

The staining branch uses per-channel spatial mean and population standard deviation. The morphology branch combines
a high-frequency residual with depthwise local and dilated-context convolutions. Reciprocal depthwise gates select
staining evidence using morphology and morphology evidence using staining. Per-channel LayerScale parameters are
initialized to 0.01 to preserve the pretrained feature distribution.

## Screening protocol

Single-module seed-42 experiments are run before combination training:

1. P3/P4 + CFHDetect;
2. P3/P4 + hierarchy loss + DPD;
3. P3/P4 + hierarchy loss + SMDG.

Admission to combination experiments requires all of the following relative to the frozen seed-42 reference:

- lower fertility-rate MAE;
- higher binary macro-F1;
- mAP50-95 decrease no larger than 0.002;
- circle recall decrease no larger than 0.03;
- no more than 1.9 M inference parameters;
- no more than 13.3 GFLOPs at 960 pixels.

The automated comparison is implemented in `scripts/compare_pollenhier_screening.py`. Only admitted modules proceed to
combination experiments. The final selected architecture is rerun with seeds 42, 3407 and 20260714. Independent data
remain untouched until labels are available and the architecture, confidence threshold and package manifest are frozen.

## Outcome-driven revision after module screening

The seed-42 experiments rejected CFHDetect and dual-position DPD because they increased fertility-rate or counting
error. SMDG passed the original seed-42 gate, but its paired three-seed result was not stable enough for selection:
binary macro-F1 increased by only 0.0014 and fertility-rate MAE decreased by 0.0512 percentage points, while the
standard deviation of the paired rate-MAE change was 0.2323 percentage points. It also increased total-count NMAE by
0.6160 percentage points and reduced mAP50-95 by 0.0091. SMDG is therefore retained as an ablation, not as the final
model.

The primary endpoint is now explicitly the fertile-versus-sterile decision. The three sterile subtypes remain in the
four-class output for interpretability, but subtype variation cannot by itself reject a model that improves the
pre-specified binary endpoints. The revised endpoint order is:

1. image-level fertility-rate MAE and fertile/sterile macro-F1;
2. fertile, sterile and total-count normalized MAE;
3. mAP50-95 and four-class diagnostics;
4. parameters, FLOPs and measured latency, subject to no regression from the zero-overhead loss candidates.

## Fertility-rate consistency (FRC)

FRC is a training-only loss and preserves the reference architecture exactly. For every positive task-aligned anchor,
the four logits are converted to fertile and sterile group probabilities. Anchor predictions are quality-weighted and
pooled per assigned ground-truth grain before the image-level fertile proportion is calculated. This per-grain pooling
prevents objects with more assigned anchors from receiving greater weight. A Smooth-L1 penalty aligns the predicted
proportion with the annotated fertile proportion for the same augmented training image. The fixed screening settings
are gain 0.2 and beta 0.02. Because FRC is absent from inference, it adds no deployed parameters or FLOPs.

## Optional NWD-CIoU localization

If FRC does not pass the application gate, the next single-factor candidate is a training-only hybrid of CIoU and
normalized Gaussian Wasserstein distance (NWD). The NWD normalization constant is fixed at 32 pixels, approximately
the diagonal of the median 960-pixel training box (23.25 by 22.50 pixels), and the fixed NWD mixture weight is 0.2.
NWD is not used to alter task-aligned assignment in this first test, limiting the change to localization supervision.
It also adds no inference parameters, FLOPs or latency.

The 30-image independent set remains sealed during this revision. Integrity auditing found one exact SHA-256 match
with the 100-image development dataset, so the set is ineligible for independent evaluation until that image is
replaced or excluded by a frozen manifest. The other 29 image-label pairs pass YOLO field and coordinate validation.
