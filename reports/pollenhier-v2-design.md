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
