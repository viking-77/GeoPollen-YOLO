# Model-design rationale for rice-pollen fertility counting

## Baseline and target geometry

The native YOLOv13n detector uses P3, P4 and P5 detection outputs. At 960-pixel training resolution, the audited rice-pollen boxes have a median resized size of approximately 23 × 22.5 pixels and a minimum near 9 pixels. The dataset therefore contains dense small objects and no application-relevant large objects.

The backbone and HyperACE block are retained in every proposed variant. HyperACE still fuses feature information originating from the P3/P4/P5 backbone stages, so pruning a detection output does not remove deep semantic context from the remaining detector heads.

## Iteration 1: P2/P3/P4 detection

The first variant removed the P5 detection path and added a P2 branch. It reduced inference parameters by about 26%, improved the primary fertile-versus-sterile count outcomes, and demonstrated that application-level accuracy can diverge from four-class mAP. However, P2's large spatial feature map increased FLOPs substantially. Training at 800 pixels approximately matched baseline compute but lost application accuracy. These results are retained as negative/partial ablations.

## Iteration 2: task-oriented P3/P4 scale pruning

The follow-up variant retains native P3 and P4 detection and removes the P5 large-object neck/output path. It is designed to:

- retain the two scales relevant to audited pollen geometry;
- retain deep semantics through the backbone and HyperACE fusion;
- reduce parameters, FLOPs, activation memory and expected latency;
- avoid the high spatial cost of a P2 output.

The inference graph contains approximately 1.744 M parameters and 12.6 GFLOPs at 960 pixels, compared with 2.449 M and 13.96 GFLOPs for baseline.

## Scale-aware compatible pretraining

Changing detection-layer indices prevents the framework's ordinary name-based loading from transferring all compatible detector tensors. The training runner therefore applies explicit prefix mappings from the official P3/P4 detector branches to the new P3/P4 branches and loads a tensor only when source and target shapes match exactly. The operation is deterministic, logged and covered by a unit test. It does not use rice-pollen validation or test weights.

## Fertile-versus-sterile probabilistic hierarchy loss

The detector continues to output four logits

\[
z_f, z_t, z_s, z_c
\]

for `fertile`, `typical`, `stain` and `circle`. The latter three represent mutually exclusive morphological labels that share the biologically relevant parent label `sterile`.

For independent sigmoid class probabilities, the probability of the logical union of the three sterile events is

\[
p_{sterile}=1-\prod_{k\in\{t,s,c\}}\left(1-\sigma(z_k)\right).
\]

Its group logit is computed in a numerically stable form from

\[
\log p_{none}=\sum_k\log\sigma(-z_k),
\qquad
z_{sterile}=\log\left(1-\exp(\log p_{none})\right)-\log p_{none}.
\]

The auxiliary loss is

\[
L_{hier}=BCE(z_f,y_f)+BCE(z_{sterile},\max(y_t,y_s,y_c)).
\]

The total classification term becomes

\[
L_{cls}^{*}=L_{four-class}+\lambda L_{hier}, \qquad \lambda=0.5.
\]

Four-class outputs and their standard loss are preserved. The hierarchy term only encourages consistency with the downstream fertile-versus-sterile task. A unit test verifies the exact logical-OR probability (three zero logits must yield 0.875) and that correct fertility groups receive lower loss.

## Counting post-processing

Application inference uses class-agnostic NMS at IoU 0.7 so a single physical pollen grain cannot survive as multiple class-specific detections. The winning four-class label is retained, then `typical + stain + circle` is reported as sterile. Detector mAP remains the standard class-aware validation metric for comparability.

The confidence threshold is selected using only validation images and is frozen before independent testing. The independent test set must not influence architecture, loss, resolution or threshold selection.
