# Fertility-aware auxiliary distillation (FAD): method specification

## Purpose

The detector must retain four expert-auditable outputs (`fertile`, `typical`, `stain`, and `circle`), while the breeding endpoint primarily depends on the pooled fertile-versus-sterile decision. FAD introduces a binary fertility task during training and transfers its group-level knowledge into the ordinary four-class detection head. The auxiliary branch is then removed, so deployment complexity is unchanged.

## Training architecture

Let the retained P3 and P4 feature maps be \(F_l\), where \(l\in\{3,4\}\). The ordinary detection head predicts box distributions and four class logits

\[
z_i=(z_{i,f},z_{i,t},z_{i,s},z_{i,c})
\]

at anchor location \(i\). A lightweight training-only head predicts two logits

\[
a_i=(a_{i,f},a_{i,u}),
\]

where \(u\) denotes the union of the three sterile categories. The auxiliary layers are aligned spatially with the main P3/P4 detection grids.

## Biologically grouped targets

Task-aligned soft targets from the ordinary detector are grouped as

\[
y_{i,f}=y_{i,0},
\qquad
y_{i,u}=\max(y_{i,1},y_{i,2},y_{i,3}).
\]

The auxiliary head is optimized with binary cross entropy over the aligned grids:

\[
L_{aux}=\frac{\sum_i BCE(a_i,[y_{i,f},y_{i,u}])}{\sum_i\sum_k y_{i,k}}.
\]

Background locations therefore supervise both auxiliary logits toward zero, while foreground locations learn the biologically meaningful coarse category.

## Group probabilities reconstructed from the four-class head

The fertile group uses \(z_{i,f}\). Because the main detector uses independent sigmoid class outputs, the probability of the sterile union is

\[
p_{i,u}=1-\prod_{k\in\{t,s,c\}}(1-\sigma(z_{i,k})).
\]

For numerical stability, its logit is computed from

\[
\log p_{none}=\sum_k\log\sigma(-z_{i,k}),
\]

\[
z_{i,u}=\log(1-\exp(\log p_{none}))-\log p_{none}.
\]

The grouped main-head logits are \(g_i=(z_{i,f},z_{i,u})\).

## Foreground quality-weighted distillation

The auxiliary distribution acts as an online teacher and is detached in the distillation path:

\[
q_i^{teacher}=softmax(a_i/T),
\qquad
q_i^{student}=softmax(g_i/T).
\]

Only task-aligned foreground locations are distilled. Let \(w_i=\sum_k y_{i,k}\) denote assignment quality. The distillation term is

\[
L_{FAD}=T^2\frac{\sum_{i\in FG}w_i KL(q_i^{teacher}\Vert q_i^{student})}{\sum_{i\in FG}w_i}.
\]

This foreground and quality restriction prevents the much larger background set or weakly matched locations from dominating fertility transfer.

## Total training objective

The selected model retains the ordinary box, DFL, four-class classification, and logical hierarchy objectives. Its complete objective is

\[
L=L_{box}+\lambda_{dfl}L_{DFL}+L_{4cls}
+\lambda_hL_{hier}+\lambda_aL_{aux}+\lambda_kL_{FAD}.
\]

The fixed FAD settings are:

- hierarchy gain \(\lambda_h=0.5\);
- auxiliary gain \(\lambda_a=0.5\);
- distillation gain \(\lambda_k=0.25\);
- temperature \(T=2.0\).

These values were fixed for the three-seed replication. The independent comparison set was not used to modify them.

## Clean deployment conversion

After training, every shape-compatible tensor belonging to the main P3/P4 hierarchy architecture is transferred into a clean model without the auxiliary head. The conversion transferred 793 of 793 required clean-model tensors. The packaged model has:

- 1,743,966 parameters;
- 12.6945792 GFLOPs at 960 px;
- no auxiliary fertility layers in the inference graph;
- four output classes in the original order;
- SHA-256 `9b1f301b48b9bf6fea98cf1326a0e4f7ae2aea6d3cbadd9728e743bed4d87b83`.

Consequently, FAD increases training cost slightly but adds no deployment parameter, FLOP, or architectural latency cost.

## Empirical interpretation

Across seeds 42, 3407, and 20260714, FAD improved binary macro-F1, fertile count NMAE, sterile count NMAE, total count NMAE, fertility-rate MAE, and fertility-rate R-squared. It reduced development-set four-class mAP50-95 by 1.58% relative to the preceding P3/P4 hierarchy model. This is an application-oriented trade-off rather than universal dominance.

On the frozen 30-image independent comparison, FAD improved binary macro-F1, sterile and total count NMAE, fertility-rate MAE, mAP50, and mAP50-95. Fertile count NMAE worsened from 1.9355% to 2.5806%. All of these outcomes should be reported.

## Paper claim boundary

The contribution should be described as an inference-cost-free, biologically grouped auxiliary self-distillation strategy for dense fertility detection. It should not be described as conventional offline teacher-student compression because no external large teacher is used. It should also not be claimed to improve every four-class detector metric.
