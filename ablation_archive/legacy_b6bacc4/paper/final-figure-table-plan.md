# PollenHier-YOLO final figure and table plan

This plan separates the main manuscript from supplementary evidence. Only experimentally supported modules should appear as final components. Rejected candidates must be identified as ablations rather than described as contributions.

## Main-text figures

### Fig. 1. Study workflow and experimental boundaries

Use a horizontal vector workflow with five stages: rice material and I2-KI staining; microscopy and four-class annotation; image-level development/independent split; model development using development data only; locked independent evaluation and interactive reporting. Mark the independent set with a lock icon and explicitly state that it was not used for architecture, threshold, or checkpoint selection.

### Fig. 2. Biological categories and dataset characteristics

Use six panels:

- (a) equal-size representative crops of fertile, typical sterile, stain sterile, and round sterile pollen;
- (b) class counts as a bar chart with exact counts above bars;
- (c) instances per image as a violin plus individual points;
- (d) resized box width-height hexbin plot at 960 px;
- (e) box area by class on a log scale;
- (f) nearest-neighbour distance or overlap distribution to document crowding.

All representative crops must use the same scale and include a scale bar. Do not use the existing pie chart as the principal class-distribution figure.

### Fig. 3. Proposed architecture and training-only fertility-aware distillation

This is the central method figure. Draw the retained YOLOv13 backbone/HyperACE context in grey, P3/P4 prediction paths in green, and the removed P5 output as a dashed pale block. In a training-only shaded region, draw the two-scale binary fertility auxiliary head. Show four-class logits being grouped by a logical-OR operation into fertile and sterile probabilities, foreground-quality-weighted distillation from the detached auxiliary distribution, and the standard box/DFL losses. A second small panel must show the clean deployment graph after the auxiliary head is stripped. Annotate tensor strides and state that deployment parameters and FLOPs are unchanged by the auxiliary branch.

### Fig. 4. Geometry-driven scale selection and progressive ablation

Use two panels:

- (a) object-size distribution overlaid with P2/P3/P4/P5 stride bands or effective grid-cell sizes;
- (b) paired dot plot for native P3/P4/P5, P2/P3/P4, P3/P4, P3/P4 plus hierarchy loss, and P3/P4 plus hierarchy and FAD.

The paired plot should show fertility-rate MAE, binary macro-F1, mAP50-95, parameters, and GFLOPs as aligned small multiples. Show every seed as a point and connect equal seeds; do not show only the best run.

### Fig. 5. Accuracy-efficiency comparison

Create a two-panel Pareto plot. Panel (a): GFLOPs versus binary macro-F1. Panel (b): measured RTX 3070 latency versus fertility-rate MAE. Bubble area may encode parameter count, but include a legend and cap the visual range. Compare native YOLOv13n, the selected variants, and same-protocol lightweight detectors. A method is Pareto efficient only if no other method is both more accurate and cheaper.

### Fig. 6. Independent-set sample-level performance

Use four panels based on the frozen final model:

- predicted versus reference fertile count;
- predicted versus reference sterile count;
- predicted versus reference total count;
- predicted versus reference fertility percentage.

Use an identity line, one point per image, bootstrap 95% confidence bands, and report MAE/NMAE and R-squared inside each panel. Do not pool pollen grains across images for this analysis.

### Fig. 7. Agreement with human observers and ImageJ

Use Bland-Altman plots for total count and fertility percentage, plus a compact forest/dot plot of observer coefficient of variation and ICC. The reference must be defined in the Methods (for example, three-observer consensus). Display mean bias and 95% limits of agreement. Do not interpret correlation alone as agreement.

### Fig. 8. Qualitative detection and failure analysis

Use rows for dense fields, sparse fields, touching pollen, uneven staining, debris/air bubbles, and rare round-sterile pollen. Columns should be reference, native YOLOv13n, and final model. Add enlarged callouts for false negatives, duplicates, and fertile/sterile group errors. Four-class subtype errors that preserve the sterile parent should be visually distinguished from biologically consequential fertile/sterile errors.

### Fig. 9. High-throughput software workflow

Show one clean Chinese or English interface screenshot with image upload, four-class boxes, manual box correction, counts, fertility percentage, and exported report. Include a small sequence diagram from image input to model inference, editable review, and Excel/PDF output. Keep this figure after the model and validation evidence.

## Main-text tables

### Table 1. Dataset and partition composition

Report images, biological materials if available, total instances, four class counts and percentages, instances per image, native resolution, and development/validation/independent allocation. State explicitly that splitting was image-level and that the independent set was locked.

### Table 2. Reproducible experimental settings

Report software versions, GPU, pretrained checkpoint, input size, optimizer, learning-rate schedule, epochs, patience, batch size, augmentation, confidence/NMS policy, max detections, three fixed seeds, and model-selection rule. Separate A100 training hardware from RTX 3070 deployment benchmarking.

### Table 3. Detection-scale and architecture ablation

Include native P3/P4/P5, P2/P3/P4, P3/P4, and any tested architectural candidates. Columns: parameters, GFLOPs at 960 px, mAP50, mAP50-95, binary macro-F1, fertile/sterile/total NMAE, fertility-rate MAE, and measured latency where available.

### Table 4. Loss and training-strategy ablation

Include flat four-class loss, hierarchy loss, fertility-rate consistency loss, NWD/localization candidates, FAD, and the final combination. Report the same primary application metrics first. Mark rejected variants and preserve negative results.

### Table 5. Three-seed paired comparison

For native YOLOv13n, the prior P3/P4 hierarchy model, and the final model, report every seed and mean plus or minus sample SD. Add paired final-minus-reference deltas. Do not compare a best proposed seed against a worst baseline seed and do not claim a reliable p-value from only three seeds.

### Table 6. Same-protocol comparison with lightweight detectors

Retrain every comparator on the same split and input size. Report initialization, parameters, GFLOPs, mAP50-95, binary macro-F1, fertility-rate MAE, total-count NMAE, FP32 latency, FP16 latency, and peak GPU memory. Identify values measured by this study rather than copied from papers.

### Table 7. Locked independent-set results

Report four-class detection metrics as secondary outcomes and fertile/sterile/total count errors plus fertility-rate MAE/RMSE/R-squared as primary outcomes. Add bootstrap 95% confidence intervals. If the current independent set has already been examined during development, call it an independent comparison set rather than a strictly blind test set.

### Table 8. Human, ImageJ, and model agreement

Report mean counting time, count/fertility bias, MAE, coefficient of variation, ICC with confidence interval, and Bland-Altman limits of agreement for each method or observer. State the number and expertise of observers.

### Table 9. Deployment benchmark

Report checkpoint size, parameters, GFLOPs, preprocessing, model-only inference, NMS, total end-to-end latency, FPS, batch size, precision, warm-up iterations, measured iterations, and RTX 3070 power mode/software stack. Do not infer Jetson performance from RTX or A100 measurements.

## Supplementary items

- Fig. S1: annotation rules and ambiguous examples;
- Fig. S2: all training curves for all seeds;
- Fig. S3: threshold and NMS sensitivity surfaces using validation data only;
- Fig. S4: four-class and grouped binary confusion matrices;
- Fig. S5: per-class precision-recall curves;
- Fig. S6: additional qualitative failures;
- Table S1: per-image independent predictions and errors;
- Table S2: checkpoint-transfer mapping and tensor coverage;
- Table S3: rejected module configurations and exact hyperparameters;
- Table S4: complete software/package versions;
- machine-readable CSV files and plotting scripts for every quantitative figure.

## Drawing and reporting rules

- Export diagrams as SVG/PDF and raster microscopy panels at no less than 300 dpi.
- Use one colour-blind-safe palette consistently; keep fertile and pooled sterile colours fixed in all figures.
- Use the same sans-serif font and final printed font size of at least 7-8 pt.
- Captions must define abbreviations, sample size, error bars, and whether data are validation or independent.
- Display individual observations whenever sample size is small; bars alone are insufficient.
- Prefer confidence intervals and effect sizes over decorative significance stars.
- Generate all quantitative figures from saved CSV/JSON files with version-controlled scripts.
