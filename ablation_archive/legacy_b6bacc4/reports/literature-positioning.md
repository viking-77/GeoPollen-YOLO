# Literature positioning and evaluation implications

Checked: 2026-07-14

## Closest pollen-viability and pollen-counting studies

1. **PollenDetect (Plant Phenomics, 2022).** The system adapts YOLOv5 to small-target viable/nonviable pollen detection, compares counting against manual counts, reports class-wise counting relationships using R², and reports a reduction from about 3 minutes of manual work to about 1 second per image. Its cross-plant evaluation used 10 images per plant. This is the closest functional precedent for our fertile-versus-sterile application, but our work retains four rice-pollen morphologies and explicitly optimizes/evaluates the downstream fertility percentage.  
   Source: [PollenDetect full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653958/)

2. **DeepPollenCount (Aerobiologia, 2024).** Swin-Transformer-YOLOv5 is compared with common YOLO models using precision, recall, F1, mAP50 and mAP50–95, and predicted counts are compared with manual counting across different pollen densities and plant species. This supports reporting both detector metrics and count-level validity.  
   Source: [DOI 10.1007/s10453-024-09828-8](https://doi.org/10.1007/s10453-024-09828-8)

3. **Quantitative microscopy methods for pollen viability (Plant Methods, 2020).** Fiji and CellProfiler counts reached per-image R² values near 0.99 against manual counting, but Bland–Altman analysis still exposed increasing undercount and heteroscedasticity at larger counts. Therefore correlation alone is insufficient for a method-replacement claim.  
   Source: [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7648740/)

4. **Rice pollen image analysis (Chilean Journal of Agricultural Research, 2011).** Automated rice-pollen viability was evaluated using coefficient of variation for precision and absolute deviation from manual counting for accuracy. This directly supports including inter-observer CV and absolute/normalized errors in the proposed human-versus-ImageJ-versus-model experiment.  
   Source: [Journal article](https://www.scielo.cl/scielo.php?pid=S0718-58392011000100002&script=sci_arttext)

## Computers and Electronics in Agriculture positioning

A recent open-access CEA object-detection paper explicitly compares Params, FLOPs, mAP and FPS, identifies the inference acceleration context for FPS, and motivates the selected YOLO variant through the accuracy/complexity/throughput balance. It also reports the training GPU and software version. This supports our decision to report:

- parameters and FLOPs at the actual evaluation input size;
- detector accuracy and application-level counting/fertility accuracy;
- batch-1 FP32 and FP16 latency/FPS after warm-up on the RTX 3070 Laptop GPU;
- model-only and end-to-end latency separately;
- hardware, software, precision, input size, confidence, NMS IoU and `max_det` with every speed result.

Source: [Deep learning-based UAV framework for automated morphological and growth analysis of feedlot cattle, CEA 245 (2026) 111559](https://repositorio.usp.br/directbitstream/17d15ef1-5e0e-41a8-84a2-98d420caa0d8/3292171.pdf)

## Consequences for this project

- Keep four output classes, but pre-register fertile-versus-sterile detection, fertile/sterile/total count errors and fertility-rate error as the primary application outcomes.
- Report four-class mAP transparently because rare `circle` performance is a known trade-off, even though the three sterile subclasses are biologically pooled for the primary decision.
- Select the confidence threshold only on the validation set and freeze it before the independent test set.
- On independent images, compare the model, ImageJ and three human observers using MAE/RMSE/NMAE, R², Bland–Altman bias and limits of agreement, CV and ICC.
- Report all fixed-seed runs as mean ± standard deviation; do not compare the weakest baseline run with the strongest proposed run.
