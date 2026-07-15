# RTX 3070 Laptop GPU benchmark

## Protocol

- Device: NVIDIA GeForce RTX 3070 Laptop GPU, 8192 MiB, Windows driver 576.80 through WSL2.
- Runtime: Python 3.11.13, PyTorch 2.2.2+cu121, cuDNN 8.9.2, Ultralytics 8.3.63.
- Input: batch 1, 960 x 960; the same 20 fold-0 validation images for both models.
- Application post-processing: class-agnostic NMS, IoU 0.70, maximum 1000 detections.
- Timing: 50 warm-up iterations, 200 measured iterations per trial, three trials.
- `model-only` uses CUDA events around the network forward pass. `end-to-end` uses wall time around image loading, preprocessing, network inference and NMS.
- Confidence thresholds are the validation-selected operating points: 0.47 for baseline and 0.45 for the final model.

## Results

| Precision | Model | Model latency (ms) | Model FPS | End-to-end latency (ms) | End-to-end FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | YOLOv13n baseline | 30.779 | 32.489 | 118.627 | 8.430 |
| FP16 | P3/P4 hierarchy (final) | 27.778 | 35.999 | 114.556 | 8.729 |
| FP32 | YOLOv13n baseline | 26.669 | 37.497 | 112.468 | 8.891 |
| FP32 | P3/P4 hierarchy (final) | 26.730 | 37.411 | 113.432 | 8.816 |

Relative to the baseline, the final model improves FP16 model-only FPS by 10.80% and end-to-end FPS by 3.55%. FP32 throughput is effectively unchanged: -0.23% model-only and -0.85% end-to-end, both smaller than run-to-run variation.

The validation set contains both 1280 x 960 and 5480 x 3648 source images. Consequently, image decoding and resizing dominate some end-to-end samples, while model-only timing isolates the architectural change. FP16 is the recommended deployment mode for this PyTorch/RTX configuration. FP32 being faster than FP16 for the baseline must be retained as an empirical result: for this small attention-based model in eager PyTorch, FP16 kernel and conversion overhead can offset Tensor Core gains.

Raw measurements are stored in `reports/benchmark/`.

## FAD deployment verification and strict rerun

The fertility-aware auxiliary distillation branch is removed when the training checkpoint is converted to the clean deployment checkpoint. The deployed FAD model therefore has the same P3/P4 hierarchy graph, 1,743,966 parameters, and 12.6946 GFLOPs as the preceding P3/P4 hierarchy model.

An initial same-graph A/B test used the same 16 images and identical batch-1 FP16 settings. The preceding P3/P4 hierarchy model measured 25.827 ms (38.719 FPS) model-only and 53.324 ms (18.753 FPS) end-to-end; FAD measured 25.415 ms (39.347 FPS) and 52.334 ms (19.108 FPS), respectively. The approximately 1-2% differences are within practical timing and NMS variation and are interpreted as no FAD-associated latency penalty.

For the final native-baseline comparison, both models were rerun consecutively without the Flask service on the same original 20-image benchmark set, using 50 warm-up iterations and three trials of 200 measurements:

| Precision | Model | Model latency (ms) | Model FPS | End-to-end latency (ms) | End-to-end FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | Native YOLOv13n rerun | 28.425 | 35.180 | 115.555 | 8.654 |
| FP16 | P3/P4 hierarchy + FAD | 26.624 | 37.561 | 111.869 | 8.939 |

Relative to native YOLOv13n in this strict rerun, the clean FAD deployment model reduced model-only latency by 6.34%, increased model-only FPS by 6.77%, reduced end-to-end latency by 3.19%, and increased end-to-end FPS by 3.29%. The architecture also reduces parameters by 28.78% and FLOPs at 960 px by 9.08%.

The raw strict-rerun files are `fad-rtx3070-fp16-20image.json` and `native-rtx3070-fp16-20image-rerun.json` in `reports/benchmark/`.
