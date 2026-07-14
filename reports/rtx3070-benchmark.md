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
