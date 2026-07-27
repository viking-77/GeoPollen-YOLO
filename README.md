# GeoPollen-YOLO

GeoPollen-YOLO is an auditable four-class detector for rice-pollen fertility phenotyping. The
published release is the **P3-only detector trained with fertility-aware auxiliary distillation
(FAD), seed 3407**. FAD is used only during training; the frozen deployment checkpoint contains a
standard single-scale `Detect` head.

## Frozen release

| Property | Value |
|---|---|
| Release | `geopollen-yolo-p3-fad-seed3407` |
| Base source commit | `b6bacc43f78be784f007d8c30b7ca243f143448a` |
| Prediction scale | P3 only, stride 8 |
| Input size | 960 pixels |
| Confidence / NMS IoU | 0.46 / 0.70 |
| Classes | fertile, typical sterile, stain sterile, round sterile |
| Fused parameters | 1,487,257 |
| GFLOPs at 960 pixels | 10.849536 |
| Checkpoint SHA-256 | `b3b7b5cf5af851fbd233350f9d2985cb033c2537a55c1d4cf710065daa1fb995` |

The checkpoint is stored at
`artifacts/models/geopollen-yolo-p3-fad-seed3407.pt`. Its deployment settings and validation
metrics are frozen in `artifacts/models/current.json`.

## Repository layout

- `yolov13-main/`: YOLOv13/Ultralytics core at the experiment base commit.
- `configs/experiments/geopollen-yolo-p3-fad-seed3407.yaml`: portable release training schedule.
- `configs/models/yolov13n-p3-only-fad.yaml`: training graph with the auxiliary FAD head.
- `configs/models/yolov13n-p3-only-hier.yaml`: clean P3-only deployment graph.
- `splits/fold_0/`: portable 80/20 development split manifests.
- `scripts/run_release.py`: seed-3407 training, FAD stripping, evaluation and provenance capture.
- `scripts/verify_release.py`: checkpoint hash and architecture verification.
- `provenance/`: original A100 files, environment locks, hashes and result evidence.
- `ablation_archive/controls_20260726/`: isolated EMA, NWD, SMDG and related Fig. 9 controls.

The controls archive is not imported or called by the default release workflow.

## Installation

The training environment used Python 3.11.13, PyTorch 2.2.2+cu121, torchvision 0.17.2+cu121 and
Ultralytics 8.3.63.

```bash
conda env create -f environment.yml
conda activate geopollen-yolo
python -m pip install --no-deps --editable yolov13-main
python -m pip check
```

The exact A100 package snapshots are retained in `provenance/environment/`. The editable path in
the historical pip freeze is intentionally not used by the portable installation instructions.

## Dataset layout

Images are not distributed in this repository. Place the 100 development images and YOLO labels
as follows:

```text
dataset/
├── images/
│   ├── 1.jpg
│   └── ...
└── labels/
    ├── 1.txt
    └── ...
```

The original data-file hashes are in `provenance/dataset_sha256.txt`. Cached `.npy` files are
optional; image and label files are the authoritative inputs. Verify a supplied dataset from the
repository root with:

```bash
sha256sum --check provenance/dataset_sha256.txt
```

The manifest also records deterministic disk-cache files generated on the A100. If those cache
files are absent, verify the `.jpg` and `.txt` entries or regenerate the cache during training.

## Verify and run inference

```bash
python scripts/verify_release.py
```

Programmatic inference uses the frozen manifest:

```python
from pathlib import Path
from pollen_yolo.inference import PollenDetector

detector = PollenDetector.from_manifest(Path("artifacts/models/current.json"))
prediction = detector.predict("example.jpg")
print(prediction.counts.to_api_dict())
```

For CPU inference, set `device` to `cpu` and `half` to `false` in a local copy of the manifest.

## Reproduce training

Training requires the dataset layout above and an NVIDIA GPU:

```bash
python scripts/run_release.py --device 0
```

The runner:

1. verifies that commit `b6bacc4` is an ancestor of the checkout;
2. verifies the pretrained checkpoint hash;
3. requires exactly 24 explicitly remapped tensors;
4. trains only seed 3407 with the recorded 300-epoch schedule;
5. removes the FAD auxiliary head;
6. regenerates detection and phenotype-level evaluations; and
7. records source, configuration, split, environment and checkpoint hashes.

It refuses to silently reuse an existing run. `--reuse-existing` must be supplied explicitly after
the run directory has been inspected.

## Tests

```bash
python -m unittest discover -s tests -v
python scripts/verify_release.py
git diff --check
```

The final A100 release audit completed all 35 tests successfully.

## Provenance

The original training command, A100-relative configuration, raw result files and exact source
hashes are documented in `provenance/README.md`. The deployable checkpoint is a byte-identical copy
of the frozen A100 artifact. The raw training checkpoint with the FAD auxiliary head is deliberately
not distributed because it is not the deployment model.

## License

This repository is distributed under the GNU Affero General Public License v3.0. It contains a
modified Ultralytics/YOLOv13 codebase; upstream copyright and license notices are retained.
