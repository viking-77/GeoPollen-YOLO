# Release provenance

The published model is `P3-only + FAD`, seed 3407. The reconstruction is intentionally separated
into the base source, experiment overlay, data identity and frozen artifacts.

The [paired-seed repeatability archive](paired_seed_repeatability/README.md) records the later
comparison of hierarchy-only training and full FAD. It does not change the released checkpoint.

## Source identity

- Base Git commit: `b6bacc43f78be784f007d8c30b7ca243f143448a`
- Branch at training time: `research/pollenhier-v2`
- Training-time Ultralytics source:
  `/home/a100/mystudy/enyolov13/yolov13-main/ultralytics`
- Experiment root:
  `/home/a100/mystudy/pollen_insight_a100_final`
- Python interpreter:
  `/home/a100/mystudy/pollen_insight_a100_final/.conda/envs/enyolov13/bin/python`

The copied Conda environment retained an editable installation pointing to the base repository.
Consequently, the actual training core was commit `b6bacc4`; configurations, the runner, splits
and outputs came from the experiment root.

The one-line `.bool()` change present in the later experiment-root copy of `loss.py` was not loaded
by this run. It affects only the optional fertility-rate-consistency objective, whose gain is zero
in the P3-only + FAD release configuration.

## Frozen artifacts

| Artifact | SHA-256 |
|---|---|
| Clean deployment checkpoint | `b3b7b5cf5af851fbd233350f9d2985cb033c2537a55c1d4cf710065daa1fb995` |
| Raw training checkpoint with FAD head | `5069141a2be926fe8aacb7ff4b394ba87332b6860518341b8864d9eb658f7739` |
| Pretrained YOLOv13n checkpoint | `6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7` |

Only the clean deployment checkpoint and pretrained initialization are distributed.

## Original A100 overlay hashes

| File | SHA-256 |
|---|---|
| `scripts/train.py` | `11f332b7d4d5c118f24538bf91ddea412a09eb3f19cd7434e9640e4368b9b955` |
| `scripts/run_p3only_fad_challenge.py` | `c2c997f9c4f3768f6a6c2bcc38db300737f3195529fe17c397c488bbf7c74e51` |
| `scripts/strip_fertility_aux.py` | `4eaa776357648ce1002c8fe6cc519d5821157a138d8234c1cf7b302a002845b7` |
| `scripts/evaluate_detection.py` | `a32d3d87e3162988d25878863ab642ac6685589ba0e67e5fe70e036a74540032` |
| `scripts/evaluate_application.py` | `3111bfa1f50f21cffdab2b845a67cfb468e6bfda1a88cdc4c0b3160567f66a63` |
| `configs/models/yolov13n-p3-only-fad.yaml` | `c7a3a86c2f992c4ee735be50b5c5697631f0d4692dfb0a00f92806f1733d8fea` |
| `configs/models/yolov13n-p3-only-hier.yaml` | `277b8a88d6c84c8a04a5ff7b7f49d595e2446217d8a244e4404dc0814d10e34a` |
| Original challenge configuration | `bff6f2828fee7c01b34ef0b91165fb13c6accf672bf1a7ec7bfd8cea52b456d4` |
| Original data configuration | `f758345efba6a25d92bd8e90cebe43cca0d1f42d81532ef58cd645a81c2aca6b` |
| Original train split | `12760e5d35891f33134cdba3a30c11ee739148b444a23c15f046d2595ae92f10` |
| Original validation split | `7689e0e516abb833499b1e2d588877ca1f2a63532e468e2176440884ff60d019` |

Byte-identical originals are retained under `provenance/a100-original/`. The default data
configuration and split manifests were rewritten only to remove machine-specific absolute paths.

## Result evidence hashes

| File | SHA-256 |
|---|---|
| `evidence/args.yaml` | `91ec84d03d5170508b71995e73aac0b9934ad7254f40e46fd23245c66d515ef2` |
| `evidence/results.csv` | `0dafc8475a758c4151df54597348e1abf8e4d423e0ad503917fc67162f45bf2c` |
| `evidence/detection.json` | `f8060cf54e5db79c8c1a4d8b08408bdda34f794f5ea52c01dd55a6708ce4111f` |
| `evidence/application_summary.json` | `17b5ab8c7ebee2635ef240c3a79b76b1c14a440ebd90038acc4bdd146da0bd01` |
| `evidence/training_manifest.json` | `f1e88e9fcae521fa741842bc5da275b587f0a4d8141ee308b969cfa6b7391927` |

The original manifest describes the experiment as a post-freeze challenge because that was its
status when run. The repository-level `artifacts/models/current.json` supersedes that historical
role and identifies seed 3407 as the published release.
