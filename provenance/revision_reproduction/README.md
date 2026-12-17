# Revision experiments: results and reproduction

| Study | Public evidence |
| --- | --- |
| Matched direct two-class vs. four-class training | [Table S5 archive](../p3_label_scheme_control) |
| Ten matched seed pairs (hierarchy-only vs. full FAD) | [Table S6 archive](../paired_seed_repeatability) |
| One-loss-off FAD controls | [Fig. 8 archive](../fad_component_loss_off) |

These three archives are distinct experiments. They do not alter the released
application or the frozen deployment checkpoint. The original microscopy data,
labels, and deployment checkpoint remain at [Zenodo](https://doi.org/10.5281/zenodo.21766564).

## Verify the results without training

From the repository root:

```sh
python provenance/p3_label_scheme_control/verify_metrics.py
python provenance/paired_seed_repeatability/summarize.py
python provenance/fad_component_loss_off/verify_metrics.py
```

## Recreate the run configuration

Use the repository environment and install the project fork; see the main
README and the [A100 environment snapshots](../environment). Stage the original
development dataset as documented in the main README, with the image and
label paths referenced by the repository's fold-0 split lists. The wrapper
stages a local copy per run, preserving split membership. For the binary
arm only, it maps nonzero class IDs to 1, leaving boxes unchanged.

For the exact loss source identified in the loss-off preflight, in a **separate
research checkout** replace `yolov13-main/ultralytics/utils/loss.py` with the
archived [A100 copy](a100_loss_snapshot/loss.py). Its SHA-256 is
`5bff2339ef37d3afd97157e78e3cd14b34a9c091d9c7961720162aa181300f40`.
The local change relative to the base affects only an optional
fertility-rate-consistency term, which was not enabled in these comparisons.
Original training, checkpoint-stripping and evaluation scripts reside in
[A100 provenance](../a100-original/scripts); the wrapper uses those archived
script bytes. The paired-seed [protocol checksum file](../paired_seed_repeatability/protocol.sha256)
describes the historical A100 paths and source bytes, not relocated public
configs. Three seed pairs in Table S6 are historical, not newly rerun.

```sh
python provenance/revision_reproduction/run_experiment.py label-scheme p3_binary_plain --output /path/to/new-binary-run
python provenance/revision_reproduction/run_experiment.py paired-seed full-fad --seed 122055759 --output /path/to/new-seed-run
python provenance/revision_reproduction/run_experiment.py loss-off no-distillation-loss --output /path/to/new-loss-off-run
```

Add `--prepare-only` to generate the dataset staging files and run config
without starting training. The four loss-off arm names are `full-fad`,
`no-hierarchy-loss`, `no-aux-supervision-loss`, and
`no-distillation-loss`. The other label-scheme arm is `p3_four_plain`;
the other paired-seed arm is `hierarchy-only`. Each training invocation needs
a fresh output directory and the corresponding hardware/software environment.
The wrapper seeds before model construction for the loss-off runs, as used
in their preflight. Numerical equality across environments is not implied.
