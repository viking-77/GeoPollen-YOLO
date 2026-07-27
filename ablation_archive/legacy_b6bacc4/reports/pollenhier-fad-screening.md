# PollenHier seed-42 screening comparison

Frozen reference: `followup-p3p4-remap-hier-fold0-seed42`.

| Experiment | Fertility MAE (pp) | Binary macro-F1 | Sterile NMAE (%) | mAP50-95 | Circle recall | Params | GFLOPs | Admit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| followup-p3p4-remap-hier-fold0-seed42 | 2.1396 | 0.9321 | 6.9189 | 0.5982 | 0.6168 | 1,743,966 | 12.6946 | reference |
| research-p3p4-fad-seed42 | 2.0452 | 0.9326 | 6.5405 | 0.5968 | 0.6355 | 1,743,966 | 12.6946 | yes |

Admission requires improved fertility-rate MAE and binary macro-F1, total-count NMAE growth no larger than 0.25 percentage points, mAP50-95 loss no larger than 0.005, no more than 1.9 M parameters and no more than 13.3 GFLOPs. Sterile-subtype metrics are diagnostic only.

## research-p3p4-fad-seed42

- PASS: fertility_mae_improved
- PASS: binary_macro_f1_improved
- PASS: total_count_nmae_preserved
- PASS: map50_95_preserved
- PASS: parameters_within_budget
- PASS: gflops_within_budget
