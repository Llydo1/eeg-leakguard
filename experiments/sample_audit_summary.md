# Sample Audit Summary (`SYNTHETIC_EEG_BENCHMARK_DEMO`)

- **Data source**: `SYNTHETIC_EEG_BENCHMARK_DEMO` (seed `42`, `128.0 Hz`, `600` windows)
- **Schema / Package**: `1.0.0` / `0.1.0` | Naive split status: `fail` (exit `2`) | Clean split: `pass` (exit `0`)

## Splits & Window Overlap
| Protocol | Status | Exit | Temporal-Gap Viol. | Interval Overlaps | Guard-Band Viol. |
| --- | :---: | :---: | :---: | :---: | :---: |
| Naive random | `fail` | `2` | 537 | 269 | 268 |
| Subject-grouped | `pass` | `0` | 0 | 0 | 0 |

## Guard-Band Sensitivity (Real Ridge Classifier, 60/40 Split)
| Guard (s) | Affected (%) | Surviving | Surviving Acc. |
| :---: | :---: | :---: | :---: |
| 0.0 | 5.0% | 228 | 0.7281 |
| 2.0 | 10.0% | 216 | 0.7269 |
| 5.0 | 20.0% | 192 | 0.7188 |
| 10.0 | 30.0% | 168 | 0.7381 |
| 20.0 | 55.0% | 108 | 0.7500 |
| 30.0 | 80.0% | 48 | 0.7292 |

## Subject-Aware Calibration (`n_bins=10`, 70/30 Cohort Ratio)
- Before scaling: `pooled_ece=0.1116`, `subject_macro_ece=0.2824`, `gap=0.1708`
- Val-only temperature scaling (`T*=2.3564`): `val_nll 1.1032 -> 0.9577`, `test_pooled_ece 0.1116 -> 0.0927`, `test_macro_ece 0.2824 -> 0.1874`

## High-Dimensional OOD (`p=140 > n_train=100`)
| Scorer | AUROC | AUPRC | FPR@95TPR |
| --- | :---: | :---: | :---: |
| Mahalanobis (Ledoit-Wolf) | 0.9940 | 0.9944 | 0.0417 |
| kNN (unit-norm L2/Cosine, k=10) | 0.8633 | 0.8549 | 0.5667 |
| kNN (unnormalized L2, k=10) | 0.8675 | 0.8201 | 0.5250 |
| MSP (3-class logits, no fit) | 0.5582 | 0.5393 | 0.9167 |
