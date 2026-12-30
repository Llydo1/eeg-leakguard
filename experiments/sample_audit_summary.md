# Sample Audit Summary (`SYNTHETIC_EEG_BENCHMARK_DEMO`)

- **Data source**: `SYNTHETIC_EEG_BENCHMARK_DEMO` (seed `42`, `128.0 Hz`, `600` windows)
- **Schema / Package**: `1.0.0` / `0.1.0` | Naive split status: `fail` (exit `2`) | Clean split: `pass` (exit `0`)

## Splits & Window Overlap
| Protocol | Status | Exit | Temporal-Gap Viol. | Interval Overlaps | Guard-Band Viol. |
| --- | :---: | :---: | :---: | :---: | :---: |
| Naive random | `fail` | `2` | 100 | 310 | 263 |
| Subject-grouped | `pass` | `0` | 0 | 0 | 0 |

## Guard-Band Sensitivity (Real Ridge Classifier, 60/40 Split)
| Guard (s) | Affected (%) | Surviving | Surviving Acc. |
| :---: | :---: | :---: | :---: |
| 0.0 | 5.0% | 228 | 0.7588 |
| 2.0 | 10.0% | 216 | 0.7454 |
| 5.0 | 20.0% | 192 | 0.7135 |
| 10.0 | 30.0% | 168 | 0.6845 |
| 20.0 | 55.0% | 108 | 0.5556 |
| 30.0 | 80.0% | 48 | 0.2500 |

## Subject-Aware Calibration (`n_bins=10`, 70/30 Cohort Ratio)
- Before scaling: `pooled_ece=0.0983`, `subject_macro_ece=0.2778`, `gap=0.1795`
- Val-only temperature scaling (`T*=2.2889`): `val_nll 1.0812 -> 0.9397`, `test_pooled_ece 0.0983 -> 0.0916`, `test_macro_ece 0.2778 -> 0.2026`

## High-Dimensional OOD (`p=140 > n_train=100`)
| Scorer | AUROC | AUPRC | FPR@95TPR |
| --- | :---: | :---: | :---: |
| Mahalanobis (Ledoit-Wolf) | 0.9944 | 0.9954 | 0.0167 |
| kNN (L2, normalized, k=10) | 0.8400 | 0.8214 | 0.5833 |
| kNN (cosine, normalized, k=10) | 0.8400 | 0.8214 | 0.5833 |
| MSP (logits) | 0.5242 | 0.5072 | 0.9750 |
