# Reproducible Biosignal Audit Demo (`experiments/`)

This directory contains a fast, self-contained, CPU-only benchmark script demonstrating all four core audit modules of `eeg-leakguard` using **only** `numpy`, `scipy`, and `eeg_leakguard` (no `scikit-learn`, `mne`, or `torch` required).

> **Data Provenance Notice**: Default output is tagged `data_source = "SYNTHETIC_EEG_BENCHMARK_DEMO"`. It uses deterministic synthetic 1/f + alpha (10 Hz) / beta (18 Hz) oscillatory signals (`--seed 42`) rather than patient recordings. No raw biosignal binaries or private clinical data are stored in this repository.

## Running the Demo

```powershell
# PowerShell
$env:PYTHONPATH="src"; python experiments/run_biosignal_audit_demo.py --out experiments/sample_audit_report.json
```

```bash
# POSIX shell
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py --out experiments/sample_audit_report.json
```

The script completes in under one second (`0.1843 s` on the recorded run), verifies strict RFC-8259 round-trip loading via `AuditReport.from_json()`, asserts zero accidental imports of `sklearn`/`mne`/`torch`, and writes [`sample_audit_report.json`](sample_audit_report.json) (`39,761 bytes`, schema version `1.0.0`, package version `0.1.0`).

### Auditing Real OpenNeuro `CC0` BIDS Metadata

To audit derived metadata CSV/TSV tables from public `CC0` EEG datasets—such as OpenNeuro `ds003969` (*Meditation vs thinking task*, `doi:10.18112/openneuro.ds003969.v1.0.0`) or `ds004504` (*AD/FTD/Healthy resting-state EEG*, DataCite-resolved `doi:10.18112/openneuro.ds004504.v1.0.8`; latest OpenNeuro snapshot `1.0.9`)—pass `--bids-metadata`:

```bash
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py \
  --bids-metadata path/to/derived_epochs_metadata.csv \
  --guard-band 2.0 \
  --min-temporal-gap 5.0 \
  --out bids_audit_report.json
```

Expected columns: required `split`, plus optional `subject`, `session`, `block`, `start`, `end`, and `label`. For `MNE-Python` `Epochs` objects, use `eeg_leakguard.from_mne_epochs(epochs)` directly (see [`docs/quickstart.md`](../docs/quickstart.md)).

## Measured Results (`sample_audit_report.json`, `--seed 42`)

All numbers below are copied verbatim from [`sample_audit_report.json`](sample_audit_report.json) (`data_source = "SYNTHETIC_EEG_BENCHMARK_DEMO"`, `runtime_seconds = 0.1843`).

### 1. Split Integrity & Window Overlap (`splits`, `overlap`)

Dataset: 12 synthetic subjects, 8 channels, 32 Hz sampling rate, 80 s recording per subject, 4.0 s sliding windows with 2.0 s stride (50% overlap; 468 windows total), `min_temporal_gap = 5.0 s`, `guard_band = 2.0 s`.

| Split Strategy | Status | `exit_code` | Subject / Session / Block Overlap Pairs | Temporal-Gap Violations | Interval Overlaps | Guard-Band Violations | Exact / Near Duplicates |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive random epoch split (`327/70/71`) | `fail` | `2` | `3 / 3 / 3` | `446` (`min_gap = 2.0 s`) | `228` (`min_signed_gap = -2.0 s`) | `218` | `0 / 0` (`max_cos = 0.886947`) |
| Clean subject-grouped split (`312/78/78`) | `pass` | `0` | `0 / 0 / 0` | `0` | `0` | `0` | `0 / 0` |

### 2. Guard-Band Sensitivity Curve (`audit_guard_band_curve`)

Evaluated on a contiguous within-subject temporal split (`start < 44.0 s` train, `>= 44.0 s` test across 12 recordings; 204 test windows) with synthetic binary predictions:

| Guard Band (s) | Violating Pairs | Affected Test Windows | Fraction Affected | Surviving Test Windows | Surviving Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `12` | `12` | `0.0588` | `192` | `0.9219` |
| `2.0` | `36` | `24` | `0.1176` | `180` | `0.9222` |
| `5.0` | `120` | `48` | `0.2353` | `156` | `0.9231` |
| `10.0` | `252` | `72` | `0.3529` | `132` | `0.9242` |
| `20.0` | `792` | `132` | `0.6471` | `72` | `0.9028` |
| `30.0` | `1632` | `192` | `0.9412` | `12` | `0.8333` |

### 3. Subject-Aware Calibration & Validation-Only Temperature Scaling (`calibration`)

Cohort: 2 dominant well-calibrated subjects contributing `280` epochs each (`560 / 800 = 70.0%`) and 10 overconfident minority subjects contributing `24` epochs each (`240 / 800 = 30.0%`), 3 classes, 15 uniform bins, `max_pooled_macro_gap = 0.05`.

- **Before scaling**: `pooled_ece = 0.137424`, `subject_macro_ece = 0.381427` (`std = 0.128780`, `min = 0.169455`, `max = 0.581380`), `pooled_vs_macro_gap = 0.244003` -> emits **`CALIBRATION_POOLED_MACRO_DIVERGENCE`** warning; `brier_score = 0.435641`, `nll = 0.929491`.
- **Validation-only `TemperatureScaler`** (`fit_split = "val"`, `T* = 3.362411`, `converged = true`):
  - `val_nll`: `1.290853` -> `0.956604` (non-increasing guarantee satisfied)
  - `test_subject_macro_ece`: `0.381427` -> `0.260629`
  - `test_pooled_ece`: `0.137424` -> `0.290081`
  - `test_nll`: `0.929491` -> `0.896010`
  - `test_brier`: `0.435641` -> `0.525765`
  - `test_top1_accuracy`: `0.74625` -> `0.74625` (strictly unchanged)

Notice how global scaling driven by minority-heavy validation error sharply reduces `subject_macro_ece` and `test_nll` while raising `pooled_ece`, illustrating why pooled calibration alone masks unequal-epoch subject risk.

### 4. High-Dimensional (`p > n`) Train-Only OOD Detection (`ood`)

Embeddings: `p = 192` features, `n_train = 120` ID training samples (strictly singular MLE covariance), `n_id_test = 120`, `n_ood_test = 120`; OOD simulates orthogonal electrode-artifact shifts. Conventions: `score_direction = "higher_is_ood"`, `fpr95_definition = "fpr_ood_at_95_tpr_id"`, `fit_split = "train"`.

| Scorer | `feature_dim` | `shrinkage_alpha` | AUROC | AUPRC | FPR@95TPR |
| --- | :---: | :---: | :---: | :---: | :---: |
| `MSP (logits)` | `2` | — | `0.457639` | `0.476216` | `0.975000` |
| `kNN (cosine, k=10)` | `192` | — | `0.540764` | `0.544577` | `0.916667` |
| `kNN (L2, unnormalized, k=10)` | `192` | — | `0.820903` | `0.801556` | `0.725000` |
| `Mahalanobis (Ledoit-Wolf)` | `192` | `0.280378` | `0.944306` | `0.950806` | `0.266667` |

## Deterministic Input Fingerprints (SHA-256 Prefix)

- `synthetic_eeg_windows`: `48a95978e9b9...`
- `synthetic_cal_test_logits`: `30f1cd040550...`
- `synthetic_ood_train_embeddings`: `e3518b3532d8...`
