# Reproducible Biosignal Audit Demo (`experiments/`)

This directory contains a fast, self-contained, CPU-only benchmark script demonstrating all four core audit modules of `eeg-leakguard` using **only** `numpy`, `scipy`, and `eeg_leakguard` (zero required `scikit-learn`, `mne`, or `torch` imports). An optional offline helper (`plot_demo_figures.py`, using `matplotlib`) renders the 3-panel summary figure from the generated JSON report.

> **Data Provenance Notice**: Default output is tagged `data_source = "SYNTHETIC_EEG_BENCHMARK_DEMO"`. It uses deterministic synthetic `128 Hz` (`64 Hz` Nyquist) 1/f + alpha (`10 Hz`) / beta (`18 Hz`) / gamma (`36 Hz`) multi-channel signals (`--seed 42`), **not** patient recordings. No raw biosignal binaries or private clinical data are stored in this repository.

![3-panel overview of the synthetic EEG audit benchmark](../docs/assets/audit_overview.png)

## Running the Demo & Generating Figures

```powershell
# PowerShell
$env:PYTHONPATH="src"; python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
python experiments/plot_demo_figures.py
```

```bash
# POSIX shell
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
python experiments/plot_demo_figures.py
```

The demo verifies strict RFC-8259 round-trip loading via `AuditReport.from_json()`, confirms zero accidental imports of `sklearn`/`mne`/`torch`, writes pretty-printed [`sample_audit_report.json`](sample_audit_report.json) (schema `1.0.0`, package `0.1.0`), and emits [`sample_audit_summary.md`](sample_audit_summary.md).

### Sample Stdout

```text
exit_code=2 | data_source=SYNTHETIC_EEG_BENCHMARK_DEMO

# Sample Audit Summary (`SYNTHETIC_EEG_BENCHMARK_DEMO`)
- Data source: `SYNTHETIC_EEG_BENCHMARK_DEMO` (seed `42`, `128.0 Hz`, `600` windows)
- Schema / Package: `1.0.0` / `0.1.0` | Naive split status: `fail` (exit `2`) | Clean split: `pass` (exit `0`)
```

### Auditing Real OpenNeuro `CC0` BIDS Metadata

To audit derived metadata CSV/TSV tables from public `CC0` EEG datasets—such as OpenNeuro `ds003969` (*Meditation vs thinking task*, `doi:10.18112/openneuro.ds003969.v1.0.0`) or `ds004504` (*AD/FTD/Healthy resting-state EEG*, `doi:10.18112/openneuro.ds004504`)—pass `--bids-metadata`:

```bash
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py \
  --bids-metadata path/to/derived_epochs_metadata.csv \
  --guard-band 2.0 \
  --min-temporal-gap 5.0 \
  --out bids_audit_report.json
```

Expected columns: required `split`, plus optional `subject`, `session`, `block`, `start`, `end`, and `label`. Group keys use consistent `/` delimiters (`{subject}/{session}/{block}`). For `MNE-Python` `Epochs` objects, see [`docs/quickstart.md`](../docs/quickstart.md).

## Measured Results (`sample_audit_report.json`, `--seed 42`)

Summary values below are rounded to 3–4 decimals; full-precision values are stored in [`sample_audit_report.json`](sample_audit_report.json).

### 1. Split Integrity & Window Overlap (`splits`, `overlap`)

Dataset: 12 synthetic subjects, 8 channels, `128.0 Hz` sampling rate (`64.0 Hz` Nyquist), `102.0 s` stationary AR(1)-correlated recording per subject, `4.0 s` sliding windows with `2.0 s` stride (`50%` overlap; `600` windows total, `50` per subject). Features are Hann-windowed single-sided `rfftfreq` log bandpower across `delta (1–4 Hz)`, `theta (4–8 Hz)`, `alpha (8–12 Hz)`, `beta (15–28 Hz)`, and `gamma (30–45 Hz)` per channel (`40` features). `min_temporal_gap = 5.0 s`, `guard_band = 2.0 s`, near-duplicate check uses `metric = "pearson"` (`threshold = 0.99`, avoiding log-power DC-offset false positives).

| Split Strategy | Status | `exit_code` | Subject / Session / Block Overlap Pairs | Temporal-Gap Violations | Interval Overlaps | Guard-Band Violations | Exact / Near Duplicates |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive random epoch split (`420/90/90`) | `fail` | `2` | `3 / 3 / 3` | `537` (`min_gap = 2.0 s`; 100 examples retained) | `269` (`min_signed_gap = -2.0 s`) | `268` | `0 / 0` (`max_r = 0.9742`) |
| Clean subject-grouped split (`400/100/100`) | `pass` | `0` | `0 / 0 / 0` | `0` | `0` | `0` | `0 / 0` |

Note: total temporal-gap violations (`537`) match total proximity violations (`269` overlapping + `268` non-overlapping guard-band violations).

### 2. Guard-Band Sensitivity Curve (`audit_guard_band_curve`)

Evaluated with a per-subject closed-form ridge linear classifier (`lambda = 2.0`, train-only z-score standardization, `ridge_train_accuracy = 0.9972`, `ridge_test_accuracy_all = 0.7333`) on an exact **60% / 40% contiguous within-subject temporal split** (`30` train / `20` test windows per recording; `240` total test windows) with stationary AR(1)-modulated 1/f background noise and balanced `10 s` state blocks (alternating starting phase across subjects so every guard band stays class-balanced):

| Guard Band (s) | Violating Pairs | Affected Test Windows | Fraction Affected | Surviving Test Windows | Surviving Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `12` | `12` | `5.0%` | `228` | `0.7281` |
| `2.0` | `36` | `24` | `10.0%` | `216` | `0.7269` |
| `5.0` | `120` | `48` | `20.0%` | `192` | `0.7188` |
| `10.0` | `252` | `72` | `30.0%` | `168` | `0.7381` |
| `20.0` | `792` | `132` | `55.0%` | `108` | `0.7500` |
| `30.0` | `1632` | `192` | `80.0%` | `48` | `0.7292` |

### 3. Subject-Aware Calibration & Validation-Only Temperature Scaling (`calibration`)

Cohort: 2 genuinely well-calibrated dominant subjects contributing `420` epochs each (`840 / 1200 = 70.0%`, `ECE`: `0.0413`, `0.0490`) and 6 overconfident minority subjects contributing `60` epochs each (`360 / 1200 = 30.0%`, `ECE`: `0.2931` to `0.4134`). Both `test` (`840/360`) and `val` (`280/120`) share the exact **`70% / 30%`** dominant/minority ratio; `n_bins = 10` (`>= 6` epochs per bin for every subject); `max_pooled_macro_gap = 0.05`.

- **Before scaling**: `pooled_ece = 0.1116`, `subject_macro_ece = 0.2824` (`std = 0.1418`, `min = 0.0413`, `max = 0.4134`), `pooled_vs_macro_gap = 0.1708` → emits **`CALIBRATION_POOLED_MACRO_DIVERGENCE`** warning; `brier_score = 0.5750`, `nll = 1.1128`.
- **Validation-only `TemperatureScaler`** (`fit_split = "val"`, `T* = 2.3564`, `converged = true`):
  - `val_nll`: `1.1032` → `0.9577` (non-increasing guarantee satisfied)
  - `test_subject_macro_ece`: `0.2824` → `0.1874`
  - `test_pooled_ece`: `0.1116` → `0.0927`
  - `test_nll`: `1.1128` → `0.9634`
  - `test_brier`: `0.5750` → `0.5634`
  - `test_top1_accuracy`: `0.5933` → `0.5933` (strictly unchanged)

Per-subject post-scaling ECE highlights the fundamental trade-off of a single global temperature: minority subjects improve (`0.2931–0.4134` → `0.1357–0.2470`), while already-calibrated dominant subjects become under-confident (`0.0413` → `0.1409`, `0.0490` → `0.1867`).

### 4. High-Dimensional (`p > n`) Train-Only OOD Detection (`ood`)

Embeddings: `p = 140` correlated spectral features, `n_train = 100` ID training samples (3 classes, strictly singular MLE covariance), `n_id_test = 120`, `n_ood_test = 120`. OOD samples simulate broadband/covariance-violating artifact shifts. Conventions: `score_direction = "higher_is_ood"`, `fpr95_definition = "fpr_ood_at_95_tpr_id"`, `fit_split = "train"`.

| Scorer | `feature_dim` | `shrinkage_alpha` | AUROC | AUPRC | FPR@95TPR |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Mahalanobis (Ledoit-Wolf)` | `140` | `0.3497` | `0.9940` | `0.9944` | `0.0417` |
| `kNN (unit-norm L2/Cosine, k=10)` | `140` | — | `0.8633` | `0.8549` | `0.5667` |
| `kNN (unnormalized L2, k=10)` | `140` | — | `0.8675` | `0.8201` | `0.5250` |
| `MSP (3-class logits, no fit)` | `3` | — | `0.5582` | `0.5393` | `0.9167` |

*Note: On unit-normalized vectors, squared Euclidean distance equals `2 * cosine_distance`, so normalized `kNN (L2)` and `kNN (cosine)` are mathematically equivalent and collapsed into a single row alongside unnormalized `kNN (L2)`.*

## Deterministic Input Fingerprints (SHA-256 Prefix)

- `synthetic_eeg_bandpower_features`: `0f758b81b374...`
- `synthetic_cal_test_logits`: `7fb022733637...`
- `synthetic_ood_train_embeddings`: `6742c1801eac...`
