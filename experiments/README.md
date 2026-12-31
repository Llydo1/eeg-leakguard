# Real-EEG Validation Summary & Offline Smoke Demo (`experiments/`)

This directory holds two separate artifacts:

1. **Real OpenNeuro `CC0` EEG Validation (`real_openneuro_audit_summary.json`, `plot_real_openneuro_overview.py`):**
   Derived summary (`38 KB`) from `N = 116` public participants across three OpenNeuro `CC0` datasets reproduced in [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark):
   - **`ds004504` v1.0.9** ([OpenNeuro snapshot](https://openneuro.org/datasets/ds004504/versions/1.0.9); latest resolving DataCite DOI `10.18112/openneuro.ds004504.v1.0.8`): `88` patients (`33,006` epochs `3class`, `25,439` epochs `ad_vs_cn`).
   - **`ds003969` v1.0.0** (`doi:10.18112/openneuro.ds003969.v1.0.0`): `16` participants (`8,906` epochs).
   - **`ds006110` v1.2.2** (`doi:10.18112/openneuro.ds006110.v1.2.2`): `12` participants (`12,472` epochs, real-EEG OOD regimes).

   Regenerate the 3-panel overview figure (`docs/assets/audit_overview.png`, 300 DPI) offline from the committed summary JSON:

   ```bash
   python experiments/plot_real_openneuro_overview.py
   ```

   To rebuild `real_openneuro_audit_summary.json` from full benchmark result JSONs:

   ```bash
   python experiments/plot_real_openneuro_overview.py --build-summary-from path/to/openneuro-eeg-benchmark/results
   ```

![3-panel overview of real OpenNeuro EEG audits across 116 participants](../docs/assets/audit_overview.png)

2. **Offline Synthetic Smoke Demo (`run_biosignal_audit_demo.py`):**
   A fast, self-contained, CPU-only synthetic script exercising all four core audit modules (`splits`, `overlap`, `calibration`, `ood`) using only `numpy`, `scipy`, and `eeg_leakguard` (zero `scikit-learn`, `mne`, or `torch` imports). It generates synthetic `128 Hz` (`64 Hz` Nyquist) 1/f + alpha/beta/gamma signals (`--seed 42`), **not** patient recordings.

## Running the Offline Synthetic Smoke Demo

```powershell
# PowerShell
$env:PYTHONPATH="src"; python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
```

```bash
# POSIX shell
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
```

The script checks strict JSON round-trip loading via `AuditReport.from_json()`, confirms zero accidental imports of `sklearn`/`mne`/`torch`, writes [`sample_audit_report.json`](sample_audit_report.json) (schema `1.0.0`), and emits [`sample_audit_summary.md`](sample_audit_summary.md).

### Auditing OpenNeuro `CC0` BIDS Metadata

To audit derived metadata CSV/TSV tables from `ds004504`, `ds003969`, or `ds006110`, pass `--bids-metadata`:

```bash
PYTHONPATH=src python experiments/run_biosignal_audit_demo.py \
  --bids-metadata path/to/derived_epochs_metadata.csv \
  --guard-band 2.0 \
  --min-temporal-gap 5.0 \
  --out bids_audit_report.json
```

Expected columns: required `split`, plus optional `subject`, `session`, `block`, `start`, `end`, and `label`. Group keys use consistent `/` delimiters (`{subject}/{session}/{block}`). For `MNE-Python` `Epochs` objects, see [`docs/quickstart.md`](../docs/quickstart.md).

## Synthetic Smoke Demo Measurements (`sample_audit_report.json`, `--seed 42`)

Summary values below come from the committed synthetic smoke-test output [`sample_audit_report.json`](sample_audit_report.json) (schema `1.0.0`, generated under `0.1.0`; re-run the command above to refresh under `0.2.1`).

### 1. Split Integrity & Window Overlap (`splits`, `overlap`)

Dataset: 12 synthetic subjects, 8 channels, `128.0 Hz` sampling rate (`64.0 Hz` Nyquist), `102.0 s` stationary AR(1)-correlated recording per subject, `4.0 s` sliding windows with `2.0 s` stride (`50%` overlap; `600` windows total, `50` per subject). Features are Hann-windowed single-sided `rfftfreq` log bandpower across `delta (1–4 Hz)`, `theta (4–8 Hz)`, `alpha (8–12 Hz)`, `beta (15–28 Hz)`, and `gamma (30–45 Hz)` per channel (`40` features). `min_temporal_gap = 5.0 s`, `guard_band = 2.0 s`, near-duplicate check uses `metric = "pearson"` (`threshold = 0.99`).

| Split Strategy | Status | `exit_code` | Subject / Session / Block Overlap Pairs | Temporal-Gap Violations | Interval Overlaps | Guard-Band Violations | Exact / Near Duplicates |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive random epoch split (`420/90/90`) | `fail` | `2` | `3 / 3 / 3` | `537` (`min_gap = 2.0 s`; 100 examples retained) | `269` (`min_signed_gap = -2.0 s`) | `268` | `0 / 0` (`max_r = 0.9742`) |
| Clean subject-grouped split (`400/100/100`) | `pass` | `0` | `0 / 0 / 0` | `0` | `0` | `0` | `0 / 0` |

### 2. Guard-Band Sensitivity Curve (`audit_guard_band_curve`)

Evaluated with a per-subject closed-form ridge linear classifier (`lambda = 2.0`, train-only z-score standardization, `ridge_train_accuracy = 0.9972`, `ridge_test_accuracy_all = 0.7333`) on a **60% / 40% contiguous within-subject temporal split** (`240` total test windows):

| Guard Band (s) | Violating Pairs | Affected Test Windows | Fraction Affected | Surviving Test Windows | Surviving Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `12` | `12` | `5.0%` | `228` | `0.7281` |
| `2.0` | `36` | `24` | `10.0%` | `216` | `0.7269` |
| `5.0` | `120` | `48` | `20.0%` | `192` | `0.7188` |
| `10.0` | `252` | `72` | `30.0%` | `168` | `0.7381` |
| `20.0` | `792` | `132` | `55.0%` | `108` | `0.7500` |
| `30.0` | `1632` | `192` | `80.0%` | `48` | `0.7292` |

### 3. Subject-Aware Calibration & Validation-Only Temperature Scaling (`calibration`)

Cohort: 2 well-calibrated dominant subjects (`420` epochs each, `70.0%`) and 6 overconfident minority subjects (`60` epochs each, `30.0%`); `n_bins = 10`, `max_pooled_macro_gap = 0.05`.

- **Before scaling**: `pooled_ece = 0.1116`, `subject_macro_ece = 0.2824` (`std = 0.1418`, `min = 0.0413`, `max = 0.4134`), `pooled_vs_macro_gap = 0.1708` (`CALIBRATION_POOLED_MACRO_DIVERGENCE` warning); `brier_score = 0.5750`, `nll = 1.1128`.
- **Validation-only `TemperatureScaler`** (`fit_split = "val"`, `T* = 2.3564`, `converged = true`): `val_nll` `1.1032 → 0.9577`, `test_subject_macro_ece` `0.2824 → 0.1874`, `test_pooled_ece` `0.1116 → 0.0927`, `test_top1_accuracy` unchanged (`0.5933`).

### 4. High-Dimensional (`p > n`) Train-Only OOD Detection (`ood`)

Embeddings: `p = 140` correlated spectral features, `n_train = 100`, `n_id_test = 120`, `n_ood_test = 120`; `fit_split = "train"`.

| Scorer | `feature_dim` | `shrinkage_alpha` | AUROC | AUPRC | FPR@95TPR |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Mahalanobis (Ledoit-Wolf)` | `140` | `0.3497` | `0.9940` | `0.9944` | `0.0417` |
| `kNN (unit-norm L2/Cosine, k=10)` | `140` | — | `0.8633` | `0.8549` | `0.5667` |
| `kNN (unnormalized L2, k=10)` | `140` | — | `0.8675` | `0.8201` | `0.5250` |
| `MSP (3-class logits, no fit)` | `3` | — | `0.5582` | `0.5393` | `0.9167` |
