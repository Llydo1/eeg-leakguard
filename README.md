# eeg-leakguard

[![CI](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25790368.svg)](https://doi.org/10.5281/zenodo.25790368)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight Python library and CLI for checking biosignal ML exports (EEG, ECG, and other subject-structured time series) for split leakage, sliding-window overlap, subject-level calibration pitfalls, and train-only out-of-distribution (OOD) shift. It runs on `numpy`, `scipy`, and the standard library (`>=3.10`).

Coming from computer science and security rather than a wet lab, I kept noticing the same trust-boundary mistakes showing up in EEG benchmarks: epochs from the same person split randomly across train and test, overlapping windows left unchecked across a boundary, subject-level miscalibration hidden inside pooled averages, and test data creeping into scalers or OOD covariance fits. This tool checks the exported splits, timestamps, logits, and embeddings after a run—and tries to be honest about what it *cannot* catch.

![OpenNeuro EEG validation summary across 116 participants: split leakage rank inversion, validation-only temperature scaling improving Test NLL, and real-EEG OOD detection across all 9 shift and feature pairs](docs/assets/audit_overview.png)

*Plotted from [`experiments/real_openneuro_audit_summary.json`](experiments/real_openneuro_audit_summary.json) (116 public CC0 OpenNeuro participants, 54,351 four-second epochs at 128 Hz, 1–45 Hz bandpass, common average reference, 50% window overlap). Full preprocessing and model-training code lives in [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark).*

## What Turned Up on Real OpenNeuro EEG

All numbers below come from 3 fixed seeds `(42, 123, 2026)` with 5-fold splits across [`ds004504`](https://openneuro.org/datasets/ds004504/versions/1.0.9) (`v1.0.9`), [`ds003969`](https://doi.org/10.18112/openneuro.ds003969.v1.0.0) (`v1.0.0`), and [`ds006110`](https://doi.org/10.18112/openneuro.ds006110.v1.2.2) (`v1.2.2`):

| Dataset | Check | Result |
| --- | --- | --- |
| `ds004504` v1.0.9 (`N = 88`, AD/FTD/CN, 33,006 epochs) | Random epoch split vs `GroupKFold-5` | `CompactEEGNet` drops `0.922 → 0.501` (`-0.417` subject-cluster gap) and `BandPowerLogReg` drops `0.846 → 0.547` (`-0.282`). Rankings invert (`CompactEEGNet` `#1 → #3`, `BandPowerLogReg` `#4 → #1`). |
| `ds004504` v1.0.9 (`N = 88` 3-class; `N = 65` AD vs CN) | Validation-only `T*` & patient-level calibration | Validation-only `T*` lowers held-out Test NLL for every model (e.g., 3-class `BandPowerLogReg` `1.515 → 0.923`, `LogCovTangentLogReg` `1.724 → 0.933`). |
| `ds003969` v1.0.0 (`N = 16`, meditation vs thinking, 8,906 epochs) | Cross-subject & within-subject temporal splits | Random splitting (`2,795` fold-0 overlaps) inflates `CompactEEGNet` to `0.907`; `GroupKFold-5` drops all models to `0.496–0.519`. Within-subject `60/40` slicing leaves `31` boundary overlaps; matched-window filtering ties (`80.32%` vs `80.26%`, diff `+0.08 pp`). |
| `ds006110` v1.2.2 (`N = 12`, 12,439 epochs) + cross-dataset | Train-only OOD detection (15 seed-folds) | Epoch-level Ledoit-Wolf Mahalanobis separates video (`0.895`), `ses-02` cross-day/psilocybin (`0.803`), and `ds004504 → ds003969` (`0.861`), while music (`0.501`), meditation (`0.496`), and FTD (`0.559`) stay near chance. |

- **Single-label patients (`CALIBRATION_SINGLE_CLASS_SUBJECT`):** Because each `ds004504` patient carries one diagnosis label across all epochs, per-subject ECE mixes accuracy with confidence and stays non-zero even for a calibrated oracle (`E[ECE_s(c)] = acc + c * (1 - 2 * acc)` for binary constant confidence `c`, `acc_s ∈ {0, 1}`). When at least half of evaluated subjects are single-class, `eeg-leakguard` warns and suppresses the ECE-gap flag and `subject_macro_ece` threshold failures, pointing to `subject_macro_brier`, `subject_macro_nll`, and `compute_subject_level_calibration`.
- **Subject-level `p > N_train` regime (`p = 133`):** Averaging log-bandpower per participant leaves fewer subjects than features, so Ledoit-Wolf shrinkage engages (`0.081–0.406`), yielding AUROC `0.967` on video, `0.908` on `ds003969`, `0.770` on `ses-02`, `0.666` on FTD, and `0.527` on mixed `ds006110` (eyes-closed `ses-01` resting state only: `0.674`; epoch-level `ds004504 → ds006110` is `0.680`).

See [`experiments/real_openneuro_audit_summary.json`](experiments/real_openneuro_audit_summary.json) for per-model standard deviations, subject-cluster bootstrap 95% CIs, AUPRC, `FPR@95TPR`, shrinkage values, and SHA-256 hashes of the source benchmark files.

## Installation

```bash
# Latest published tag (v0.2.0)
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@v0.2.0"

# Development head (0.2.1 on main, not yet tagged)
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@main"

# Editable local install with optional lazy-loaded adapters
git clone https://github.com/Llydo1/eeg-leakguard.git
cd eeg-leakguard
pip install -e .
pip install -e ".[sklearn]"   # or .[mne], .[torch], .[all], .[dev]
```

## Quickstart

A minimal standalone snippet using only `numpy` and `eeg_leakguard` (for the full 3-module walkthrough—including temperature scaling on the `[240, 60, 60, 60]` cohort and Toeplitz `p = 96 > n = 45` comparisons—see [`docs/quickstart.md`](docs/quickstart.md)):

```python
import numpy as np
import eeg_leakguard as lg

rng = np.random.default_rng(42)

# 1. Splits + overlapping 4 s windows with one planted leak
splits = np.array(["train"] * 60 + ["val"] * 20 + ["test"] * 20)
subjects = np.array([f"sub-{i // 10:02d}" for i in range(100)])
starts = np.arange(100, dtype=float) * 2.0
subjects[-1], starts[-1] = "sub-00", 2.0
sp = lg.audit_splits(splits=splits, subjects=subjects, timestamps=starts, min_temporal_gap=5.0)
ov = lg.audit_overlap(splits=splits, starts=starts, ends=starts + 4.0, groups=subjects, guard_band=2.0)

# 2. Calibration (sub-0: 240 calibrated, sub-1..3: 60 overconfident)
base = rng.normal(0.0, 1.5, size=(420, 3))
p_cal = np.exp(base - base.max(axis=1, keepdims=True))
p_cal /= p_cal.sum(axis=1, keepdims=True)
y_cal = np.array([rng.choice(3, p=row) for row in p_cal], dtype=np.int64)
logits = np.vstack([base[:240], base[240:] * 3.5])
cal_subj = np.repeat([f"sub-{i}" for i in range(4)], [240, 60, 60, 60])
cal = lg.audit_calibration(y_true=y_cal, logits=logits, subjects=cal_subj, n_bins=10)

# 3. Correlated p > n OOD check (p=96, n_train=45)
idx = np.arange(96)
cov = 0.6 ** np.abs(idx[:, None] - idx[None, :])
_, vecs = np.linalg.eigh(cov)
chol = np.linalg.cholesky(cov)
ood = lg.audit_ood(
    method="mahalanobis", X_train=rng.normal(size=(45, 96)) @ chol.T,
    X_id_test=rng.normal(size=(40, 96)) @ chol.T,
    X_ood_test=rng.normal(size=(40, 96)) @ chol.T + 5.0 * vecs[:, 0],
)
rep = lg.AuditReport(splits=sp, overlap=ov, calibration=cal, ood=ood).finalize()
print(f"exit={int(rep.exit_code)} subj_ov={sp.subject_overlaps} win_ov={ov.cross_split_interval_overlaps}")
print(f"pooled_ece={cal.pooled_ece:.3f} macro_ece={cal.subject_macro_ece:.3f} ood_auroc={ood.auroc:.3f} shrink={ood.shrinkage_alpha:.3f}")
```

Output:

```text
exit=2 subj_ov={'train__test': ['sub-00']} win_ov=3
pooled_ece=0.085 macro_ece=0.177 ood_auroc=0.877 shrink=0.625
```

To rebuild the overview figure from the committed summary JSON or run the small offline synthetic smoke script:

```bash
python experiments/plot_real_openneuro_overview.py
python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
```

## CLI & Exit Codes

```bash
eeg-leakguard audit-splits --input metadata.csv --min-temporal-gap 5.0 --out splits.json
eeg-leakguard audit-overlap --metadata windows.csv --windows epochs.npz --guard-band 2.0
eeg-leakguard audit-calibration --input test.npz --val-input val.npz --val-subjects val_subj.csv
eeg-leakguard audit-ood --input embeddings.npz --method mahalanobis --standardize
eeg-leakguard audit-all --config audit_config.json --strict --format markdown --out audit_report.json
```

Exit codes follow a fixed precedence (`4 > 2 > 3 > 1 > 0`):

- `0` — clean (`--strict` turns warnings into failures)
- `1` — runtime or I/O error
- `2` — split, temporal-gap, overlap, guard-band, or duplicate leakage detected
- `3` — calibration or OOD threshold failed (no leakage)
- `4` — invalid input files, shapes, dtypes, or configuration

## Honest Limitations & Open Questions

- **Post-hoc exports only:** `eeg-leakguard` checks exported metadata, intervals, logits, and embeddings. It cannot intercept preprocessing fitted on the whole dataset before splitting (such as full-recording FIR filters, ICA, CSP, artifact rejection thresholds, or global scalers).
- **Cross-session confounds:** Even with clean `GroupKFold-5`, two recording sessions from the same participant can differ simply because the EEG cap was taken off and put back on. Timestamp and subject-ID audits do not tell you whether a shift comes from biology or electrode placement.
- **Small independent `N`:** In `ds006110`, 12 participants yield over 12,000 epochs. Passing `id_train_groups` to `audit_ood` now flags epoch-level pseudoreplication when `n_unique_groups < p < n_train`, yet proper cluster-aware covariance estimation for correlated EEG epochs remains an open question.
- **Not bundled with raw data:** Raw OpenNeuro EEG binaries stay outside this repo; see [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark) for end-to-end preprocessing and model scripts.

## Documentation

- [Quickstart Guide](docs/quickstart.md) — Python walkthrough, CLI config, and optional lazy adapters (`sklearn`, `MNE-Python`, `PyTorch`)
- [API & Math Specification](docs/API_SPEC.md) — formulas, function signatures, CLI options, and edge-case rules
- [References](docs/REFERENCES.md) — core method citations and OpenNeuro dataset metadata
- [Experiments](experiments/README.md) — regenerating the overview figure and running the offline synthetic smoke script
- [AI Assistance](docs/ai_disclosure.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [`CITATION.cff`](CITATION.cff)

## Citation

- **Concept DOI** (latest release): [`10.5281/zenodo.25790368`](https://doi.org/10.5281/zenodo.25790368)
- **`v0.2.0` Version DOI**: [`10.5281/zenodo.25803135`](https://doi.org/10.5281/zenodo.25803135) (supersedes `v0.1.0`: `10.5281/zenodo.25790369`; `0.2.1` is currently unreleased on `main`)

## License

MIT License — Copyright (c) 2026 Ngô Trần Anh Quân. See [LICENSE](LICENSE).
