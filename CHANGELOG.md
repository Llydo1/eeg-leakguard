# Changelog

All notable changes to `eeg-leakguard` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Synthetic EEG demo DSP & scientific honesty (`experiments/run_biosignal_audit_demo.py`)**:
  - Upgraded synthetic sampling rate from `32 Hz` to `128 Hz` (`64 Hz` Nyquist, unaliased), removed `::8` decimation and dead FFT bin code, and extracted Hann-windowed `rfftfreq` log bandpower features (`delta`, `theta`, `alpha`, `beta`, `gamma`).
  - Standardized group key delimiter to `/` (`{subject}/{session}/{block}`) across both synthetic and BIDS metadata modes and used `metric="pearson"` for near-duplicate checking on log bandpower profiles.
  - Replaced synthetic random label flips in the guard-band sensitivity curve with a real closed-form ridge linear classifier fit strictly on an exact `60%/40%` contiguous within-subject temporal split with balanced `10 s` state blocks and genuine slow SNR drift.
  - Rebalanced the calibration benchmark to 2 genuinely well-calibrated dominant subjects (`420` epochs each, `70%`) and 6 overconfident minority subjects (`60` epochs each, `30%`, `n_bins=10`) with a validation split mirroring the exact `70%/30%` cohort ratio.
  - Updated the `p > n` OOD benchmark (`p=140 > n_train=100`, 3 correlated classes) to compare Ledoit-Wolf Mahalanobis, L2-normalized `kNN` (`l2` and `cosine`), and `MSP` on realistic covariance-violating broadband shifts.
  - Switched `experiments/sample_audit_report.json` to pretty-printed JSON (`indent=2`) and added `--summary-out` generating `experiments/sample_audit_summary.md`.
- **Visualization & documentation overhaul**:
  - Added offline matplotlib helper `experiments/plot_demo_figures.py` and generated `docs/assets/audit_overview.png` (3-panel colorblind-safe Okabe-Ito overview figure).
  - Overhauled `README.md` (removed stale Stage 0/Planned notices, added comparison table, Mermaid architecture diagram, runnable quickstart, CI gate snippet, limitations, documentation map, and clarified Concept vs Version Zenodo DOIs).
  - Added `docs/README.md`; synchronized `docs/quickstart.md`, `docs/API_SPEC.md`, `docs/ai_disclosure.md`, and `experiments/README.md` with current implementation and freshly measured outputs.

## [0.1.0] - 2026-12-30

### Added
- **Versioned report schema (`eeg_leakguard.schema`)**: `AuditReport`, `Finding`, `InputFingerprint`, `ExitCode` (`0` clean, `1` runtime error, `2` leakage detected, `3` quality threshold failed, `4` input validation error), deterministic SHA-256 input fingerprinting, RFC-8259-strict JSON serialization (`allow_nan=False`), and JSON Schema Draft 2020-12 export (`get_audit_report_json_schema`).
- **Split integrity module (`eeg_leakguard.splits`)**: `audit_splits` and `audit_cv_splits` with BIDS-safe hierarchical entity scoping (subject, session, block/recording), exact `O(N log N + V)` temporal-gap violation checks, CV index overlap checks, and single-class / class-imbalance diagnostics.
- **Window overlap & near-duplicate module (`eeg_leakguard.overlap`)**: `audit_window_overlap`, `audit_near_duplicates`, `audit_overlap`, and `audit_guard_band_curve` covering cross-split sliding-window overlap (duration and IoU), adjacent-epoch guard-band violations, canonical SHA-256 exact content-hash duplicates, and bounded-memory cosine/Pearson near-duplicate detection.
- **Subject-aware calibration module (`eeg_leakguard.calibration`)**: `compute_ece`, `compute_subject_ece`, `TemperatureScaler`, and `audit_calibration` with pooled ECE, subject-macro ECE (mean, std, min, max, per-subject breakdown), pooled-vs-macro divergence flagging, multi-class Brier score, NLL, and validation-only temperature scaling with non-regression fallback (`val_nll_after <= val_nll_before`).
- **Out-of-distribution detection module (`eeg_leakguard.ood`)**: `MSPScorer`, `MahalanobisScorer` (analytical Ledoit-Wolf shrinkage and ridge, `p > n`-safe Cholesky with `eigh` floor fallback), `KNNScorer` (`l2` and `cosine`), `compute_ood_metrics` (exact Mann-Whitney U AUROC, step-function AUPRC, tie-safe `FPR@95TPR`), and `audit_ood`.
- **Optional lazy adapters (`eeg_leakguard.adapters`)**: `from_sklearn_cv`, `from_mne_epochs`, and `from_torch_logits` with strictly lazy third-party imports.
- **Command-line interface (`eeg_leakguard.cli`)**: `eeg-leakguard` entry point providing `audit-splits`, `audit-overlap`, `audit-calibration`, `audit-ood`, and `audit-all` subcommands with `--strict`, `--out`, and `--version`.
- **Reproducible synthetic demo & documentation**: `experiments/run_biosignal_audit_demo.py`, `experiments/README.md`, `experiments/sample_audit_report.json`, `docs/API_SPEC.md`, `docs/quickstart.md`, `docs/ai_disclosure.md`, `CITATION.cff`, `CONTRIBUTING.md`, and GitHub issue templates.

[0.1.0]: https://github.com/Llydo1/eeg-leakguard/releases/tag/v0.1.0
