# Changelog

All notable changes to `eeg-leakguard` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-30

### Added
- **Real OpenNeuro EEG validation summary & figure (`experiments/real_openneuro_audit_summary.json`, `experiments/plot_real_openneuro_overview.py`, `docs/assets/audit_overview.png`)**: Compact (`27 KB`) derived audit summary and 300 DPI colorblind-safe Okabe-Ito 3-panel figure covering `N = 116` real `CC0` participants across `ds004504` (`v1.0.9`, `N = 88`, `33,006` epochs), `ds003969` (`v1.0.0`, `N = 16`, `8,906` epochs), and `ds006110` (`v1.2.2`, `N = 12`, `12,365` epochs), replacing the synthetic banner plot.
- **CLI enhancements (`eeg_leakguard.cli`)**: Added `--val-subjects` forwarding for validation/test subject-isolation checks, `--temporal-group-col`, `.tsv` input loading, and `--format text|markdown` / `--summary` output modes.
- **Real `MNE-Python` adapter integration tests (`tests/`)**: Added integration tests exercising `from_mne_epochs` against real `mne.EpochsArray` objects while keeping core imports free of optional dependencies.
- **Verified reference bibliography (`docs/REFERENCES.md`)**: Synchronized dataset authors, versioned OpenNeuro DOIs (`ds004504.v1.0.9`, `ds003969.v1.0.0`, `ds006110.v1.2.2`), DICE-Net (`10.1109/ACCESS.2023.3294618`), Braboszcz et al. (2017), Lawhern et al. (2018), AHEPA benchmark review (2026), and 2026 *Scientific Data* / *Nature* PsiConnect publications.
- **Documentation index (`docs/README.md`)**: Added role-based entry point and updated `README.md` Quickstart to use a correlated `p > n` covariance-shift OOD example (`shrink=0.230`).

### Changed
- **OOD performance & exact-match checks (`eeg_leakguard.ood`)**: Replaced pairwise expansion in `KNNScorer` and exact 1-NN train/test checks with chunked BLAS GEMM distance computation (`19.1x` speedup on large embeddings), added Volt-scale invariance and `standardize=True` support to `MahalanobisScorer`, and warned on exact train–test matches.
- **Overlap & temporal-gap precision (`eeg_leakguard.overlap`, `eeg_leakguard.splits`)**: Accelerated sliding-window overlap auditing (`166x` speedup via sweep-line event sorting), tightened relative floating-point gap tolerance (`1e-12 * max(gap, |t_i|, |t_j|)` only when `gap > 0`), and reported untruncated `total_temporal_gap_violations` counts in summaries.
- **Calibration guards (`eeg_leakguard.calibration`)**: Enforced validation-only temperature scaling checks and subject-isolation diagnostics.
- **Synthetic demo labeling (`experiments/run_biosignal_audit_demo.py`)**: Upgraded synthetic sampling rate to `128 Hz` with Hann-windowed `rfftfreq` log bandpower and a contiguous 60%/40% ridge-classifier guard-band curve; clearly designated as an offline synthetic API smoke demo (`TOY_API_DEMO`).

## [0.1.0] - 2026-12-30

### Added
- **Versioned report schema (`eeg_leakguard.schema`)**: `AuditReport`, `Finding`, `InputFingerprint`, `ExitCode` (`0` clean, `1` runtime error, `2` leakage detected, `3` quality threshold failed, `4` input validation error), deterministic SHA-256 input fingerprinting, RFC-8259-strict JSON serialization (`allow_nan=False`), and JSON Schema Draft 2020-12 export (`get_audit_report_json_schema`).
- **Split integrity module (`eeg_leakguard.splits`)**: `audit_splits` and `audit_cv_splits` with BIDS-safe hierarchical entity scoping (subject, session, block/recording), exact `O(N log N + V)` temporal-gap violation checks, CV index overlap checks, and single-class / class-imbalance diagnostics.
- **Window overlap & near-duplicate module (`eeg_leakguard.overlap`)**: `audit_window_overlap`, `audit_near_duplicates`, `audit_overlap`, and `audit_guard_band_curve` covering cross-split sliding-window overlap (duration and IoU), adjacent-epoch guard-band violations, canonical SHA-256 exact content-hash duplicates, and bounded-memory cosine/Pearson near-duplicate detection.
- **Subject-aware calibration module (`eeg_leakguard.calibration`)**: `compute_ece`, `compute_subject_ece`, `TemperatureScaler`, and `audit_calibration` with pooled ECE, subject-macro ECE (mean, std, min, max, per-subject breakdown), pooled-vs-macro divergence flagging, multi-class Brier score, NLL, and validation-only temperature scaling with non-regression fallback (`val_nll_after <= val_nll_before`).
- **Out-of-distribution detection module (`eeg_leakguard.ood`)**: `MSPScorer`, `MahalanobisScorer` (analytical Ledoit-Wolf shrinkage and ridge, `p > n`-safe Cholesky with `eigh` floor fallback), `KNNScorer` (`l2` and `cosine`), `compute_ood_metrics` (exact Mann-Whitney U AUROC, step-function AUPRC, tie-safe `FPR@95TPR`), and `audit_ood`.
- **Optional lazy adapters (`eeg_leakguard.adapters`)**: `from_sklearn_cv`, `from_mne_epochs`, and `from_torch_logits` with strictly lazy third-party imports.
- **Command-line interface (`eeg_leakguard.cli`)**: `eeg-leakguard` entry point providing `audit-splits`, `audit-overlap`, `audit-calibration`, `audit-ood`, and `audit-all` subcommands with `--strict`, `--out`, and `--version`.
- **Initial synthetic demo & documentation**: `experiments/run_biosignal_audit_demo.py`, `experiments/README.md`, `experiments/sample_audit_report.json`, `docs/API_SPEC.md`, `docs/quickstart.md`, `docs/ai_disclosure.md`, `CITATION.cff`, `CONTRIBUTING.md`, and GitHub issue templates.

[0.2.0]: https://github.com/Llydo1/eeg-leakguard/releases/tag/v0.2.0
[0.1.0]: https://github.com/Llydo1/eeg-leakguard/releases/tag/v0.1.0
