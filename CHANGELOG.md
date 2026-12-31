# Changelog

All notable changes to `eeg-leakguard` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - Unreleased (on `main`)

### Added
- **Subject-aggregated calibration (`eeg_leakguard.calibration.compute_subject_level_calibration`)**: Averages predicted epoch probabilities per subject for single-label-per-subject cohorts and reports accuracy, balanced accuracy, Brier score, NLL, and Cox logistic recalibration intercept/slope (binary or top-label multi-class via L-BFGS-B). Attached automatically as optional `CalibrationAuditResult.subject_level_summary` when every subject has one unique ground-truth class (or on the single-class evaluated subset when `single_class_dominant` holds).
- **Per-subject proper scores and post-scaling summary on temperature scaling (`TemperatureScalingResult`)**: Added optional `test_subject_macro_nll_before/after`, `test_subject_macro_brier_before/after`, and `test_subject_level_after` fields (computed with temperature-scaled log-softmax and backward-compatible with older reports).
- **Calibration sample-size, bound, and single-class guards (`eeg_leakguard.calibration`)**: Added `CALIBRATION_SMALL_POOLED_SAMPLE_BIAS` (`INFO`) when `n_samples < max(100, 10 * n_bins)`, `CALIBRATION_TEMPERATURE_BOUND_HIT` (`INFO`) when `T*` hits `min_temperature` or `max_temperature`, escalated `CALIBRATION_SINGLE_CLASS_SUBJECT` to `WARNING` when `>= 50%` of evaluated subjects are single-class, and suppressed false `CALIBRATION_POOLED_MACRO_DIVERGENCE` warnings and `subject_macro_ece` threshold failures in that regime.
- **OOD diagnostics (`eeg_leakguard.ood`)**: Added `id_train_groups` to `audit_ood` (emitting `OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N` when `n_unique_groups < feature_dim < n_train`), `OOD_EXACT_MATCH_SKIPPED` (`INFO`) when `n_train * n_id_test > 2_000_000`, `effective_tpr_at_threshold` in `compute_ood_metrics` / `summary`, and `OOD_SMALL_ID_TPR_DEGENERATE` (`INFO`) when `n_id_test` is small enough that `ceil(0.95 * n_id_test) == n_id_test`.
- **CLI options (`eeg_leakguard.cli`)**: Added `--standardize` (and config key `"standardize"`) to `audit-ood`, optional `--val-subjects` file override to `audit-calibration`, and optional `id_train_groups` reading from `audit-ood` `.npz` bundles.
- **Shared validation module (`src/eeg_leakguard/_validation.py`)**: Consolidated duplicated input validation, split-sorting, gap tolerance, softmax/log-softmax, and status helpers across `splits.py`, `overlap.py`, `calibration.py`, and `ood.py`.
- **PyTorch adapter CI coverage (`.github/workflows/ci.yml`)**: Added CPU-only `torch` to the `optional-adapters` CI job so `from_torch_logits` runs directly on CI.

### Fixed
- **Unix-epoch temporal-gap tolerance (`splits.py`, `overlap.py`)**: Replaced `1e-12 * max(threshold, |t_a|, |t_b|)` (which gave `1.7 ms` slack at `1.7e9` s) with `max(1e-12 * abs(threshold), 4 * ulp(max(abs(threshold), |t_a|, |t_b|)))` (~`0.95 us` at `1.7e9` s).
- **kNN standardization and extreme-scale ridge Mahalanobis (`ood.py`)**: Applied train-only z-score standardization when `audit_ood(method="knn", standardize=True)` (and recorded `"standardize"` in `summary`), used overflow-safe column means for `1e308` asymmetric inputs, and floored `eigh` eigenvalues at `max(solve_jitter, 1e-30)` so `scale=1e153` ridge solves never overflow `1 / eig`.
- **Negative Cox calibration slope (`calibration.py`)**: Widened Cox slope bounds from `(0.0, 20.0)` to `(-20.0, 20.0)` so inverted-sign predictions report `calibration_slope < 0`.
- **Exact 1-NN DC-offset tolerance (`ood.py`)**: Scaled exact-match tolerance by peak-to-peak feature variation instead of `max|X|`, eliminating false positives under large DC offsets (e.g., `1e16 + signal`).
- **Redundant `compute_subject_ece` call & strict schema parsing (`calibration.py`, `schema.py`)**: Reused pre-scaling subject stats when `probs` is omitted, rejected non-boolean strings such as `"false"` in `TemperatureScalingResult.from_dict(converged=...)`, and rejected `np.float32("nan")` inside subject arrays.

### Changed
- **Overview figure (`experiments/plot_real_openneuro_overview.py`, `docs/assets/audit_overview.png`)**: Switched to dot-whisker/dumbbell plots with `±1 SD` error bars (no truncated bar axes), showed held-out Test NLL improvement after validation-only `T*` on Panel B, included all 9 real-EEG OOD shift/feature pairs (adding `ds004504 → ds006110 (logBP)`) with a right-aligned LW column and honest cross-day label on Panel C.
- **Documentation & repository cleanup**: Rewrote `README.md`, `docs/quickstart.md`, `docs/ai_disclosure.md`, and `docs/REFERENCES.md` (verified live via Crossref/DataCite; noted `ds004504.v1.0.9` DataCite 404 vs resolving `v1.0.8`); updated Quickstart to multi-label imbalanced calibration and correlated `p > n` Toeplitz OOD; removed obsolete `docs/README.md`, `.github/ISSUE_TEMPLATE/`, and `experiments/plot_demo_figures.py`; renamed the numerical regression suite to `tests/test_numerical_stability.py`.

## [0.2.0] - 2026-12-30

### Added
- **Real OpenNeuro EEG validation summary & figure (`experiments/real_openneuro_audit_summary.json`, `experiments/plot_real_openneuro_overview.py`, `docs/assets/audit_overview.png`)**: Compact (`27 KB`) derived summary and 3-panel Okabe-Ito figure covering `N = 116` public `CC0` participants across `ds004504` (`v1.0.9`, `N = 88`, `33,006` epochs), `ds003969` (`v1.0.0`, `N = 16`, `8,906` epochs), and `ds006110` (`v1.2.2`, `N = 12`, `12,365` epochs).
- **CLI enhancements (`eeg_leakguard.cli`)**: Added validation `subjects` forwarding for subject-isolation checks, `--temporal-group-col`, `.tsv` input loading, and `--format text|markdown` / `--summary` output modes.
- **Real `MNE-Python` adapter integration tests (`tests/test_adapters.py`)**: Tested `from_mne_epochs` against real `mne.EpochsArray` objects while keeping core imports isolated from optional packages.
- **Bibliographic reference list (`docs/REFERENCES.md`)**: Recorded dataset authors, OpenNeuro references, and method citations.

### Changed
- **OOD performance & exact-match checks (`eeg_leakguard.ood`)**: Used chunked BLAS GEMM distance computation in `KNNScorer` and exact 1-NN train/test checks, added Volt-scale invariance and `standardize=True` support to `MahalanobisScorer`, and warned on exact train-test matches.
- **Overlap & temporal-gap precision (`eeg_leakguard.overlap`, `eeg_leakguard.splits`)**: Accelerated sliding-window overlap auditing via sweep-line event sorting and recorded untruncated `total_temporal_gap_violations` counts in summaries.
- **Synthetic demo labeling (`experiments/run_biosignal_audit_demo.py`)**: Updated synthetic sampling rate to `128 Hz` with Hann-windowed `rfftfreq` log bandpower and a contiguous 60%/40% ridge-classifier guard-band curve, clearly labeled as an offline synthetic smoke demo.

## [0.1.0] - 2026-12-30

### Added
- **Versioned report schema (`eeg_leakguard.schema`)**: `AuditReport`, `Finding`, `InputFingerprint`, `ExitCode` (`0` clean, `1` runtime error, `2` leakage detected, `3` quality threshold failed, `4` input validation error), deterministic SHA-256 input fingerprinting, strict JSON serialization (`allow_nan=False`), and JSON Schema export (`get_audit_report_json_schema`).
- **Split integrity module (`eeg_leakguard.splits`)**: `audit_splits` and `audit_cv_splits` with BIDS-safe hierarchical entity scoping (subject, session, block/recording), exact `O(N log N + V)` temporal-gap violation checks, CV index overlap checks, and single-class / class-imbalance diagnostics.
- **Window overlap & near-duplicate module (`eeg_leakguard.overlap`)**: `audit_window_overlap`, `audit_near_duplicates`, `audit_overlap`, and `audit_guard_band_curve`.
- **Subject-aware calibration module (`eeg_leakguard.calibration`)**: `compute_ece`, `compute_subject_ece`, `TemperatureScaler`, and `audit_calibration`.
- **Out-of-distribution detection module (`eeg_leakguard.ood`)**: `MSPScorer`, `MahalanobisScorer`, `KNNScorer`, `compute_ood_metrics`, and `audit_ood`.
- **Optional lazy adapters (`eeg_leakguard.adapters`)**: `from_sklearn_cv`, `from_mne_epochs`, and `from_torch_logits`.
- **Command-line interface (`eeg_leakguard.cli`)**: `audit-splits`, `audit-overlap`, `audit-calibration`, `audit-ood`, and `audit-all` subcommands with `--strict`, `--out`, and `--version`.

[0.2.1]: https://github.com/Llydo1/eeg-leakguard/compare/v0.2.0...main
[0.2.0]: https://github.com/Llydo1/eeg-leakguard/releases/tag/v0.2.0
[0.1.0]: https://github.com/Llydo1/eeg-leakguard/releases/tag/v0.1.0
