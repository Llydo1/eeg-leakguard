# eeg-leakguard

[![CI](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25790368.svg)](https://doi.org/10.5281/zenodo.25790368)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Lightweight, framework-agnostic auditing for biosignal machine learning pipelines (EEG, ECG, and other subject/session-structured physiological time series).

`eeg-leakguard` checks the four failure modes that most frequently inflate reported performance or hide deployment risk in biosignal ML:

1. **Split Integrity (`splits`)** — Detects subject, session, block/recording, and temporal-gap leakage across train/val/test partitions and cross-validation folds, along with single-class splits and severe class imbalance.
2. **Window Overlap & Near-Duplicates (`overlap`)** — Detects cross-split sliding-window interval overlaps, adjacent-epoch guard-band violations (within-recording temporal autocorrelation leakage), exact content-hash collisions, cosine/Pearson near-duplicates, and guard-band sensitivity curves.
3. **Subject-Aware Calibration (`calibration`)** — Computes **subject-macro ECE** (`subject_macro_ece`, `subject_ece_std`, per-subject breakdown) alongside **pooled ECE**, multi-class Brier score, NLL, reliability bins, pooled-vs-macro divergence flags, and fit-on-validation-only temperature scaling.
4. **Out-of-Distribution Detection (`ood`)** — Evaluates strictly train-only fitted OOD detectors — Maximum Softmax Probability (`MSP`), Regularized Mahalanobis distance (analytical Ledoit-Wolf shrinkage and ridge, safe for `p > n`), and kNN distance (`L2` / `cosine`) — with exact `AUROC`, `AUPRC`, and `FPR@95TPR`.

## Design Principles

- **Minimal core dependencies**: Core runtime requires **only `numpy` and `scipy`** (plus the Python standard library). Optional adapters for `scikit-learn`, `MNE-Python`, and `PyTorch` are strictly lazy-loaded extras.
- **Zero test contamination**: Temperature scaling fits strictly on validation splits (`fit_split="val"`); OOD statistics fit strictly on training splits (`fit_split="train"`).
- **Auditable, CI-ready output**: Every audit produces a versioned, RFC-8259-compliant `audit_report.json` with deterministic SHA-256 input fingerprints and well-defined exit codes (`0` clean, `2` leakage detected, `3` quality threshold failed, `4` input validation error).

## Installation

```bash
# Core library + CLI directly from GitHub release v0.1.0 (NumPy + SciPy only)
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@v0.1.0"

# Or clone and install with optional framework adapters
git clone https://github.com/Llydo1/eeg-leakguard.git
cd eeg-leakguard
pip install -e .
pip install -e ".[sklearn]"   # or .[mne], .[torch], .[all]
```

For local development from source:

```bash
pip install -e ".[dev]"
```

## Planned Python API Quickstart

> **Status**: Stage 0 architecture, versioned report schema, and API specification (`docs/API_SPEC.md`) are finalized; core audit implementations are being built in Stage 1.

```python
import eeg_leakguard as lg

# 1. Audit subject / session / block / temporal-gap split integrity
split_res = lg.audit_splits(
    splits=split_labels,
    subjects=subject_ids,
    sessions=session_ids,
    blocks=block_ids,
    timestamps=epoch_onsets_sec,
    labels=y,
    min_temporal_gap=5.0,
)

# 2. Audit sliding-window interval overlap, guard bands, and near-duplicates
overlap_res = lg.audit_overlap(
    splits=split_labels,
    starts=window_starts_sec,
    ends=window_ends_sec,
    groups=recording_ids,
    guard_band=2.0,
    windows=epoch_arrays,
    metric="cosine",
    threshold=0.99,
)

# 3. Audit subject-macro vs pooled calibration (+ val-only temperature scaling)
cal_res = lg.audit_calibration(
    y_true=y_test,
    logits=logits_test,
    subjects=subjects_test,
    val_logits=logits_val,
    val_y_true=y_val,
    max_pooled_macro_gap=0.05,
)

# 4. Audit train-only OOD detection (Ledoit-Wolf Mahalanobis, MSP, or kNN)
ood_res = lg.audit_ood(
    method="mahalanobis",
    X_train=emb_train,
    y_train=y_train,
    X_id_test=emb_id_test,
    X_ood_test=emb_ood_test,
    covariance_method="ledoit_wolf",
)

# Assemble a versioned, RFC-8259-strict JSON audit report
report = lg.AuditReport(
    splits=split_res,
    overlap=overlap_res,
    calibration=cal_res,
    ood=ood_res,
).finalize()
report.write_json("audit_report.json")
```

## Planned CLI Usage

```bash
eeg-leakguard audit-splits --input metadata.csv --min-temporal-gap 5.0 --out report.json
eeg-leakguard audit-overlap --metadata windows.csv --windows epochs.npz --guard-band 2.0 --out report.json
eeg-leakguard audit-calibration --input test_preds.npz --val-input val_preds.npz --out report.json
eeg-leakguard audit-ood --input embeddings.npz --method mahalanobis --out report.json
eeg-leakguard audit-all --config audit_config.json --strict --out audit_report.json
```

### Exit Codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `OK` | Audit completed cleanly (no errors; warnings allowed unless `--strict`) |
| `1` | `RUNTIME_ERROR` | Unexpected runtime or I/O error |
| `2` | `LEAKAGE_DETECTED` | Split, temporal-gap, window-overlap, guard-band, or duplicate leakage detected |
| `3` | `QUALITY_THRESHOLD_FAILED` | Calibration or OOD quality threshold failed (no leakage detected) |
| `4` | `INPUT_VALIDATION_ERROR` | Invalid input files, shapes, dtypes, or configuration |

## Documentation

- [API & Mathematical Specification](docs/API_SPEC.md)

## License

MIT License — Copyright (c) 2026 Ngô Trần Anh Quân. See [LICENSE](LICENSE).
