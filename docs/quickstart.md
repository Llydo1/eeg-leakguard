# Quickstart Guide

`eeg-leakguard` audits biosignal machine learning pipelines for split leakage, sliding-window overlap and near-duplicates, subject-masked calibration error, and train-only out-of-distribution (OOD) detection. Core runtime requires **only** `numpy`, `scipy`, and the Python standard library (`>=3.10`).

## Installation

```bash
# Core library + CLI (NumPy + SciPy only)
pip install eeg-leakguard

# Optional lazy-imported framework adapters
pip install "eeg-leakguard[sklearn]"
pip install "eeg-leakguard[mne]"
pip install "eeg-leakguard[torch]"
pip install "eeg-leakguard[all]"
```

From a local clone:

```bash
pip install -e ".[dev]"
```

## Python API Across All Four Core Modules

```python
import numpy as np
import eeg_leakguard as lg

# 1. Split integrity: subject/session/block hierarchy & temporal gap
split_res = lg.audit_splits(
    splits=split_labels,         # e.g., ["train", "val", "test", ...]
    subjects=subject_ids,        # BIDS-safe scoping prevents cross-subject ses-01 collisions
    sessions=session_ids,
    blocks=block_ids,
    timestamps=epoch_onsets_sec,
    labels=y,
    min_temporal_gap=5.0,
)

# 2. Sliding-window overlap, guard bands, exact hashes & near-duplicates
overlap_res = lg.audit_overlap(
    splits=split_labels,
    starts=window_starts_sec,
    ends=window_ends_sec,
    groups=recording_ids,
    guard_band=2.0,
    windows=epoch_arrays,        # shape (N, ...)
    metric="cosine",             # or "pearson"
    threshold=0.99,
)

# Optional guard-band sensitivity curve
curve = lg.audit_guard_band_curve(
    starts=window_starts_sec,
    ends=window_ends_sec,
    splits=split_labels,
    guard_bands=[0.0, 2.0, 5.0, 10.0, 20.0, 30.0],
    groups=recording_ids,
    eval_split="test",
    y_true=y_true,
    y_pred=y_pred,
)

# 3. Subject-aware calibration + strictly validation-only temperature scaling
cal_res = lg.audit_calibration(
    y_true=y_test,
    logits=logits_test,
    subjects=subjects_test,
    val_logits=logits_val,       # TemperatureScaler fits strictly on validation data
    val_y_true=y_val,
    n_bins=15,
    binning_strategy="uniform",  # or "quantile"
    max_pooled_macro_gap=0.05,
)

# 4. Train-only OOD detection (safe for high-dimensional p > n embeddings)
ood_res = lg.audit_ood(
    method="mahalanobis",            # "msp", "mahalanobis", or "knn"
    X_train=emb_train,
    y_train=y_train,
    X_id_test=emb_id_test,
    X_ood_test=emb_ood_test,
    covariance_method="ledoit_wolf", # or "ridge"
    class_conditional=True,
)

# Assemble a versioned RFC-8259 JSON report with deterministic SHA-256 fingerprints
report = lg.AuditReport(
    input_fingerprints=[
        lg.fingerprint_array(epoch_arrays, name="epoch_windows"),
        lg.fingerprint_array(emb_train, name="train_embeddings"),
    ],
    splits=split_res,
    overlap=overlap_res,
    calibration=cal_res,
    ood=ood_res,
).finalize()

report.write_json("audit_report.json")
print("Status:", report.status.value, "Exit code:", int(report.exit_code))
```

## CLI `audit-all` CI Gate

All subcommands emit strict RFC-8259 JSON (`allow_nan=False`) and deterministic exit codes: `0` (`OK`), `1` (`RUNTIME_ERROR`), `2` (`LEAKAGE_DETECTED`), `3` (`QUALITY_THRESHOLD_FAILED`), `4` (`INPUT_VALIDATION_ERROR`).

Create `audit_config.json`:

```json
{
  "strict": true,
  "splits": {
    "input": "metadata.csv",
    "min_temporal_gap": 5.0
  },
  "overlap": {
    "metadata": "windows.csv",
    "windows": "epochs.npz",
    "guard_band": 2.0,
    "metric": "cosine",
    "threshold": 0.99
  },
  "calibration": {
    "input": "test_preds.npz",
    "val_input": "val_preds.npz",
    "max_pooled_macro_gap": 0.05
  },
  "ood": {
    "input": "embeddings.npz",
    "method": "mahalanobis",
    "covariance_method": "ledoit_wolf",
    "min_auroc": 0.80,
    "max_fpr95": 0.50
  }
}
```

Run as a CI gate:

```bash
eeg-leakguard audit-all --config audit_config.json --strict --out audit_report.json
```

Individual subcommands are also available: `audit-splits`, `audit-overlap`, `audit-calibration`, and `audit-ood` (plus `--version`). See [`docs/API_SPEC.md`](API_SPEC.md) for exact column/key conventions and exit-code precedence.

## Lazy Framework Adapters

Optional libraries are imported strictly inside adapter calls so core imports stay lightweight.

```python
# scikit-learn cross-validation splitters
folds = lg.from_sklearn_cv(splitter, X, y=y, groups=subjects)
cv_res = lg.audit_cv_splits(folds, subjects=subjects, labels=y)

# MNE-Python Epochs metadata (+ optional waveform extraction)
payload = lg.from_mne_epochs(
    epochs,
    subject_col="subject",
    session_col="session",
    block_col="block",
    split_col="split",
    extract_data=True,
)
split_res = lg.audit_splits(
    splits=payload["splits"],
    subjects=payload["subjects"],
    sessions=payload["sessions"],
    blocks=payload["blocks"],
    timestamps=payload["timestamps"],
    labels=payload["labels"],
)

# PyTorch logits / labels (detached on CPU as float64 / int64 NumPy arrays)
logits_np, y_np = lg.from_torch_logits(logits_tensor, y_true=targets_tensor)
```

## Auditing Public OpenNeuro `CC0` Datasets

Two public `CC0` EEG-BIDS benchmarks are supported as reference integration targets (never bundled in this repository):

1. **OpenNeuro `ds003969`** — *Meditation vs thinking task* (Delorme & Braboszcz, `doi:10.18112/openneuro.ds003969.v1.0.0`, `CC0`).
2. **OpenNeuro `ds004504`** — *AD/FTD/Healthy resting-state EEG* (Miltiadous et al., DataCite-resolved `doi:10.18112/openneuro.ds004504.v1.0.8`, `CC0`; snapshot `1.0.9` is published on OpenNeuro).

Typical workflow after downloading either dataset locally with `openneuro-py` or `datalad`:

1. Load BIDS recordings into `MNE-Python` (`mne_bids.read_raw_bids`) and attach `subject`, `session`, `block`, and `split` columns to `epochs.metadata`.
2. Call `lg.from_mne_epochs(epochs, extract_data=False)` to audit splits and window intervals without duplicating raw arrays, or export a lightweight CSV/TSV (`split,subject,session,block,start,end,label`) and run:

```bash
eeg-leakguard audit-splits --input ds004504_epochs_meta.csv --min-temporal-gap 5.0 --out ds004504_report.json
```

See [`experiments/README.md`](../experiments/README.md) for the runnable synthetic benchmark (`SYNTHETIC_EEG_BENCHMARK_DEMO`) included in this repository.
