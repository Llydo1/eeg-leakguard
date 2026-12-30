# Quickstart Guide

`eeg-leakguard` audits biosignal machine learning pipelines for split leakage, sliding-window overlap and near-duplicates, subject-masked calibration error, and train-only out-of-distribution (OOD) detection. Core runtime requires **only** `numpy`, `scipy`, and the Python standard library (`>=3.10`).

## Installation

Install directly from the GitHub release tag (PyPI publishing is not yet live):

```bash
# Core library + CLI (NumPy + SciPy only)
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@v0.2.0"

# Or clone and install with optional lazy-imported framework adapters
git clone https://github.com/Llydo1/eeg-leakguard.git
cd eeg-leakguard
pip install -e .
pip install -e ".[sklearn]"   # or .[mne], .[torch], .[all], .[dev]
```

## Self-Contained Python API Walkthrough

The snippet below is fully runnable on its own with only `numpy` and `eeg_leakguard`:

```python
import numpy as np
import eeg_leakguard as lg

rng = np.random.default_rng(42)

# Synthetic 100-window EEG metadata (50%-overlapping 4 s sliding windows)
splits = np.array(["train"] * 60 + ["val"] * 20 + ["test"] * 20)
subjects = np.array([f"sub-{i // 10:02d}" for i in range(100)])
sessions = np.full(100, "ses-01")
blocks = np.full(100, "run-01")
starts = np.arange(100, dtype=float) * 2.0
ends = starts + 4.0
labels = rng.integers(0, 2, size=100)
features = rng.normal(0.0, 1.0, size=(100, 16))

# Plant cross-split subject + window-overlap leakage
subjects[-1], starts[-1], ends[-1] = "sub-00", 2.0, 6.0

# 1. Split integrity: BIDS-safe subject/session/block hierarchy & temporal gap
split_res = lg.audit_splits(
    splits=splits,
    subjects=subjects,
    sessions=sessions,
    blocks=blocks,
    timestamps=starts,
    labels=labels,
    min_temporal_gap=5.0,
)

# 2. Sliding-window overlap, guard bands, exact hashes & near-duplicates
overlap_res = lg.audit_overlap(
    splits=splits,
    starts=starts,
    ends=ends,
    groups=[f"{s}/{se}/{b}" for s, se, b in zip(subjects, sessions, blocks)],
    guard_band=2.0,
    windows=features,
    metric="pearson",        # or "cosine"
    threshold=0.99,
)

# Optional guard-band sensitivity curve
curve = lg.audit_guard_band_curve(
    starts=starts,
    ends=ends,
    splits=splits,
    guard_bands=[0.0, 2.0, 5.0, 10.0],
    groups=[f"{s}/{se}/{b}" for s, se, b in zip(subjects, sessions, blocks)],
    eval_split="test",
    y_true=labels,
    y_pred=labels,           # replace with real model predictions
)

# 3. Subject-aware calibration + strictly validation-only temperature scaling
cal_res = lg.audit_calibration(
    y_true=rng.integers(0, 3, size=200),
    logits=rng.normal(0.0, 2.0, size=(200, 3)),
    subjects=np.repeat([f"sub-{i:02d}" for i in range(4)], [140, 20, 20, 20]),
    val_logits=rng.normal(0.0, 2.0, size=(100, 3)),  # fit_split="val" strictly
    val_y_true=rng.integers(0, 3, size=100),
    n_bins=10,
    binning_strategy="uniform",  # or "quantile"
    max_pooled_macro_gap=0.05,
)

# 4. Train-only OOD detection (safe for high-dimensional p > n embeddings)
X_train = rng.normal(0.0, 1.0, size=(40, 64))
y_train = np.arange(40) % 2
ood_res = lg.audit_ood(
    method="mahalanobis",            # "msp", "mahalanobis", or "knn"
    X_train=X_train,
    y_train=y_train,
    X_id_test=rng.normal(0.0, 1.0, size=(30, 64)),
    X_ood_test=rng.normal(0.8, 1.5, size=(30, 64)),
    covariance_method="ledoit_wolf", # or "ridge"
    class_conditional=True,
)

# Assemble a versioned RFC-8259 JSON report with deterministic SHA-256 fingerprints
report = lg.AuditReport(
    input_fingerprints=[
        lg.fingerprint_array(features, name="epoch_features"),
        lg.fingerprint_array(X_train, name="train_embeddings"),
    ],
    splits=split_res,
    overlap=overlap_res,
    calibration=cal_res,
    ood=ood_res,
).finalize()

report.write_json("audit_report.json")
print("Status:", report.status.value, "Exit code:", int(report.exit_code))
```

For an offline synthetic API smoke demo (`TOY_API_DEMO`) exercising all four modules end-to-end, see [`experiments/run_biosignal_audit_demo.py`](../experiments/run_biosignal_audit_demo.py) and [`experiments/README.md`](../experiments/README.md). For real-data validation across 116 OpenNeuro `CC0` participants, see [`experiments/real_openneuro_audit_summary.json`](../experiments/real_openneuro_audit_summary.json) and [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark).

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
    "metric": "pearson",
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
eeg-leakguard audit-all --config audit_config.json --strict --format markdown --summary --out audit_report.json
```

All subcommands also accept `--format {json,text,markdown}` and `--summary` (`--out` always writes strict RFC-8259 JSON). Individual subcommands are available: `audit-splits`, `audit-overlap`, `audit-calibration`, and `audit-ood` (plus `--version`). See [`docs/API_SPEC.md`](API_SPEC.md) for exact column/key conventions and exit-code precedence.

## Lazy Framework Adapters

Optional libraries are imported strictly inside adapter calls so core imports stay lightweight.

```python
# scikit-learn cross-validation splitters (requires .[sklearn])
folds = lg.from_sklearn_cv(splitter, X, y=y, groups=subjects)
cv_res = lg.audit_cv_splits(folds, subjects=subjects, labels=y)

# MNE-Python Epochs metadata (requires .[mne])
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

# PyTorch logits / labels (requires .[torch]; detached on CPU as float64 / int64)
logits_np, y_np = lg.from_torch_logits(logits_tensor, y_true=targets_tensor)
```

## Auditing Public OpenNeuro `CC0` Datasets

Three public `CC0` EEG-BIDS datasets serve as the external validation suite (raw recordings are never bundled; derived audit summaries are stored in [`experiments/real_openneuro_audit_summary.json`](../experiments/real_openneuro_audit_summary.json)):

1. **OpenNeuro `ds004504`** — *AHEPA AD/FTD/Healthy resting-state EEG* (Miltiadous et al., `doi:10.18112/openneuro.ds004504.v1.0.9`, `CC0`, 88 subjects).
2. **OpenNeuro `ds003969`** — *Meditation vs thinking task* (Delorme & Braboszcz, `doi:10.18112/openneuro.ds003969.v1.0.0`, `CC0`, 16 subjects).
3. **OpenNeuro `ds006110`** — *PsiConnect* (Razi, `doi:10.18112/openneuro.ds006110.v1.2.2`, `CC0`, 12 EEG-only subjects).

After downloading locally and exporting a lightweight metadata table (`split,subject,session,block,start,end,label`), run:

```bash
eeg-leakguard audit-splits --input ds004504_epochs_meta.csv --min-temporal-gap 5.0 --out ds004504_report.json
```
