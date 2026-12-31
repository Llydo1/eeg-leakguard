# Quickstart Guide

`eeg-leakguard` checks exported biosignal ML artifacts for split leakage, sliding-window overlap and near-duplicates, subject-level calibration failure modes, and train-only out-of-distribution (OOD) detection. Core runtime requires only `numpy`, `scipy`, and the Python standard library (`>=3.10`).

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

## Self-Contained Python Walkthrough

This script runs standalone using only `numpy` and `eeg_leakguard`:

```python
import numpy as np
import eeg_leakguard as lg

rng = np.random.default_rng(42)

# 1. Splits and 50%-overlapping 4 s sliding windows with one planted leak
splits = np.array(["train"] * 60 + ["val"] * 20 + ["test"] * 20)
subjects = np.array([f"sub-{i // 10:02d}" for i in range(100)])
sessions = np.full(100, "ses-01")
blocks = np.full(100, "run-01")
starts = np.arange(100, dtype=float) * 2.0
ends = starts + 4.0
labels = rng.integers(0, 2, size=100)
features = rng.normal(0.0, 1.0, size=(100, 16))
subjects[-1], starts[-1], ends[-1] = "sub-00", 2.0, 6.0

split_res = lg.audit_splits(
    splits=splits,
    subjects=subjects,
    sessions=sessions,
    blocks=blocks,
    timestamps=starts,
    labels=labels,
    min_temporal_gap=5.0,
)

groups = [f"{s}/{se}/{b}" for s, se, b in zip(subjects, sessions, blocks)]
overlap_res = lg.audit_overlap(
    splits=splits,
    starts=starts,
    ends=ends,
    groups=groups,
    guard_band=2.0,
    windows=features,
    metric="pearson",
    threshold=0.99,
)

curve = lg.audit_guard_band_curve(
    starts=starts,
    ends=ends,
    splits=splits,
    guard_bands=[0.0, 2.0, 5.0, 10.0],
    groups=groups,
    eval_split="test",
    y_true=labels,
    y_pred=labels,  # replace with real model predictions
)

# 2. Multi-label calibration cohort: sub-0 well-calibrated (240), sub-1..3 overconfident (60 each)
cal_subjects = np.repeat([f"sub-{i:02d}" for i in range(4)], [240, 60, 60, 60])
base_test = rng.normal(0.0, 1.5, size=(420, 3))
p_test = np.exp(base_test - base_test.max(axis=1, keepdims=True))
p_test /= p_test.sum(axis=1, keepdims=True)
y_test = np.array([rng.choice(3, p=row) for row in p_test], dtype=np.int64)
test_logits = base_test.copy()
test_logits[240:] *= 3.5

base_val = rng.normal(0.0, 1.5, size=(200, 3))
p_val = np.exp(base_val - base_val.max(axis=1, keepdims=True))
p_val /= p_val.sum(axis=1, keepdims=True)
y_val = np.array([rng.choice(3, p=row) for row in p_val], dtype=np.int64)
val_logits = base_val * 2.0

cal_res = lg.audit_calibration(
    y_true=y_test,
    logits=test_logits,
    subjects=cal_subjects,
    val_logits=val_logits,
    val_y_true=y_val,
    n_bins=10,
    binning_strategy="uniform",
    max_pooled_macro_gap=0.05,
)

# 3. High-dimensional (p > n) correlated Toeplitz embeddings (p=96, n_train=45)
p = 96
idx = np.arange(p)
cov_id = 0.6 ** np.abs(idx[:, None] - idx[None, :])
_, eigvecs = np.linalg.eigh(cov_id)
chol_id = np.linalg.cholesky(cov_id)
X_train = rng.normal(size=(45, p)) @ chol_id.T
X_id_test = rng.normal(size=(40, p)) @ chol_id.T
X_ood_test = rng.normal(size=(40, p)) @ chol_id.T + 5.0 * eigvecs[:, 0]

ood_res = lg.audit_ood(
    method="mahalanobis",
    X_train=X_train,
    X_id_test=X_id_test,
    X_ood_test=X_ood_test,
    covariance_method="ledoit_wolf",
)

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
print(f"status={report.status.value} exit_code={int(report.exit_code)}")
print(f"cal_findings={[f.code for f in cal_res.findings]}")
print(f"pooled_ece={cal_res.pooled_ece:.3f} macro_ece={cal_res.subject_macro_ece:.3f}")
print(f"ood_auroc={ood_res.auroc:.3f} fpr95={ood_res.fpr_at_95_tpr:.3f} shrink={ood_res.shrinkage_alpha:.3f}")
```

Output:

```text
status=fail exit_code=2
cal_findings=['CALIBRATION_POOLED_MACRO_DIVERGENCE']
pooled_ece=0.124 macro_ece=0.205
ood_auroc=0.943 fpr95=0.275 shrink=0.629
```

For single-label-per-subject clinical cohorts (where each patient carries one diagnosis label across all epochs), use `lg.compute_subject_level_calibration(logits, y_true, subjects)` (also attached automatically as `cal_res.subject_level_summary` when every subject has a single unique label). For real OpenNeuro validation numbers, see [`experiments/real_openneuro_audit_summary.json`](../experiments/real_openneuro_audit_summary.json).

## CLI `audit-all` Configuration

All subcommands emit strict JSON (never `NaN` or `Infinity`) and deterministic exit codes: `0` (`OK`), `1` (`RUNTIME_ERROR`), `2` (`LEAKAGE_DETECTED`), `3` (`QUALITY_THRESHOLD_FAILED`), `4` (`INPUT_VALIDATION_ERROR`).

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
    "val_subjects": "val_subjects.csv",
    "max_pooled_macro_gap": 0.05
  },
  "ood": {
    "input": "embeddings.npz",
    "method": "mahalanobis",
    "covariance_method": "ledoit_wolf",
    "standardize": true,
    "min_auroc": 0.80,
    "max_fpr95": 0.50
  }
}
```

Run:

```bash
eeg-leakguard audit-all --config audit_config.json --strict --format markdown --summary --out audit_report.json
```

All subcommands accept `--format {json,text,markdown}` and `--summary` (`--out` always writes JSON). Individual subcommands: `audit-splits`, `audit-overlap`, `audit-calibration` (with `--val-subjects`), and `audit-ood` (with `--standardize`). See [`docs/API_SPEC.md`](API_SPEC.md) for column names and exit-code precedence.

## Lazy Framework Adapters

Optional packages are imported only inside adapter calls:

```python
# scikit-learn cross-validation splitters (.[sklearn])
folds = lg.from_sklearn_cv(splitter, X, y=y, groups=subjects)
cv_res = lg.audit_cv_splits(folds, subjects=subjects, labels=y)

# MNE-Python Epochs metadata (.[mne])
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

# PyTorch logits / labels (.[torch]; detached on CPU as float64 / int64)
logits_np, y_np = lg.from_torch_logits(logits_tensor, y_true=targets_tensor)
```

## Auditing OpenNeuro `CC0` Metadata

External validation covers three public `CC0` datasets (raw recordings are never bundled):

1. **`ds004504`** — *AHEPA AD/FTD/Healthy resting-state EEG* (Miltiadous et al., snapshot [`v1.0.9`](https://openneuro.org/datasets/ds004504/versions/1.0.9); latest resolving DataCite DOI `10.18112/openneuro.ds004504.v1.0.8`, 88 subjects).
2. **`ds003969`** — *Meditation vs thinking task* (Delorme & Braboszcz, `doi:10.18112/openneuro.ds003969.v1.0.0`, 16 subjects).
3. **`ds006110`** — *PsiConnect* (Razi, Stoliker, & Novelli, `doi:10.18112/openneuro.ds006110.v1.2.2`, 12 EEG-only subjects).

```bash
eeg-leakguard audit-splits --input ds004504_epochs_meta.csv --min-temporal-gap 5.0 --out ds004504_report.json
```
