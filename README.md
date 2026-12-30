# eeg-leakguard

[![CI](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Llydo1/eeg-leakguard/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25790368.svg)](https://doi.org/10.5281/zenodo.25790368)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Lightweight, framework-agnostic auditing for biosignal machine learning pipelines (EEG, ECG, and other subject/session-structured physiological time series). Core runtime depends strictly on **`numpy`**, **`scipy`**, and the Python standard library (`>=3.10`).

![eeg-leakguard v0.2.0 real OpenNeuro EEG audits across 116 participants: split leakage rank inversion, pooled vs subject-macro ECE, and OOD detection](docs/assets/audit_overview.png)

*Derived from real public `CC0` OpenNeuro EEG recordings (`data_source = "REAL_OPENNEURO:ds004504+ds003969+ds006110"`, `N = 116` participants, `54,277` kept 4 s epochs at `128 Hz`, `1–45 Hz`, CAR, 50% overlap) summarized in [`experiments/real_openneuro_audit_summary.json`](experiments/real_openneuro_audit_summary.json) and reproduced in [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark).*

## Real OpenNeuro EEG Validation Summary (`v0.2.0`)

Audits executed across 3 fixed seeds `(42, 123, 2026)` with 5-fold splits:

| Dataset (`CC0`, OpenNeuro) | Evaluated Check | Key Measured Result |
| --- | --- | --- |
| [`ds004504` v1.0.9](https://doi.org/10.18112/openneuro.ds004504.v1.0.9) (`N = 88`, 3-class AD/FTD/CN, `33,006` ep) | Split leakage & rank inversion (`random_epoch` `exit=2` vs `groupkfold_5` `exit=0`) | `CompactEEGNet` drops `0.922 → 0.501` (`-0.417` subject-cluster gap); `BandPowerLogReg` drops `0.846 → 0.547` (`-0.282`). Ranking flips completely (`EEGNet` `#1 → #3`, `BandPowerLogReg` `#4 → #1`). |
| [`ds004504` v1.0.9](https://doi.org/10.18112/openneuro.ds004504.v1.0.9) (`N = 88` 3-class; `N = 65` AD vs CN) | Subject-aware calibration & global `T*` trade-off (`groupkfold_5`) | Pooled ECE hides per-subject miscalibration (`CompactEEGNet` 3-class: `0.142` pooled vs `0.298` macro, gap `0.156`). Val-only global `T*` worsens per-subject NLL for **`39.0%–51.7%`** (3-class) and **`52.4%–59.8%`** (AD vs CN) of subjects. |
| [`ds003969` v1.0.0](https://doi.org/10.18112/openneuro.ds003969.v1.0.0) (`N = 16`, meditation vs thinking, `8,906` ep) | Cross-subject & within-subject temporal leakage | `random_epoch` (`exit=2`, `2,795` fold-0 overlaps) inflates `CompactEEGNet` to `0.907`; `groupkfold_5` (`exit=0`) drops all 4 models to chance (`0.495–0.519`). Naive full-recording filtering triggers `31` overlap violations (`exit=2`). |
| [`ds006110` v1.2.2](https://doi.org/10.18112/openneuro.ds006110.v1.2.2) (`N = 12`, `12,365` ep) + cross-dataset | Real-EEG OOD detection (log-bandpower, 15 seed-folds, `higher_is_ood`) | Mahalanobis (Ledoit-Wolf) detects eyes-open video (**`0.892`**), post-psilocybin `ses-02` rest (**`0.803`** vs `0.674` raw L2 / `0.429` unit-norm kNN), and cross-dataset `ds004504 → ds003969` (**`0.861`**), while same-hardware clinical FTD remains near chance (**`0.559`**). |

Full per-model metrics, subject-cluster bootstrap 95% CIs, AUPRC, `FPR@95TPR`, shrinkage coefficients, and source artifact SHA-256 digests are recorded in [`experiments/real_openneuro_audit_summary.json`](experiments/real_openneuro_audit_summary.json).

## Why `eeg-leakguard`?

`eeg-leakguard` complements general-purpose splitters and EEG toolboxes by auditing exported pipeline outputs across four failure modes:

| Capability | `sklearn` `GroupKFold` | `MNE-Python` | `eeg-leakguard` |
| --- | :---: | :---: | :---: |
| Hierarchical subject / session / block & temporal-gap leakage audit | Generates grouped splits (does not audit arbitrary exports) | Recording/epoch tooling (no split audit) | BIDS-safe entity & temporal-gap audit |
| Sliding-window overlap, guard-band curve & hash/near-duplicate detection | Out of scope | Out of scope | Sweep-line `O(N log N + V log N)` + blocked pairwise near-dups |
| Subject-macro vs pooled ECE + val-only temperature scaling | Out of scope | Out of scope | Subject-macro ECE/Brier/NLL + `fit_split="val"` |
| Train-only `p > n` OOD detection (Ledoit-Wolf Maha, MSP, kNN) | Out of scope | Out of scope | `fit_split="train"` with standardized option |
| Versioned RFC-8259 JSON report + CI exit codes (`0/1/2/3/4`) | Out of scope | Out of scope | SHA-256 fingerprinted JSON + Draft 2020-12 schema |

## Audit Pipeline Architecture

```mermaid
flowchart LR
    A["EEG / ECG Pipeline Outputs<br/>(splits, windows, logits, embeddings)"] --> B["1. splits<br/>Subject/Session/Block/Gap"]
    A --> C["2. overlap<br/>Interval/Guard-Band/Duplicates"]
    A --> D["3. calibration<br/>Subject-Macro ECE & Val Temp Scale"]
    A --> E["4. ood<br/>MSP / Ledoit-Wolf Maha / kNN"]
    B --> F["AuditReport<br/>(audit_report.json + SHA-256)"]
    C --> F
    D --> F
    E --> F
    F --> G["CI Exit Code<br/>0 OK | 1 Runtime | 2 Leak | 3 Quality | 4 Input"]
```

## Installation

```bash
# Core library + CLI from release v0.2.0 (NumPy + SciPy only)
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@v0.2.0"

# Or install latest main
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@main"

# Or clone locally with optional lazy-imported framework adapters
git clone https://github.com/Llydo1/eeg-leakguard.git
cd eeg-leakguard
pip install -e .
pip install -e ".[sklearn]"   # or .[mne], .[torch], .[all], .[dev]
```

## Quickstart (Copy-Paste Runnable)

```python
import numpy as np
import eeg_leakguard as lg

rng = np.random.default_rng(42)
splits = np.array(["train"] * 60 + ["val"] * 20 + ["test"] * 20)
subjects = np.array([f"sub-{i // 10:02d}" for i in range(100)])
starts = np.arange(100, dtype=float) * 2.0
ends = starts + 4.0
subjects[-1], starts[-1], ends[-1] = "sub-00", 2.0, 6.0  # planted leak

y_test = rng.integers(0, 3, 200)
y_val = rng.integers(0, 3, 100)
test_logits = np.eye(3)[y_test] * 2.0 + rng.normal(0.0, 2.0, (200, 3))
val_logits = np.eye(3)[y_val] * 2.0 + rng.normal(0.0, 2.0, (100, 3))

# Correlated p > n embeddings (p=64, n_train=40) with covariance-violating OOD shift
idx = np.arange(64)
cov_id = 0.85 ** np.abs(idx[:, None] - idx[None, :])
chol_id = np.linalg.cholesky(cov_id)
X_train = rng.normal(size=(40, 64)) @ chol_id.T
X_id_test = rng.normal(size=(30, 64)) @ chol_id.T
cov_ood = (-0.65) ** np.abs(idx[:, None] - idx[None, :])
X_ood_test = rng.normal(size=(30, 64)) @ np.linalg.cholesky(cov_ood).T

sp = lg.audit_splits(splits=splits, subjects=subjects, timestamps=starts, min_temporal_gap=5.0)
ov = lg.audit_overlap(splits=splits, starts=starts, ends=ends, groups=subjects, guard_band=2.0)
cal = lg.audit_calibration(
    y_true=y_test,
    logits=test_logits,
    subjects=np.repeat([f"sub-{i}" for i in range(4)], [140, 20, 20, 20]),
    val_logits=val_logits,
    val_y_true=y_val,
    n_bins=10,
)
ood = lg.audit_ood(
    method="mahalanobis",
    X_train=X_train,
    X_id_test=X_id_test,
    X_ood_test=X_ood_test,
    covariance_method="ledoit_wolf",
)
report = lg.AuditReport(splits=sp, overlap=ov, calibration=cal, ood=ood).finalize()
print(f"status={report.status.value} exit_code={int(report.exit_code)}")
print(f"subject_overlaps={sp.subject_overlaps}")
print(f"interval_overlaps={ov.cross_split_interval_overlaps} guard_violations={ov.guard_band_violations}")
print(f"pooled_ece={cal.pooled_ece:.3f} macro_ece={cal.subject_macro_ece:.3f} T*={cal.temperature_scaling.temperature:.3f}")
print(f"ood_auroc={ood.auroc:.3f} fpr95={ood.fpr_at_95_tpr:.3f} shrink={ood.shrinkage_alpha:.3f}")
```

Expected output:

```text
status=fail exit_code=2
subject_overlaps={'train__test': ['sub-00']}
interval_overlaps=3 guard_violations=1
pooled_ece=0.202 macro_ece=0.287 T*=2.044
ood_auroc=0.999 fpr95=0.000 shrink=0.230
```

Regenerate the real-EEG overview figure directly from the committed summary JSON, or run the offline synthetic API smoke demo (`TOY_API_DEMO`):

```bash
python experiments/plot_real_openneuro_overview.py
python experiments/run_biosignal_audit_demo.py --seed 42 --out experiments/sample_audit_report.json --summary-out experiments/sample_audit_summary.md
```

## GitHub Actions CI Gate

```yaml
- name: Audit biosignal ML pipeline
  run: |
    eeg-leakguard audit-all \
      --config audit_config.json \
      --strict \
      --format markdown \
      --out audit_report.json >> "$GITHUB_STEP_SUMMARY"
  # Fails CI automatically: 0 OK | 2 leakage | 3 quality | 4 input error
```

### Exit Codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `OK` | Audit completed cleanly (warnings permitted unless `--strict`) |
| `1` | `RUNTIME_ERROR` | Unexpected runtime or I/O error |
| `2` | `LEAKAGE_DETECTED` | Split, temporal-gap, window-overlap, guard-band, or duplicate leakage detected |
| `3` | `QUALITY_THRESHOLD_FAILED` | Calibration or OOD quality threshold failed (no leakage detected) |
| `4` | `INPUT_VALIDATION_ERROR` | Invalid input files, shapes, dtypes, or configuration |

## Scope & Limitations

- `eeg-leakguard` audits **exported** splits, window intervals/features, predictions/logits, and embeddings. It does not intercept in-pipeline preprocessing fit steps (e.g., ICA, CSP, scalers, or artifact rejection fitted before splitting).
- Raw OpenNeuro EEG binaries are not bundled; see [`openneuro-eeg-benchmark`](https://github.com/Llydo1/openneuro-eeg-benchmark) for end-to-end preprocessing and model-training reproduction scripts.
- `experiments/run_biosignal_audit_demo.py` is a lightweight offline synthetic API smoke demo (`TOY_API_DEMO`), separate from the real OpenNeuro validation in [`experiments/real_openneuro_audit_summary.json`](experiments/real_openneuro_audit_summary.json).

## Documentation Map

- [Documentation Index](docs/README.md) — role-based entry point
- [Quickstart Guide](docs/quickstart.md) — Python API, CLI `audit-all`, and lazy adapters (`sklearn`, `MNE-Python`, `PyTorch`)
- [Real-EEG Audit Summary](experiments/real_openneuro_audit_summary.json) — derived 116-participant OpenNeuro validation metrics and SHA-256 digests
- [Experiments & Demo (`experiments/`)](experiments/README.md) — figure regeneration and offline synthetic API smoke demo
- [API & Mathematical Specification](docs/API_SPEC.md) — formulas, signatures, CLI formats, and edge-case policy
- [References](docs/REFERENCES.md) — verified bibliographic citations and versioned OpenNeuro dataset DOIs
- [AI Usage Disclosure](docs/ai_disclosure.md) — AI assistance and human verification record
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Citation (`CITATION.cff`)](CITATION.cff)

## Citation

If you use `eeg-leakguard` in research or software, please cite it via [`CITATION.cff`](CITATION.cff):

- **Concept DOI** (always resolves to the latest release): [`10.5281/zenodo.25790368`](https://doi.org/10.5281/zenodo.25790368)
- **Superseded `v0.1.0` Version DOI**: [`10.5281/zenodo.25790369`](https://doi.org/10.5281/zenodo.25790369) (superseded by `v0.2.0`; cite the Concept DOI or the `v0.2.0` Zenodo Version DOI once minted)

## License

MIT License — Copyright (c) 2026 Ngô Trần Anh Quân. See [LICENSE](LICENSE).
