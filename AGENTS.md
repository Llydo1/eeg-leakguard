# AGENTS.md — `eeg-leakguard`

> Self-contained engineering and scientific constitution for **`eeg-leakguard`**. Any agent working in this repository follows ONLY this file (and project docs inside this repo).

## 1. Mission & Scope

**`eeg-leakguard`** is a lightweight, framework-agnostic Python library and CLI for automated auditing of biosignal machine learning pipelines (EEG, ECG, and other subject/session-structured physiological time series).

### Core Audit Modules (In Scope)
1. **Split Integrity (`splits`)**: Detect subject, session, block/recording-group, and temporal-gap leakage across train/val/test partitions and cross-validation folds.
2. **Window Overlap & Near-Duplicates (`overlap`)**: Detect sliding-window interval overlap across splits, adjacent-epoch guard-band violations (within-recording temporal autocorrelation leakage), exact content hashes, and cosine / normalized-correlation near-duplicates.
3. **Subject-Aware Calibration (`calibration`)**: Compute **subject-macro ECE** (`subject_macro_ece`, `subject_ece_std`, per-subject breakdown) alongside **pooled ECE** (`pooled_ece`), Brier score, NLL, reliability-bin summaries, and fit-on-validation-only temperature scaling. Explicitly flag large pooled-vs-subject-macro divergence caused by unequal epoch counts per subject.
4. **Out-of-Distribution Detection (`ood`)**: Train-only fitted OOD scorers — Maximum Softmax Probability (`MSP`), Regularized Mahalanobis distance (analytical Ledoit-Wolf shrinkage and ridge `eps * I` safe for `p > n`), and kNN distance (`L2` / `cosine`) — evaluated with `AUROC`, `AUPRC`, and `FPR@95TPR`.
5. **CLI & Optional Adapters (`cli`, `adapters`)**: Unified `eeg-leakguard` CLI (`audit-splits`, `audit-overlap`, `audit-calibration`, `audit-ood`, `audit-all`) emitting versioned `audit_report.json` with deterministic CI exit codes, plus lightweight optional adapters for `scikit-learn`, `MNE-Python`, and `PyTorch`.

### Explicit Non-Goals (Out of Scope)
- Do **not** build a heavy deep-learning training framework or bundle large pretrained weights.
- Do **not** add heavy runtime dependencies to core installation. **Core runtime depends strictly on `numpy` and `scipy`** (plus Python stdlib); `scikit-learn`, `mne`, and `torch` belong solely in optional extras (`[sklearn]`, `[mne]`, `[torch]`).
- Do **not** turn `eeg-leakguard` into a thin single-function wrapper; every module must carry nontrivial, well-tested statistical/algorithmic logic suitable for peer-reviewed scientific software (`JOSS`).
- Do **not** ingest private clinical data, non-public datasets, or files outside this repository.

## 2. Scientific & Mathematical Discipline

1. **Strict Train-Only Fitting (Zero Test Contamination)**:
   - Calibration temperature scaling fits strictly on validation logits/probabilities and evaluates on held-out test data.
   - OOD statistics (class/pooled means, regularized covariance inverses, kNN reference bank) fit strictly on in-distribution training representations, never peeking at test or OOD samples.
2. **Determinism & Auditability**:
   - Every synthetic generator, bootstrap interval, and benchmark accepts an explicit `seed` (`numpy.random.default_rng(seed)`).
   - Every `audit_report.json` records `schema_version`, `package_version`, exact `config`, and deterministic SHA-256 fingerprints of audited inputs.
   - Never hardcode metrics in docs/reports or tune random seeds to inflate scores.
3. **Ground-Truth-First Verification**:
   - Analytical toy tests are mandatory: e.g., `ECE == 0` when predicted probabilities match empirical frequencies; temperature scaling never increases validation NLL; Mahalanobis achieves `AUROC == 1.0` on well-separated Gaussians; `p > n` singular covariance does not crash or return `NaN`.
   - Every leakage detector must achieve `100%` recall on planted leakage scenarios and `0%` false positives on verified clean splits.
   - Mandatory edge-case matrix: `NaN`/`Inf` inputs, single-class folds or subjects, severely imbalanced epoch counts across subjects, zero-variance features, unsorted or overlapping timestamps, empty splits.
4. **Zero Fabricated Citations or DOIs**:
   - Every citation in docstrings, `README.md`, `CITATION.cff`, or `paper/paper.bib` must be verified against Crossref, OpenNeuro, or the publisher record before writing.
   - Verified `CC0` public benchmark datasets for integration demos:
     - OpenNeuro `ds003969` (*Meditation vs thinking task*, Delorme & Braboszcz, `doi:10.18112/openneuro.ds003969.v1.0.0`, `CC0`)
     - OpenNeuro `ds004504` (*AD/FTD/Healthy resting-state EEG*, Miltiadous et al., `doi:10.18112/openneuro.ds004504.v1.0.9`, `CC0`)

## 3. Repository Layout

```text
eeg-leakguard/
├── AGENTS.md
├── README.md
├── LICENSE                       # MIT
├── CITATION.cff
├── CONTRIBUTING.md
├── CHANGELOG.md
├── pyproject.toml
├── .github/workflows/ci.yml
├── src/eeg_leakguard/
│   ├── __init__.py
│   ├── schema.py                 # Versioned dataclasses/JSON schema & exit codes
│   ├── splits.py                 # Subject / session / block / temporal-gap audits
│   ├── overlap.py                # Sliding-window interval overlap & near-duplicates
│   ├── calibration.py            # Subject-macro ECE, pooled ECE, Brier, NLL, temp scaling
│   ├── ood.py                    # MSP, shrunk Mahalanobis, L2/cosine kNN, AUROC/FPR@95TPR
│   ├── adapters.py               # Optional lightweight adapters (sklearn / MNE / PyTorch)
│   └── cli.py                    # CLI entry point & deterministic JSON/exit-code output
├── tests/                        # Unit, analytical, planted-leakage, and edge-case tests
├── experiments/                  # Reproducible CC0 validation scripts (lightweight logs only)
├── docs/                         # API_SPEC.md, quickstart, tutorials, ai_disclosure.md
└── paper/                        # JOSS paper.md + paper.bib (with AI Usage Disclosure)
```

## 4. Coding, Packaging & Environment Rules

- **Python Support**: Target Python `>=3.10` (verify locally and in CI across `3.10`, `3.11`, `3.12`, plus local interpreter). Use `from __future__ import annotations`, complete type annotations, and NumPy-style docstrings.
- **File I/O & Shell**: Always pass `encoding="utf-8"` when reading/writing text files. On Windows PowerShell 5.1, never chain commands with `&&` or `||` (use `;` and inspect `$LASTEXITCODE`).
- **Data & Privacy Hygiene**:
  - Never commit raw biosignal binaries (`*.edf`, `*.bdf`, `*.set`, `*.fdt`, `*.fif`, `*.vhdr`, `*.eeg`, `*.cnt`, `*.mat`) or large caches.
  - Keep all test fixtures under `< 1 MB` (synthetic arrays or tiny derived metadata CSVs).
  - Never write local absolute user paths, tokens, emails, or external private repo paths into source, tests, docs, or git history.
- **Open-Source & JOSS Discipline**:
  - Develop via clean, atomic, organic commits over time (avoid single-day bulk repo dumps; JOSS requires `> 6 months` of public development history before submission).
  - Maintain `docs/ai_disclosure.md` and the `AI Usage Disclosure` section of `paper/paper.md` transparently documenting tools/models used, scope (scaffolding, tests, refactoring, copy-editing), and human verification by the author (`Ngô Trần Anh Quân`).
  - Human author handles all editorial/reviewer discussions directly (no AI-generated reviewer responses).

## 5. Quality & Verification Gates

Before marking any implementation stage complete:
1. `pytest --cov=eeg_leakguard --cov-report=term-missing` passes `100%` with line coverage `>= 90%`.
2. Core imports (`import eeg_leakguard`) succeed with only `numpy` and `scipy` installed (no accidental required imports of `sklearn`, `mne`, or `torch`).
3. Clean package build (`python -m build`) installs cleanly into a fresh virtual environment and `eeg-leakguard audit-all` produces schema-valid `audit_report.json` with exact documented exit codes (`0` clean, non-zero on leakage / failure).
4. Privacy grep confirms zero leaked local paths, credentials, or external workspace references.

## 6. Human-in-the-Loop Checkpoints

The project owner (`Ngô Trần Anh Quân`) explicitly reviews and approves:
1. **Stage 0 Gate**: Public Python API signatures, `audit_report.json` schema, CLI exit codes, and exact mathematical definitions of all four audit modules before Stage 1 core implementation begins.
2. **Release Gate**: Real `CC0` integration outputs, test coverage report, and pre-push privacy audit.
3. **Publication Gate**: Final editing of *Statement of Need* & *AI Usage Disclosure*, GitHub public repo creation, release tagging (`v0.1.0`+), Zenodo DOI linking, PyPI publishing, and JOSS submission (once `> 6 months` public history is satisfied).
