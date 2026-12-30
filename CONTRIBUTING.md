# Contributing to `eeg-leakguard`

Thank you for your interest in contributing to `eeg-leakguard`. Contributions of bug reports, documentation improvements, test cases, and feature implementations are welcome.

## Project Scope & Core Principles

- **Minimal core dependencies**: Core runtime under `src/eeg_leakguard/` must depend strictly on `numpy`, `scipy`, and the Python standard library. Optional integrations (`scikit-learn`, `mne`, `torch`) must remain lazy-imported inside `adapters.py` and listed solely as optional extras in `pyproject.toml`.
- **Zero test contamination**: Calibration scaling fits strictly on validation data; OOD scorers fit strictly on training data.
- **Determinism**: Any synthetic generator, benchmark, or randomized helper must accept an explicit `seed` and use `numpy.random.default_rng(seed)`.
- **Data & privacy hygiene**: Never commit raw biosignal binaries (`*.edf`, `*.bdf`, `*.set`, `*.fdt`, `*.fif`, `*.vhdr`, `*.eeg`, `*.cnt`, `*.mat`), private clinical datasets, local absolute paths, emails, or tokens. Keep all test fixtures under 1 MB.
- **No fabricated citations**: Every bibliographic reference or DOI added to docs, docstrings, or `docs/REFERENCES.md` must be verified against Crossref, OpenAlex, DataCite, arXiv, or the publisher record.

## Development Setup

```bash
pip install -e ".[dev]"
```

Run the test suite, coverage, and linter:

```bash
pytest --cov=eeg_leakguard --cov-report=term-missing
ruff check src tests experiments
```

Confirm core imports do not pull in optional libraries:

```bash
python -c "import sys, eeg_leakguard; assert not ({'sklearn', 'mne', 'torch'} & set(sys.modules))"
```

## Making Changes

1. Open an issue first for substantial API, schema, or mathematical changes.
2. Follow `docs/API_SPEC.md` and preserve backwards compatibility with `SCHEMA_VERSION = "1.0.0"` unless proposing a versioned schema bump.
3. Use `from __future__ import annotations`, complete type annotations, NumPy-style docstrings, and explicit `encoding="utf-8"` for text file I/O.
4. Add analytical or planted-leakage unit tests covering edge cases (`NaN`/`Inf`, single-class folds/subjects, imbalanced subjects, zero-variance features, empty splits, unsorted timestamps).
5. Keep commits focused and descriptive. Use [Conventional Commits](https://www.conventionalcommits.org/) style prefixes (e.g., `feat:`, `fix:`, `docs:`, `test:`).

## Code Review & AI Assistance

- Human maintainers review every pull request for scientific correctness, mathematical fidelity, and test coverage.
- Contributors using AI coding assistants should disclose tool usage and confirm they have verified all generated code, tests, and citations. See [docs/ai_disclosure.md](docs/ai_disclosure.md) for the project policy.

## License

By contributing, you agree that your contributions will be licensed under the MIT License (see [LICENSE](LICENSE)).
