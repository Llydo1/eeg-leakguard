# Contributing

This is a small personal research tool. Issues, bug reports, and focused pull requests are welcome.

- **Core dependencies:** Keep `src/eeg_leakguard/` strictly on `numpy`, `scipy`, and the Python standard library; optional integrations (`sklearn`, `mne`, `torch`) stay lazy-imported in `adapters.py`.
- **Leakage hygiene:** Fit calibration scaling strictly on validation data and OOD scorers strictly on training data.
- **Data & citations:** Never commit raw biosignal binaries, private data, or local paths. Verify every citation or DOI against Crossref, DataCite, arXiv, or the publisher record.
- **Setup & checks:** Install with `pip install -e ".[dev]"`, then run `pytest -q`, `ruff check src tests experiments`, and confirm `python -c "import sys, eeg_leakguard; assert not ({'sklearn', 'mne', 'torch'} & set(sys.modules))"`.
- **Style:** Use `from __future__ import annotations`, explicit `encoding="utf-8"` for text I/O, and focused commits. By contributing, you agree your changes are licensed under the MIT License ([LICENSE](LICENSE)).
