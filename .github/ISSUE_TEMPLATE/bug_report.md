---
name: Bug report
about: Report an unexpected error, incorrect metric, missed leakage, or false positive.
title: "[BUG] "
labels: bug
assignees: ""
---

## Summary
A concise description of the bug.

## Environment
- `eeg-leakguard` version: (e.g. `0.1.0`)
- Python version: (e.g. `3.11`)
- `numpy` / `scipy` versions:
- Optional extras installed (`sklearn`, `mne`, `torch`):
- OS:

## Minimal Reproducible Example
Please use small synthetic arrays (never attach private clinical data or large raw EEG binaries).

```python
import numpy as np
import eeg_leakguard as lg

# Minimal script reproducing the issue
```

## Expected Behavior
What should happen (including expected metric value, finding code, or CLI exit code)?

## Actual Behavior
Include full traceback or relevant excerpt from `audit_report.json`.
