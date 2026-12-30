# `eeg-leakguard` Documentation

Welcome to the documentation for **`eeg-leakguard` v0.2.0** — a lightweight, NumPy/SciPy-only auditing library and CLI for biosignal machine learning pipelines.

## Choose a Path by Role

| Role | Recommended Starting Points |
| --- | --- |
| **ML Engineer / Practitioner** | [Quickstart Guide](quickstart.md) for copy-paste Python API, CLI `audit-all`, and lazy framework adapters (`scikit-learn`, `MNE-Python`, `PyTorch`). |
| **Researcher** | [API & Mathematical Specification](API_SPEC.md) for exact definitions, edge-case policy, and exit-code precedence; [References](REFERENCES.md) for verified citations and versioned OpenNeuro DOIs; [AI Usage Disclosure](ai_disclosure.md) for development transparency. |
| **Validation & Demo** | [Real-EEG Audit Summary](../experiments/real_openneuro_audit_summary.json) and the [3-panel OpenNeuro overview figure](assets/audit_overview.png) (`N = 116` participants across `ds004504`, `ds003969`, `ds006110`); [Experiments & Demo](../experiments/README.md) for figure regeneration and the offline synthetic API smoke demo (`TOY_API_DEMO`). |
| **Contributor** | [Contributing Guide](../CONTRIBUTING.md) and [Changelog](../CHANGELOG.md). |

## Core Reference

- **Schema Version**: `1.0.0` (RFC-8259 strict JSON, Draft 2020-12 JSON Schema export)
- **Package Version**: `0.2.0`
- **Core Dependencies**: `numpy>=1.23`, `scipy>=1.10`, Python `>=3.10`
- **Optional Extras**: `.[sklearn]`, `.[mne]`, `.[torch]`, `.[all]`, `.[dev]`
