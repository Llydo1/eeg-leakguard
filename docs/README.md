# `eeg-leakguard` Documentation

Welcome to the documentation for **`eeg-leakguard` v0.1.0** — a lightweight, NumPy/SciPy-only auditing library and CLI for biosignal machine learning pipelines.

## Choose a Path by Role

| Role | Recommended Starting Points |
| --- | --- |
| **ML Engineer / Practitioner** | [Quickstart Guide](quickstart.md) for copy-paste Python API, CLI `audit-all`, and lazy framework adapters (`scikit-learn`, `MNE-Python`, `PyTorch`). |
| **Researcher / Reviewer** | [API & Mathematical Specification](API_SPEC.md) for exact definitions, edge-case policy, and exit-code precedence; [References](REFERENCES.md) for verified citations; [AI Usage Disclosure](ai_disclosure.md) for development transparency. |
| **Evaluating the Demo** | [Reproducible Demo (`experiments/`)](../experiments/README.md), [Sample Audit Summary](../experiments/sample_audit_summary.md), and the [overview figure](assets/audit_overview.png). |
| **Contributor** | [Contributing Guide](../CONTRIBUTING.md) and [Changelog](../CHANGELOG.md). |

## Core Reference

- **Schema Version**: `1.0.0` (RFC-8259 strict JSON, Draft 2020-12 JSON Schema export)
- **Package Version**: `0.1.0`
- **Core Dependencies**: `numpy>=1.23`, `scipy>=1.10`, Python `>=3.10`
- **Optional Extras**: `.[sklearn]`, `.[mne]`, `.[torch]`, `.[all]`, `.[dev]`
