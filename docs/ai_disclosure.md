# AI Usage Disclosure

`eeg-leakguard` documents the use of generative AI tools during software development and documentation.

## Tools Used

During development of `eeg-leakguard` (`v0.1.0`–`v0.2.0`), generative AI coding and writing assistants (including Google Gemini models via Antigravity CLI) were used under human direction for scaffolding, refactoring, test generation, plotting helpers, and documentation drafting.

## Scope of AI Assistance

| Area | Role of AI Assistance | Human Verification |
| --- | --- | --- |
| API & Specification (`docs/API_SPEC.md`) | Drafting interface tables, mathematical notation, and edge-case matrices. | Author reviewed public API signatures, exit-code precedence, and mathematical formulas. |
| Core Library & CLI (`src/eeg_leakguard/`) | Code scaffolding, type annotations, docstrings, and performance refactoring. | Verified via `pytest`, `ruff`, clean-environment dependency isolation checks (`numpy`/`scipy` only), and manual code review. |
| Automated Tests (`tests/`) | Scaffolding unit, analytical, property-based, and integration tests. | Executed locally and in CI; regressions and edge cases were resolved before committing. |
| Validation Summaries, Plots & Docs (`experiments/`, `docs/`, `README.md`) | Drafting plotting scripts, summary extraction utilities, README tables, and quickstart snippets. | Re-executed scripts against derived OpenNeuro JSON outputs (`ds004504`, `ds003969`, `ds006110`) and verified printed metrics, SHA-256 digests, and Crossref DOIs. |

## Data & Provenance Boundaries

- No private clinical records, restricted datasets, or unpublished third-party data were provided to AI tools.
- Real-data figures and summary tables in `README.md` and `docs/assets/audit_overview.png` trace directly to `experiments/real_openneuro_audit_summary.json` (derived from public `CC0` OpenNeuro datasets `ds004504`, `ds003969`, and `ds006110`).
- `experiments/run_biosignal_audit_demo.py` is explicitly marked as an offline synthetic API smoke demo (`TOY_API_DEMO`).

## Responsibility

The project author (**Ngô Trần Anh Quân**, FPT University Ho Chi Minh City) maintains and stands behind the `eeg-leakguard` codebase, release artifacts, and documentation.
