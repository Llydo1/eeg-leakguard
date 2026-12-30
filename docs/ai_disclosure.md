# AI Usage Disclosure

`eeg-leakguard` follows transparent reporting practices regarding the use of generative AI tools in open-source research software development.

## Tools and Models Used

During the development of `eeg-leakguard` `v0.1.0` (specification, core modules, automated tests, reproducible synthetic demo, plotting helper, and documentation), generative AI coding and writing assistants were used under human direction:

- Large-language-model coding assistants operating in an agentic IDE/CLI environment (including Google Gemini family models via Antigravity CLI) for code scaffolding, refactoring, test generation, automated review checks, and documentation drafting.

## Scope of AI Assistance

| Area | Role of AI Assistance | Human Review & Verification |
| --- | --- | --- |
| API & Specification (`docs/API_SPEC.md`) | Drafting interface tables, mathematical formatting, and edge-case matrices based on project requirements. | Author reviewed public API signatures, exit-code precedence, and mathematical corrections identified during technical audits. |
| Core Library & CLI (`src/eeg_leakguard/`) | Code scaffolding, type annotations, NumPy-style docstrings, and refactoring. | Verified via automated `pytest` test suites, coverage checks, clean-environment dependency checks (`numpy`/`scipy` only), and author code review. |
| Automated Tests (`tests/`) | Scaffolding unit, analytical, planted-leakage, and edge-case test suites. | Executed and audited iteratively; failing edge cases and regressions were fixed before accepting changes. |
| Demo, Plots & Docs (`experiments/`, `docs/`, `README.md`) | Drafting synthetic benchmark scripts, matplotlib overview figure script, README tables, and quickstart examples. | Re-ran benchmark and plotting scripts to confirm generated numbers match `sample_audit_report.json` verbatim; DSP and calibration design issues flagged during audit review were corrected. |

## What AI Tools Did Not Do

- AI tools did **not** fabricate benchmark numbers or claim synthetic results come from patient recordings. All benchmark figures in `experiments/README.md`, `experiments/sample_audit_summary.md`, and `docs/assets/audit_overview.png` are generated directly from running `experiments/run_biosignal_audit_demo.py` on deterministic synthetic data (`SYNTHETIC_EEG_BENCHMARK_DEMO`).
- No private clinical records, restricted datasets, or unpublished third-party data were provided to AI tools.
- A formal journal manuscript is **deferred** until empirical validation on public `CC0` EEG datasets (`ds003969`, `ds004504`) and sustained public development history are complete.

## Responsibility

The project author (**Ngô Trần Anh Quân**, FPT University Ho Chi Minh City) takes responsibility for reviewing, maintaining, and publicly standing behind the `eeg-leakguard` codebase and documentation, and handles all future issue triage, editorial correspondence, and peer-review interactions directly without AI-generated reviewer responses.
