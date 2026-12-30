# AI Usage Disclosure

`eeg-leakguard` follows transparent reporting practices aligned with the Journal of Open Source Software (JOSS) policy on the use of generative AI tools in research software development and manuscript preparation.

## Tools and Models Used

During the development of `eeg-leakguard` `v0.1.0` (architecture specification, core modules, automated tests, reproducible demo, documentation, and initial JOSS manuscript draft), generative AI coding and writing assistants were used under human direction:

- Large-language-model coding assistants operating in an agentic IDE/CLI environment (including Google Gemini family models via Antigravity CLI) for code scaffolding, refactoring, test generation, citation-metadata lookup scripts, and documentation drafting.

## Scope of AI Assistance

| Area | Role of AI Assistance | Human Verification |
| --- | --- | --- |
| Architecture & API Specification (`docs/API_SPEC.md`) | Drafting interface tables, mathematical formatting, and edge-case matrices based on author requirements. | Author reviewed and approved all public API signatures, exit-code precedence, and mathematical definitions. |
| Core Library & CLI (`src/eeg_leakguard/`) | Code scaffolding, type annotations, NumPy-style docstrings, and refactoring. | Author verified mathematical correctness, strict train/val/test separation, lazy optional imports, and dependency constraints (`numpy`/`scipy` only). |
| Automated Tests (`tests/`) | Scaffolding unit, analytical, planted-leakage, and edge-case test suites. | Author verified test assertions, edge-case coverage, and full `pytest` execution with coverage reporting. |
| Reproducible Demo & Docs (`experiments/`, `docs/`) | Generating synthetic benchmark script, README tables, quickstart examples, and governance templates. | Author confirmed deterministic execution, inspected `sample_audit_report.json`, and verified all reported numbers match script output. |
| Manuscript Draft (`paper/paper.md`, `paper/paper.bib`) | Copy-editing, LaTeX/Markdown formatting, and automated API checks of bibliographic metadata. | Author verified every scientific claim, citation, and DOI against primary publisher/API records (OpenAlex, DataCite, arXiv/PMLR/NeurIPS) and takes full responsibility for manuscript text. |

## What AI Tools Did Not Do

- AI tools did **not** generate fabricated experimental results, clinical findings, or unverified bibliographic citations. All benchmark figures in `experiments/README.md` and `paper/paper.md` come directly from running `experiments/run_biosignal_audit_demo.py` on deterministic synthetic data (`SYNTHETIC_EEG_BENCHMARK_DEMO`).
- No private clinical records, restricted datasets, or unpublished third-party data were provided to AI tools.

## Responsibility and Editorial Interaction

The human author (**Ngô Trần Anh Quân**, FPT University Ho Chi Minh City) accepts full intellectual and scientific responsibility for all source code, test results, documentation, and manuscript claims in `eeg-leakguard`.

**Editorial and reviewer interaction commitment**: All future peer-review correspondence, editorial discussions, revision rationales, and responses to JOSS reviewers will be authored and handled solely by the human author, without AI-generated reviewer responses.
