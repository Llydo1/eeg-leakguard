"""Allow invoking the CLI via ``python -m eeg_leakguard``."""

from __future__ import annotations

from eeg_leakguard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
