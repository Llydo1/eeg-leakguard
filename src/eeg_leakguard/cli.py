"""Command-line interface for ``eeg-leakguard``.

Provides deterministic subcommands (``audit-splits``, ``audit-overlap``,
``audit-calibration``, ``audit-ood``, and ``audit-all``) emitting versioned
RFC-8259 ``audit_report.json`` files and CI-friendly :class:`ExitCode` values.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from eeg_leakguard.schema import PACKAGE_VERSION


def _add_common_output_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared ``--strict`` and ``--out`` options to a subcommand parser."""
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Promote warnings to failures when resolving status and exit code.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Path to write audit_report.json (UTF-8). Prints JSON to stdout if omitted.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level ``eeg-leakguard`` argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI parser with subcommands ``audit-splits``,
        ``audit-overlap``, ``audit-calibration``, ``audit-ood``, and
        ``audit-all``.
    """
    parser = argparse.ArgumentParser(
        prog="eeg-leakguard",
        description=(
            "Audit biosignal ML pipelines for split leakage, sliding-window overlap, "
            "subject-macro calibration gaps, and train-only OOD detection."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {PACKAGE_VERSION}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. audit-splits
    p_splits = subparsers.add_parser(
        "audit-splits",
        help="Audit subject, session, block, and temporal-gap split integrity.",
    )
    p_splits.add_argument("--input", required=True, help="Path to CSV, JSON, or NPZ metadata file.")
    p_splits.add_argument("--split-col", default="split", help="Split column/key name.")
    p_splits.add_argument("--subject-col", default="subject", help="Subject column/key name.")
    p_splits.add_argument("--session-col", default="session", help="Session column/key name.")
    p_splits.add_argument("--block-col", default="block", help="Block/recording column/key name.")
    p_splits.add_argument("--timestamp-col", default="timestamp", help="Timestamp column/key name.")
    p_splits.add_argument("--label-col", default="label", help="Class label column/key name.")
    p_splits.add_argument(
        "--min-temporal-gap",
        type=float,
        default=None,
        help="Minimum allowed cross-split temporal separation within the same recording group.",
    )
    p_splits.add_argument(
        "--imbalance-threshold",
        type=float,
        default=10.0,
        help="Majority-to-minority class ratio threshold for imbalance warnings.",
    )
    p_splits.add_argument(
        "--allow-subject-overlap",
        action="store_true",
        help="Downgrade cross-split subject overlap to WARNING (explicit within-subject protocol).",
    )
    _add_common_output_args(p_splits)

    # 2. audit-overlap
    p_overlap = subparsers.add_parser(
        "audit-overlap",
        help="Audit sliding-window interval overlap, guard bands, and exact/near-duplicates.",
    )
    p_overlap.add_argument(
        "--metadata",
        default=None,
        help="Path to CSV/JSON/NPZ window boundary metadata (starts, ends, splits, optional groups).",
    )
    p_overlap.add_argument(
        "--windows",
        default=None,
        help="Path to NPZ file containing 'windows' array and optional 'splits' array.",
    )
    p_overlap.add_argument("--split-col", default="split", help="Split column/key name.")
    p_overlap.add_argument("--start-col", default="start", help="Window start column/key name.")
    p_overlap.add_argument("--end-col", default="end", help="Window end column/key name.")
    p_overlap.add_argument("--group-col", default="group", help="Recording group column/key name.")
    p_overlap.add_argument(
        "--guard-band",
        type=float,
        default=0.0,
        help="Required temporal guard band between cross-split windows.",
    )
    p_overlap.add_argument(
        "--metric",
        choices=("cosine", "pearson"),
        default="cosine",
        help="Near-duplicate similarity metric.",
    )
    p_overlap.add_argument(
        "--threshold",
        type=float,
        default=0.99,
        help="Similarity threshold for flagging near-duplicates.",
    )
    p_overlap.add_argument(
        "--no-exact-hash",
        action="store_true",
        help="Disable exact SHA-256 content-hash cross-split duplicate checking.",
    )
    p_overlap.add_argument(
        "--guard-band-curve",
        type=str,
        default=None,
        help="Optional comma-separated guard-band durations to sweep (e.g. '0,1,2,5,10').",
    )
    _add_common_output_args(p_overlap)

    # 3. audit-calibration
    p_cal = subparsers.add_parser(
        "audit-calibration",
        help="Audit pooled vs subject-macro ECE, Brier, NLL, and val-only temperature scaling.",
    )
    p_cal.add_argument(
        "--input",
        required=True,
        help="Path to NPZ/CSV/JSON held-out test predictions (y_true, probs or logits, optional subjects).",
    )
    p_cal.add_argument(
        "--val-input",
        default=None,
        help="Optional path to NPZ/CSV/JSON validation logits & y_true for val-only temperature scaling.",
    )
    p_cal.add_argument("--n-bins", type=int, default=15, help="Number of ECE confidence bins.")
    p_cal.add_argument(
        "--binning",
        choices=("uniform", "quantile"),
        default="uniform",
        help="ECE binning strategy.",
    )
    p_cal.add_argument("--max-ece", type=float, default=None, help="Optional maximum allowed ECE.")
    p_cal.add_argument(
        "--max-pooled-macro-gap",
        type=float,
        default=0.05,
        help="Divergence threshold on |subject_macro_ece - pooled_ece|.",
    )
    p_cal.add_argument(
        "--fail-on-gap",
        action="store_true",
        help="Treat exceeding --max-pooled-macro-gap as an ERROR rather than WARNING.",
    )
    _add_common_output_args(p_cal)

    # 4. audit-ood
    p_ood = subparsers.add_parser(
        "audit-ood",
        help="Audit train-only OOD detection (MSP, regularized Mahalanobis, or kNN).",
    )
    p_ood.add_argument(
        "--input",
        required=True,
        help="Path to NPZ bundle with X_id_test, X_ood_test, optional X_train and y_train.",
    )
    p_ood.add_argument(
        "--method",
        choices=("msp", "mahalanobis", "knn"),
        default="mahalanobis",
        help="OOD scoring method.",
    )
    p_ood.add_argument(
        "--cov-method",
        choices=("ledoit_wolf", "ridge"),
        default="ledoit_wolf",
        help="Covariance regularization estimator for Mahalanobis.",
    )
    p_ood.add_argument("--ridge-eps", type=float, default=1e-4, help="Ridge epsilon / jitter floor.")
    p_ood.add_argument("--k", type=int, default=10, help="Neighbor rank for kNN scorer.")
    p_ood.add_argument(
        "--knn-metric",
        choices=("l2", "cosine"),
        default="l2",
        help="Distance metric for kNN scorer.",
    )
    p_ood.add_argument("--min-auroc", type=float, default=None, help="Optional minimum AUROC threshold.")
    p_ood.add_argument(
        "--max-fpr95",
        type=float,
        default=None,
        help="Optional maximum FPR@95TPR threshold.",
    )
    _add_common_output_args(p_ood)

    # 5. audit-all
    p_all = subparsers.add_parser(
        "audit-all",
        help="Run any combination of audit modules and emit one unified audit_report.json.",
    )
    p_all.add_argument(
        "--config",
        default=None,
        help="Path to JSON configuration specifying per-module inputs and thresholds.",
    )
    p_all.add_argument("--splits-input", default=None, help="Metadata file for audit-splits.")
    p_all.add_argument("--overlap-metadata", default=None, help="Window metadata for audit-overlap.")
    p_all.add_argument("--overlap-windows", default=None, help="Window NPZ file for audit-overlap.")
    p_all.add_argument("--calibration-input", default=None, help="Test predictions for audit-calibration.")
    p_all.add_argument(
        "--calibration-val-input",
        default=None,
        help="Validation predictions for val-only temperature scaling.",
    )
    p_all.add_argument("--ood-input", default=None, help="NPZ embeddings/logits for audit-ood.")
    p_all.add_argument(
        "--ood-method",
        choices=("msp", "mahalanobis", "knn"),
        default="mahalanobis",
        help="OOD scoring method when --ood-input is provided.",
    )
    _add_common_output_args(p_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the ``eeg-leakguard`` CLI and return an integer :class:`ExitCode`.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Command-line arguments excluding program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code corresponding to :class:`eeg_leakguard.schema.ExitCode`.
    """
    raise NotImplementedError("CLI execution will be implemented in Stage 1.")


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["build_parser", "main"]
