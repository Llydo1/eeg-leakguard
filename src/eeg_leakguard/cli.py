"""Command-line interface for ``eeg-leakguard``.

Provides deterministic subcommands (``audit-splits``, ``audit-overlap``,
``audit-calibration``, ``audit-ood``, and ``audit-all``) emitting versioned
strict JSON ``audit_report.json`` files and CI-friendly :class:`ExitCode` values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eeg_leakguard.calibration import audit_calibration
from eeg_leakguard.ood import audit_ood
from eeg_leakguard.overlap import audit_guard_band_curve, audit_overlap
from eeg_leakguard.schema import (
    PACKAGE_VERSION,
    AuditReport,
    CalibrationAuditResult,
    ExitCode,
    Finding,
    InputFingerprint,
    OODAuditResult,
    OverlapAuditResult,
    Severity,
    SplitAuditResult,
    fingerprint_file,
)
from eeg_leakguard.splits import audit_splits

_INT_STR_RE = re.compile(r"^[+-]?\d+$")
_PROB_COL_RE = re.compile(r"^prob_(\d+)$")
_LOGIT_COL_RE = re.compile(r"^logit_(\d+)$")

_VALID_AUDIT_ALL_TOP_KEYS = frozenset({"strict", "splits", "overlap", "calibration", "ood"})
_VALID_SPLITS_CFG_KEYS = frozenset(
    {
        "input",
        "split_col",
        "subject_col",
        "session_col",
        "block_col",
        "timestamp_col",
        "label_col",
        "min_temporal_gap",
        "imbalance_threshold",
        "imbalance_ratio_threshold",
        "allow_subject_overlap",
        "allow_session_overlap",
        "allow_block_overlap",
        "require_subject_disjoint",
        "require_session_disjoint",
        "require_block_disjoint",
        "require_causal_order",
        "causal_split_order",
        "temporal_group_col",
        "temporal_group_keys",
    }
)
_VALID_OVERLAP_CFG_KEYS = frozenset(
    {
        "metadata",
        "windows",
        "split_col",
        "start_col",
        "end_col",
        "group_col",
        "guard_band",
        "metric",
        "threshold",
        "no_exact_hash",
        "check_exact_hash",
        "hash_quantization_decimals",
        "max_examples",
        "block_size",
        "guard_band_curve",
        "eval_split",
    }
)
_VALID_CALIBRATION_CFG_KEYS = frozenset(
    {
        "input",
        "val_input",
        "val_subjects",
        "n_bins",
        "binning",
        "binning_strategy",
        "min_samples_per_subject",
        "max_ece",
        "max_pooled_macro_gap",
        "fail_on_gap",
        "fail_on_pooled_macro_gap",
    }
)
_VALID_OOD_CFG_KEYS = frozenset(
    {
        "input",
        "method",
        "msp_input_type",
        "msp_temperature",
        "cov_method",
        "covariance_method",
        "shrinkage",
        "ridge_eps",
        "class_conditional",
        "standardize",
        "k",
        "knn_metric",
        "knn_normalize",
        "no_knn_normalize",
        "min_auroc",
        "max_fpr95",
    }
)


class _CLIUsageError(ValueError):
    """Raised by :class:`_CLIArgumentParser` on argument parsing errors."""


class _CLIArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass converting usage exit(2) into structured validation error."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise _CLIUsageError(message)


def _add_common_output_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared ``--strict``, ``--out``, ``--format``, and ``--summary`` options."""
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Promote warnings to failures when resolving status and exit code.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Path to write audit_report.json (UTF-8). Always writes strict JSON (no NaN/Inf).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text", "markdown"),
        default="json",
        help="Output format for stdout (default: json). --out always writes strict JSON.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a concise human-readable summary to stdout (even when --out is set).",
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
    parser = _CLIArgumentParser(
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
    p_splits.add_argument(
        "--input", required=True, help="Path to CSV, TSV, JSON, or NPZ metadata file."
    )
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
    p_splits.add_argument(
        "--allow-session-overlap",
        action="store_true",
        help="Downgrade cross-split session overlap to WARNING.",
    )
    p_splits.add_argument(
        "--allow-block-overlap",
        action="store_true",
        help="Downgrade cross-split block/recording overlap to WARNING.",
    )
    p_splits.add_argument(
        "--require-causal-order",
        action="store_true",
        help="Enforce chronological train -> val -> test ordering within each temporal group.",
    )
    p_splits.add_argument(
        "--temporal-group-col",
        default=None,
        help="Optional column/key name defining explicit temporal recording groups.",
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
        help=(
            "Path to CSV/JSON/NPZ window boundary metadata "
            "(starts, ends, splits, optional groups)."
        ),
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
        help=(
            "Path to NPZ/CSV/JSON held-out test predictions "
            "(y_true, probs or logits, optional subjects)."
        ),
    )
    p_cal.add_argument(
        "--val-input",
        default=None,
        help=(
            "Optional path to NPZ/CSV/JSON validation logits & y_true "
            "for val-only temperature scaling."
        ),
    )
    p_cal.add_argument(
        "--val-subjects",
        default=None,
        help=(
            "Optional path to CSV/TSV/JSON/NPZ file containing validation subject IDs "
            "('subjects', 'subject', or 'val_subjects') for val/test leakage checking; "
            "overrides subjects bundled inside --val-input."
        ),
    )
    p_cal.add_argument("--n-bins", type=int, default=15, help="Number of ECE confidence bins.")
    p_cal.add_argument(
        "--binning",
        choices=("uniform", "quantile"),
        default="uniform",
        help="ECE binning strategy.",
    )
    p_cal.add_argument(
        "--min-samples-per-subject",
        type=int,
        default=1,
        help="Minimum samples required for a subject to be included in subject-macro ECE.",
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
    p_ood.add_argument(
        "--ridge-eps", type=float, default=1e-4, help="Ridge epsilon / jitter floor."
    )
    p_ood.add_argument(
        "--standardize",
        action="store_true",
        help="Apply train-only per-feature z-score standardization for Mahalanobis.",
    )
    p_ood.add_argument("--k", type=int, default=10, help="Neighbor rank for kNN scorer.")
    p_ood.add_argument(
        "--knn-metric",
        choices=("l2", "cosine"),
        default="l2",
        help="Distance metric for kNN scorer.",
    )
    p_ood.add_argument(
        "--no-knn-normalize",
        action="store_true",
        help="Disable L2 row normalization for kNN L2 scoring.",
    )
    p_ood.add_argument(
        "--min-auroc", type=float, default=None, help="Optional minimum AUROC threshold."
    )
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
    p_all.add_argument(
        "--overlap-metadata", default=None, help="Window metadata for audit-overlap."
    )
    p_all.add_argument("--overlap-windows", default=None, help="Window NPZ file for audit-overlap.")
    p_all.add_argument(
        "--calibration-input", default=None, help="Test predictions for audit-calibration."
    )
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


def _reject_non_finite_json(token: str) -> Any:
    """Reject non-standard ``NaN``/``Infinity`` tokens in JSON inputs."""
    raise ValueError(f"Non-standard JSON token encountered in input: {token!r}.")


def _require_file(path: str | Path) -> Path:
    """Verify ``path`` exists as a regular file without leaking absolute paths in errors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path.name}")
    return file_path


def _decode_bytes_array(arr: np.ndarray) -> np.ndarray:
    """Decode fixed-width byte-string arrays (``dtype.kind == 'S'``) as UTF-8 strings."""
    if arr.dtype.kind == "S":
        decoded = [item.decode("utf-8") for item in arr.flat]
        return np.asarray(decoded, dtype=str).reshape(arr.shape)
    return arr


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    """Safely load a ``.npz`` archive with ``allow_pickle=False``."""
    _require_file(path)
    try:
        loaded = np.load(path, allow_pickle=False)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(
            f"Failed to read NPZ archive {path.name!r}: {type(exc).__name__}."
        ) from exc
    except ValueError as exc:
        msg = str(exc)
        if "allow_pickle" in msg or "Object arrays" in msg:
            raise ValueError(
                f"Failed to read NPZ archive {path.name!r}: "
                "file is not a valid uncompressed/compressed .npz archive or uses pickle."
            ) from exc
        raise ValueError(
            f"Failed to read NPZ archive {path.name!r}: {type(exc).__name__}."
        ) from exc

    if not hasattr(loaded, "files"):
        raise ValueError(
            f"Expected a .npz archive with named arrays, got {path.name!r}."
        )
    try:
        with loaded as archive:
            if not archive.files:
                raise ValueError(f"NPZ archive {path.name!r} contains no arrays.")
            arrays: dict[str, np.ndarray] = {}
            for key in archive.files:
                try:
                    raw = archive[key]
                except ValueError as exc:
                    msg = str(exc)
                    if "allow_pickle" in msg or "Object arrays" in msg:
                        raise ValueError(
                            f"Array {key!r} in {path.name!r} uses pickled dtype=object; "
                            "re-save string arrays with Unicode dtype (dtype=str) instead."
                        ) from exc
                    raise
                arrays[str(key)] = _decode_bytes_array(np.asarray(raw))
            return arrays
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(
            f"Failed to read NPZ archive {path.name!r}: {type(exc).__name__}."
        ) from exc


def _load_csv_columns(path: Path, *, delimiter: str = ",") -> dict[str, list[str]]:
    """Load a UTF-8 delimited (CSV/TSV) file into a column dict with strict row-width checks."""
    _require_file(path)
    kind = "TSV" if delimiter == "\t" else "CSV"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if not reader.fieldnames:
                raise ValueError(f"{kind} file {path.name!r} is missing a header row.")
            fieldnames = list(reader.fieldnames)
            if any(name is None or name == "" for name in fieldnames):
                raise ValueError(f"{kind} file {path.name!r} contains an empty column header.")
            if len(set(fieldnames)) != len(fieldnames):
                raise ValueError(f"{kind} file {path.name!r} contains duplicate column headers.")

            columns: dict[str, list[str]] = {name: [] for name in fieldnames}
            n_rows = 0
            for row_idx, row in enumerate(reader, start=1):
                if None in row or any(val is None for val in row.values()):
                    raise ValueError(
                        f"Malformed {kind} row {row_idx} in {path.name!r}: mismatched column count."
                    )
                for name in fieldnames:
                    columns[name].append(row[name])
                n_rows += 1
    except UnicodeDecodeError as exc:
        raise ValueError(f"{kind} file {path.name!r} is not valid UTF-8.") from exc

    if n_rows == 0:
        raise ValueError(f"{kind} file {path.name!r} contains no data rows.")
    return columns


def _load_json_columns(path: Path) -> dict[str, list[Any]]:
    """Load a UTF-8 JSON file (list of records or column dict) into a column mapping."""
    _require_file(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"JSON file {path.name!r} is not valid UTF-8.") from exc

    raw = json.loads(text, parse_constant=_reject_non_finite_json)
    if isinstance(raw, list):
        if not raw:
            raise ValueError(f"JSON file {path.name!r} contains an empty record list.")
        if not all(isinstance(item, Mapping) for item in raw):
            raise ValueError(f"JSON list in {path.name!r} must contain JSON objects (records).")
        all_keys: list[str] = []
        seen_keys: set[str] = set()
        for rec in raw:
            for k in rec:
                ks = str(k)
                if ks not in seen_keys:
                    seen_keys.add(ks)
                    all_keys.append(ks)
        if not all_keys:
            raise ValueError(f"JSON records in {path.name!r} contain no fields.")
        columns: dict[str, list[Any]] = {k: [] for k in all_keys}
        for idx, rec in enumerate(raw):
            for k in all_keys:
                if k not in rec:
                    raise ValueError(
                        f"JSON record {idx} in {path.name!r} is missing key {k!r}."
                    )
                columns[k].append(rec[k])
        return columns

    if isinstance(raw, Mapping):
        if not raw:
            raise ValueError(f"JSON file {path.name!r} contains an empty object.")
        columns = {}
        expected_len: int | None = None
        for key, val in raw.items():
            if not isinstance(val, list):
                raise ValueError(
                    f"JSON column {key!r} in {path.name!r} must be a list, "
                    f"got {type(val).__name__}."
                )
            if not val:
                raise ValueError(f"JSON column {key!r} in {path.name!r} must not be empty.")
            if expected_len is None:
                expected_len = len(val)
            elif len(val) != expected_len:
                raise ValueError(
                    f"JSON column {key!r} in {path.name!r} has length {len(val)}, "
                    f"expected {expected_len}."
                )
            columns[str(key)] = list(val)
        return columns

    raise ValueError(
        f"JSON file {path.name!r} must contain a list of records or a column dictionary."
    )


def _load_tabular(path: Path) -> tuple[str, dict[str, Any]]:
    """Load CSV, TSV, JSON, or NPZ tabular data keyed by column/array name."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv", _load_csv_columns(path, delimiter=",")
    if suffix == ".tsv":
        return "tsv", _load_csv_columns(path, delimiter="\t")
    if suffix == ".json":
        return "json", _load_json_columns(path)
    if suffix == ".npz":
        return "npz", _load_npz(path)
    raise ValueError(
        f"Unsupported file format {suffix!r} for {path.name!r}; "
        "expected .csv, .tsv, .json, or .npz."
    )


def _resolve_column(
    table: Mapping[str, Any],
    col_name: str,
    *,
    default_name: str | None = None,
    plural_alias: str | None = None,
    required: bool = False,
    source_name: str = "input",
) -> Any | None:
    """Resolve a column/key by exact name, with optional plural alias only for defaults."""
    if col_name in table:
        return table[col_name]
    if (
        default_name is not None
        and plural_alias is not None
        and col_name == default_name
        and plural_alias in table
    ):
        return table[plural_alias]
    if required:
        raise ValueError(f"Missing required column/key {col_name!r} in {source_name!r}.")
    return None


def _as_1d_string_array(
    raw: Any,
    *,
    field_name: str,
    allow_empty_str: bool = False,
) -> np.ndarray:
    """Convert a 1D column of identifiers to a non-empty NumPy Unicode string array."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError(f"Field {field_name!r} must be a non-empty 1D array.")
        items = raw.tolist()
    else:
        items = list(raw)
        if not items:
            raise ValueError(f"Field {field_name!r} must not be empty.")

    out: list[str] = []
    for item in items:
        if item is None or isinstance(item, (dict, list, tuple)):
            raise ValueError(f"Field {field_name!r} contains invalid non-scalar value {item!r}.")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"Field {field_name!r} contains non-finite value {item!r}.")
        text = str(item)
        if not allow_empty_str and text == "":
            raise ValueError(f"Field {field_name!r} contains an empty string value.")
        out.append(text)
    return np.asarray(out, dtype=str)


def _as_1d_float_array(raw: Any, *, field_name: str) -> np.ndarray:
    """Convert a 1D numeric/string column to a finite contiguous ``float64`` array."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError(f"Field {field_name!r} must be a non-empty 1D numeric array.")
        if raw.dtype == np.bool_:
            raise ValueError(f"Field {field_name!r} must be numeric, not boolean.")
        if raw.dtype.kind in ("U", "S", "O"):
            items = raw.tolist()
        else:
            arr = np.ascontiguousarray(raw, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Field {field_name!r} contains non-finite values (NaN or Inf).")
            return arr
    else:
        items = list(raw)
        if not items:
            raise ValueError(f"Field {field_name!r} must not be empty.")

    parsed: list[float] = []
    for item in items:
        if item is None or isinstance(item, bool):
            raise ValueError(f"Field {field_name!r} must contain finite numbers, got {item!r}.")
        if isinstance(item, str):
            stripped = item.strip()
            if not stripped:
                raise ValueError(f"Field {field_name!r} contains an empty value.")
            try:
                val = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Field {field_name!r} contains non-numeric value {item!r}."
                ) from exc
        else:
            try:
                val = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Field {field_name!r} contains non-numeric value {item!r}."
                ) from exc
        if not math.isfinite(val):
            raise ValueError(f"Field {field_name!r} contains non-finite value {item!r}.")
        parsed.append(val)

    return np.ascontiguousarray(parsed, dtype=np.float64)


def _as_1d_int_array(raw: Any, *, field_name: str) -> np.ndarray:
    """Strictly convert a 1D integer column to a contiguous ``int64`` array."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError(f"Field {field_name!r} must be a non-empty 1D integer array.")
        if raw.dtype == np.bool_:
            raise ValueError(f"Field {field_name!r} must contain integers, not booleans.")
        if np.issubdtype(raw.dtype, np.integer):
            return np.ascontiguousarray(raw, dtype=np.int64)
        if raw.dtype.kind in ("U", "S", "O"):
            items = raw.tolist()
        else:
            raise ValueError(
                f"Field {field_name!r} must contain integer values, got dtype {raw.dtype}."
            )
    else:
        items = list(raw)
        if not items:
            raise ValueError(f"Field {field_name!r} must not be empty.")

    parsed: list[int] = []
    for item in items:
        if isinstance(item, bool) or item is None:
            raise ValueError(f"Field {field_name!r} must contain integers, got {item!r}.")
        if isinstance(item, (int, np.integer)):
            parsed.append(int(item))
        elif isinstance(item, str):
            stripped = item.strip()
            if not _INT_STR_RE.match(stripped):
                raise ValueError(f"Field {field_name!r} contains non-integer value {item!r}.")
            parsed.append(int(stripped))
        else:
            raise ValueError(f"Field {field_name!r} must contain integers, got {item!r}.")

    return np.ascontiguousarray(parsed, dtype=np.int64)


def _as_1d_label_array(raw: Any, *, field_name: str) -> np.ndarray:
    """Convert a 1D class-label column (integers or strings) for split auditing."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError(f"Field {field_name!r} must be a non-empty 1D array.")
        if np.issubdtype(raw.dtype, np.floating) and not np.all(np.isfinite(raw)):
            raise ValueError(f"Field {field_name!r} contains non-finite values.")
        if raw.dtype.kind in ("i", "u"):
            return np.ascontiguousarray(raw, dtype=np.int64)
        items = raw.tolist()
    else:
        items = list(raw)
        if not items:
            raise ValueError(f"Field {field_name!r} must not be empty.")

    if all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in items):
        return np.ascontiguousarray(items, dtype=np.int64)

    if all(isinstance(x, str) and bool(_INT_STR_RE.match(x.strip())) for x in items):
        return np.ascontiguousarray([int(x.strip()) for x in items], dtype=np.int64)

    return _as_1d_string_array(items, field_name=field_name)


def _as_numeric_ndarray(
    raw: Any,
    *,
    field_name: str,
    allowed_ndims: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Convert a numeric array or nested JSON list to a finite contiguous ``float64`` array."""
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        arr = _as_1d_float_array(raw, field_name=field_name)
    else:
        try:
            arr_raw = np.asarray(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Field {field_name!r} cannot be converted to a numeric array."
            ) from exc
        if arr_raw.dtype == np.bool_:
            raise ValueError(f"Field {field_name!r} must be numeric, not boolean.")
        if arr_raw.dtype.kind == "O":
            if arr_raw.ndim == 1:
                arr = _as_1d_float_array(arr_raw.tolist(), field_name=field_name)
            else:
                try:
                    arr = np.ascontiguousarray(arr_raw, dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Field {field_name!r} contains non-numeric values."
                    ) from exc
        elif arr_raw.dtype.kind in ("U", "S"):
            if arr_raw.ndim == 1:
                arr = _as_1d_float_array(arr_raw.tolist(), field_name=field_name)
            else:
                raise ValueError(f"Field {field_name!r} must be numeric, got string array.")
        elif np.issubdtype(arr_raw.dtype, np.floating) or np.issubdtype(arr_raw.dtype, np.integer):
            arr = np.ascontiguousarray(arr_raw, dtype=np.float64)
        else:
            raise ValueError(f"Field {field_name!r} must be numeric, got dtype {arr_raw.dtype}.")

    if arr.size == 0 or (arr.ndim >= 1 and arr.shape[0] == 0):
        raise ValueError(f"Field {field_name!r} must not be empty.")
    if allowed_ndims is not None and arr.ndim not in allowed_ndims:
        raise ValueError(
            f"Field {field_name!r} must have ndim in {allowed_ndims}, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Field {field_name!r} contains non-finite values (NaN or Inf).")
    return arr


def _validate_same_length(arrays: Mapping[str, np.ndarray | None]) -> int:
    """Validate all non-None arrays share identical non-zero first-axis length."""
    expected: int | None = None
    expected_name = ""
    for name, arr in arrays.items():
        if arr is None:
            continue
        length = int(arr.shape[0])
        if length == 0:
            raise ValueError(f"Array {name!r} must not be empty.")
        if expected is None:
            expected = length
            expected_name = name
        elif length != expected:
            raise ValueError(
                f"Length mismatch: {name!r} has {length} rows "
                f"while {expected_name!r} has {expected}."
            )
    if expected is None:
        raise ValueError("No input arrays provided.")
    return expected


def _parse_guard_band_curve(raw: Any) -> list[float] | None:
    """Parse ``--guard-band-curve`` string or JSON sequence into non-negative floats."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",")]
        if not parts or any(p == "" for p in parts):
            raise ValueError(
                "guard_band_curve must be a comma-separated list of non-negative numbers."
            )
        values: list[float] = []
        for token in parts:
            try:
                val = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numeric value {token!r} in guard_band_curve."
                ) from exc
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"guard_band_curve values must be finite and >= 0.0, got {val!r}."
                )
            values.append(val)
        return values

    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError("guard_band_curve must not be empty.")
        values = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
                raise ValueError(f"guard_band_curve entries must be numeric, got {item!r}.")
            val = float(item)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"guard_band_curve values must be finite and >= 0.0, got {val!r}."
                )
            values.append(val)
        return values

    raise ValueError("guard_band_curve must be a comma-separated string or list of numbers.")


def _extract_prob_or_logit_matrix(
    table: Mapping[str, Any],
    *,
    direct_key: str,
    singular_key: str,
    indexed_pattern: re.Pattern[str],
    label: str,
    source_name: str,
) -> np.ndarray | None:
    """Extract 1D or 2D probability/logit array from NPZ, JSON, or CSV columns."""
    has_direct = direct_key in table
    has_singular = singular_key in table
    indexed: list[tuple[int, str]] = []
    for key in table:
        match = indexed_pattern.match(key)
        if match:
            indexed.append((int(match.group(1)), key))

    n_forms = int(has_direct) + int(has_singular) + int(bool(indexed))
    if n_forms == 0:
        return None
    if n_forms > 1:
        raise ValueError(
            f"Ambiguous {label} columns in {source_name!r}: specify only one of "
            f"{direct_key!r}, {singular_key!r}, or '{singular_key}_0..{singular_key}_{{C-1}}'."
        )

    if has_direct:
        return _as_numeric_ndarray(
            table[direct_key], field_name=direct_key, allowed_ndims=(1, 2)
        )

    if has_singular:
        return _as_1d_float_array(table[singular_key], field_name=singular_key)

    indexed.sort(key=lambda pair: pair[0])
    indices = [idx for idx, _ in indexed]
    if len(indices) < 2 or indices != list(range(len(indices))):
        raise ValueError(
            f"Indexed {label} columns in {source_name!r} must be contiguous starting at 0 "
            f"with at least 2 classes (e.g. {singular_key}_0, {singular_key}_1)."
        )
    cols = [_as_1d_float_array(table[col_name], field_name=col_name) for _, col_name in indexed]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


def _load_calibration_bundle(
    path: Path,
    *,
    is_val: bool = False,
) -> dict[str, np.ndarray | None]:
    """Load calibration ``y_true``, ``probs``, ``logits``, and optional ``subjects``."""
    _, table = _load_tabular(path)
    src = path.name

    y_key = "y_true"
    if y_key not in table and is_val and "val_y_true" in table:
        y_key = "val_y_true"
    if y_key not in table:
        raise ValueError(f"Missing required column/key 'y_true' in {src!r}.")
    y_true = _as_1d_int_array(table[y_key], field_name=y_key)

    probs = _extract_prob_or_logit_matrix(
        table,
        direct_key="probs",
        singular_key="prob",
        indexed_pattern=_PROB_COL_RE,
        label="probability",
        source_name=src,
    )

    if is_val and "logits" not in table and "val_logits" in table:
        logits: np.ndarray | None = _as_numeric_ndarray(
            table["val_logits"], field_name="val_logits", allowed_ndims=(1, 2)
        )
    else:
        logits = _extract_prob_or_logit_matrix(
            table,
            direct_key="logits",
            singular_key="logit",
            indexed_pattern=_LOGIT_COL_RE,
            label="logit",
            source_name=src,
        )

    if is_val:
        if logits is None:
            raise ValueError(
                f"Validation file {src!r} must provide 'logits' (or 'logit'/'logit_0..') "
                "and 'y_true' for temperature scaling."
            )
    elif probs is None and logits is None:
        raise ValueError(
            f"Calibration file {src!r} must provide 'probs' (or 'prob'/'prob_0..') "
            "and/or 'logits' (or 'logit'/'logit_0..')."
        )

    raw_subjects = _resolve_column(
        table,
        "subjects",
        default_name="subjects",
        plural_alias="subject",
        required=False,
        source_name=src,
    )
    subjects = (
        None
        if raw_subjects is None
        else _as_1d_string_array(raw_subjects, field_name="subjects")
    )

    _validate_same_length(
        {"y_true": y_true, "probs": probs, "logits": logits, "subjects": subjects}
    )
    return {"y_true": y_true, "probs": probs, "logits": logits, "subjects": subjects}


def _as_float_option(value: Any, *, field_name: str) -> float:
    """Parse a required finite float option, rejecting booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"Option {field_name!r} must be a finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Option {field_name!r} must be finite, got {value!r}.")
    return fval


def _as_optional_float_option(value: Any, *, field_name: str) -> float | None:
    """Parse an optional finite float option."""
    if value is None:
        return None
    return _as_float_option(value, field_name=field_name)


def _require_bool(value: Any, name: str) -> bool:
    """Strictly validate a boolean configuration option (rejects strings like 'false')."""
    if not isinstance(value, bool):
        raise ValueError(
            f"Option {name!r} must be a boolean (true/false), got {type(value).__name__} "
            f"({value!r})."
        )
    return value


def _as_int_option(value: Any, *, field_name: str) -> int:
    """Parse a required integer option, rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Option {field_name!r} must be an integer, got {value!r}.")
    return int(value)


def _check_config_keys(cfg: Mapping[str, Any], valid_keys: frozenset[str], *, section: str) -> None:
    """Validate that a config section contains only recognized keys."""
    unknown = sorted(str(k) for k in cfg if k not in valid_keys)
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in {section!r}: {unknown}.")


def _run_splits(
    cfg: Mapping[str, Any],
    *,
    fingerprints: list[InputFingerprint],
) -> tuple[SplitAuditResult, dict[str, Any]]:
    """Load inputs, fingerprint, and execute :func:`audit_splits`."""
    _check_config_keys(cfg, _VALID_SPLITS_CFG_KEYS, section="splits")
    raw_input = cfg.get("input")
    if not raw_input:
        raise ValueError("audit-splits requires an input file path.")
    input_path = _require_file(raw_input)
    fingerprints.append(fingerprint_file(input_path, name="splits_metadata"))

    _, table = _load_tabular(input_path)
    src = input_path.name

    split_col = str(cfg.get("split_col", "split"))
    subject_col = str(cfg.get("subject_col", "subject"))
    session_col = str(cfg.get("session_col", "session"))
    block_col = str(cfg.get("block_col", "block"))
    timestamp_col = str(cfg.get("timestamp_col", "timestamp"))
    label_col = str(cfg.get("label_col", "label"))

    raw_splits = _resolve_column(
        table,
        split_col,
        default_name="split",
        plural_alias="splits",
        required=True,
        source_name=src,
    )
    raw_subjects = _resolve_column(
        table, subject_col, default_name="subject", plural_alias="subjects", source_name=src
    )
    raw_sessions = _resolve_column(
        table, session_col, default_name="session", plural_alias="sessions", source_name=src
    )
    raw_blocks = _resolve_column(
        table, block_col, default_name="block", plural_alias="blocks", source_name=src
    )
    raw_timestamps = _resolve_column(
        table, timestamp_col, default_name="timestamp", plural_alias="timestamps", source_name=src
    )
    raw_labels = _resolve_column(
        table, label_col, default_name="label", plural_alias="labels", source_name=src
    )
    temporal_group_col = cfg.get("temporal_group_col")
    raw_temporal_group: Any = None
    if temporal_group_col is not None:
        tgrp_col_name = str(temporal_group_col)
        raw_temporal_group = _resolve_column(
            table,
            tgrp_col_name,
            default_name=tgrp_col_name,
            required=True,
            source_name=src,
        )
    elif cfg.get("temporal_group_keys") is not None:
        raw_tgrp_cfg = cfg["temporal_group_keys"]
        if isinstance(raw_tgrp_cfg, str):
            raw_temporal_group = _resolve_column(
                table,
                raw_tgrp_cfg,
                default_name=raw_tgrp_cfg,
                required=True,
                source_name=src,
            )
        elif isinstance(raw_tgrp_cfg, (list, tuple, np.ndarray)):
            raw_temporal_group = raw_tgrp_cfg
        else:
            raise ValueError(
                "Option 'temporal_group_keys' must be a column name string or list of group keys."
            )

    splits_arr = _as_1d_string_array(raw_splits, field_name=split_col)
    subjects_arr = (
        None if raw_subjects is None else _as_1d_string_array(raw_subjects, field_name=subject_col)
    )
    sessions_arr = (
        None if raw_sessions is None else _as_1d_string_array(raw_sessions, field_name=session_col)
    )
    blocks_arr = (
        None if raw_blocks is None else _as_1d_string_array(raw_blocks, field_name=block_col)
    )
    timestamps_arr = (
        None
        if raw_timestamps is None
        else _as_1d_float_array(raw_timestamps, field_name=timestamp_col)
    )
    labels_arr = (
        None if raw_labels is None else _as_1d_label_array(raw_labels, field_name=label_col)
    )
    temporal_group_arr = (
        None
        if raw_temporal_group is None
        else _as_1d_string_array(raw_temporal_group, field_name="temporal_group_keys")
    )

    _validate_same_length(
        {
            split_col: splits_arr,
            subject_col: subjects_arr,
            session_col: sessions_arr,
            block_col: blocks_arr,
            timestamp_col: timestamps_arr,
            label_col: labels_arr,
            "temporal_group_keys": temporal_group_arr,
        }
    )

    def _resolve_disjoint(
        allow_key: str, require_key: str
    ) -> bool:
        has_allow = allow_key in cfg
        has_req = require_key in cfg
        allow_val = _require_bool(cfg[allow_key], allow_key) if has_allow else False
        req_val = _require_bool(cfg[require_key], require_key) if has_req else True
        if has_allow and has_req and allow_val == req_val:
            raise ValueError(f"Conflicting config options: {allow_key!r} and {require_key!r}.")
        return req_val if has_req else (not allow_val)

    require_subject_disjoint = _resolve_disjoint(
        "allow_subject_overlap", "require_subject_disjoint"
    )
    require_session_disjoint = _resolve_disjoint(
        "allow_session_overlap", "require_session_disjoint"
    )
    require_block_disjoint = _resolve_disjoint(
        "allow_block_overlap", "require_block_disjoint"
    )
    require_causal_order = (
        _require_bool(cfg["require_causal_order"], "require_causal_order")
        if "require_causal_order" in cfg
        else False
    )
    raw_causal_order = cfg.get("causal_split_order")
    if raw_causal_order is None:
        causal_split_order: tuple[str, ...] = ("train", "val", "test")
    elif isinstance(raw_causal_order, (list, tuple)):
        causal_split_order = tuple(str(x) for x in raw_causal_order)
    else:
        raise ValueError("Option 'causal_split_order' must be a list of split names.")

    min_temporal_gap = _as_optional_float_option(
        cfg.get("min_temporal_gap"), field_name="min_temporal_gap"
    )
    imbalance_threshold = _as_float_option(
        cfg.get("imbalance_ratio_threshold", cfg.get("imbalance_threshold", 10.0)),
        field_name="imbalance_ratio_threshold",
    )

    result = audit_splits(
        splits=splits_arr,
        subjects=subjects_arr,
        sessions=sessions_arr,
        blocks=blocks_arr,
        timestamps=timestamps_arr,
        labels=labels_arr,
        min_temporal_gap=min_temporal_gap,
        temporal_group_keys=temporal_group_arr,
        imbalance_ratio_threshold=imbalance_threshold,
        require_subject_disjoint=require_subject_disjoint,
        require_session_disjoint=require_session_disjoint,
        require_block_disjoint=require_block_disjoint,
        require_causal_order=require_causal_order,
        causal_split_order=causal_split_order,
    )
    echo = {
        "input": input_path.name,
        "min_temporal_gap": min_temporal_gap,
        "imbalance_ratio_threshold": imbalance_threshold,
        "require_subject_disjoint": require_subject_disjoint,
        "require_session_disjoint": require_session_disjoint,
        "require_block_disjoint": require_block_disjoint,
        "require_causal_order": require_causal_order,
        "causal_split_order": list(causal_split_order),
        "temporal_group_col": temporal_group_col,
    }
    return result, echo


def _run_overlap(
    cfg: Mapping[str, Any],
    *,
    fingerprints: list[InputFingerprint],
) -> tuple[OverlapAuditResult, dict[str, Any]]:
    """Load inputs, fingerprint, and execute :func:`audit_overlap` (and optional curve)."""
    _check_config_keys(cfg, _VALID_OVERLAP_CFG_KEYS, section="overlap")
    raw_metadata = cfg.get("metadata")
    raw_windows = cfg.get("windows")
    if not raw_metadata and not raw_windows:
        raise ValueError("audit-overlap requires --metadata and/or --windows.")

    split_col = str(cfg.get("split_col", "split"))
    start_col = str(cfg.get("start_col", "start"))
    end_col = str(cfg.get("end_col", "end"))
    group_col = str(cfg.get("group_col", "group"))

    splits_meta: np.ndarray | None = None
    starts_arr: np.ndarray | None = None
    ends_arr: np.ndarray | None = None
    groups_arr: np.ndarray | None = None
    meta_name: str | None = None

    if raw_metadata:
        meta_path = _require_file(raw_metadata)
        meta_name = meta_path.name
        fingerprints.append(fingerprint_file(meta_path, name="overlap_metadata"))
        _, table = _load_tabular(meta_path)
        raw_splits = _resolve_column(
            table,
            split_col,
            default_name="split",
            plural_alias="splits",
            required=True,
            source_name=meta_path.name,
        )
        raw_starts = _resolve_column(
            table,
            start_col,
            default_name="start",
            plural_alias="starts",
            required=True,
            source_name=meta_path.name,
        )
        raw_ends = _resolve_column(
            table,
            end_col,
            default_name="end",
            plural_alias="ends",
            required=True,
            source_name=meta_path.name,
        )
        raw_groups = _resolve_column(
            table,
            group_col,
            default_name="group",
            plural_alias="groups",
            required=False,
            source_name=meta_path.name,
        )
        splits_meta = _as_1d_string_array(raw_splits, field_name=split_col)
        starts_arr = _as_1d_float_array(raw_starts, field_name=start_col)
        ends_arr = _as_1d_float_array(raw_ends, field_name=end_col)
        groups_arr = (
            None if raw_groups is None else _as_1d_string_array(raw_groups, field_name=group_col)
        )
        _validate_same_length(
            {
                split_col: splits_meta,
                start_col: starts_arr,
                end_col: ends_arr,
                group_col: groups_arr,
            }
        )

    windows_arr: np.ndarray | None = None
    splits_win: np.ndarray | None = None
    win_name: str | None = None

    if raw_windows:
        win_path = _require_file(raw_windows)
        win_name = win_path.name
        if win_path.suffix.lower() != ".npz":
            raise ValueError(
                f"overlap windows file {win_path.name!r} must be a .npz archive."
            )
        fingerprints.append(fingerprint_file(win_path, name="overlap_windows"))
        npz = _load_npz(win_path)
        if "windows" not in npz:
            raise ValueError(f"Missing required array 'windows' in {win_path.name!r}.")
        windows_arr = _as_numeric_ndarray(npz["windows"], field_name="windows")
        if windows_arr.ndim < 2:
            raise ValueError(
                f"Array 'windows' in {win_path.name!r} must have shape (N, ...), "
                f"got {windows_arr.shape}."
            )
        raw_win_splits = _resolve_column(
            npz, split_col, default_name="split", plural_alias="splits", source_name=win_path.name
        )
        if raw_win_splits is not None:
            splits_win = _as_1d_string_array(raw_win_splits, field_name="splits")
            _validate_same_length({"windows": windows_arr, "splits": splits_win})

    if splits_meta is not None and splits_win is not None:
        if splits_meta.shape != splits_win.shape or not np.array_equal(splits_meta, splits_win):
            raise ValueError(
                "Split labels in overlap metadata and windows NPZ do not match."
            )
        splits_arr = splits_meta
    elif splits_meta is not None:
        splits_arr = splits_meta
    elif splits_win is not None:
        splits_arr = splits_win
    else:
        raise ValueError(
            "Split labels are required: provide --metadata or include 'splits' in --windows NPZ."
        )

    _validate_same_length(
        {"splits": splits_arr, "starts": starts_arr, "ends": ends_arr, "windows": windows_arr}
    )

    has_no_hash = "no_exact_hash" in cfg
    has_check_hash = "check_exact_hash" in cfg
    no_hash_val = _require_bool(cfg["no_exact_hash"], "no_exact_hash") if has_no_hash else False
    check_hash_val = (
        _require_bool(cfg["check_exact_hash"], "check_exact_hash") if has_check_hash else True
    )
    if has_no_hash and has_check_hash and no_hash_val == check_hash_val:
        raise ValueError("Conflicting config options: 'no_exact_hash' and 'check_exact_hash'.")
    check_exact_hash = check_hash_val if has_check_hash else (not no_hash_val)

    guard_band = _as_float_option(cfg.get("guard_band", 0.0), field_name="guard_band")
    metric = str(cfg.get("metric", "cosine"))
    threshold = _as_float_option(cfg.get("threshold", 0.99), field_name="threshold")
    raw_hash_quant = cfg.get("hash_quantization_decimals")
    hash_quant = (
        None
        if raw_hash_quant is None
        else _as_int_option(raw_hash_quant, field_name="hash_quantization_decimals")
    )
    max_examples = _as_int_option(cfg.get("max_examples", 50), field_name="max_examples")
    block_size = _as_int_option(cfg.get("block_size", 1024), field_name="block_size")
    curve_bands = _parse_guard_band_curve(cfg.get("guard_band_curve"))
    eval_split = str(cfg.get("eval_split", "test"))

    if curve_bands is not None and (starts_arr is None or ends_arr is None):
        raise ValueError(
            "guard_band_curve requires --metadata containing window starts and ends."
        )

    result = audit_overlap(
        splits=splits_arr,
        starts=starts_arr,
        ends=ends_arr,
        groups=groups_arr,
        guard_band=guard_band,
        windows=windows_arr,
        metric=metric,  # type: ignore[arg-type]
        threshold=threshold,
        check_exact_hash=check_exact_hash,
        hash_quantization_decimals=hash_quant,
        max_examples=max_examples,
        block_size=block_size,
    )

    if curve_bands is not None and starts_arr is not None and ends_arr is not None:
        result.guard_band_curve = audit_guard_band_curve(
            starts=starts_arr,
            ends=ends_arr,
            splits=splits_arr,
            guard_bands=curve_bands,
            groups=groups_arr,
            eval_split=eval_split,
        )

    echo = {
        "metadata": meta_name,
        "windows": win_name,
        "guard_band": guard_band,
        "metric": metric,
        "threshold": threshold,
        "check_exact_hash": check_exact_hash,
        "guard_band_curve": curve_bands,
    }
    return result, echo


def _run_calibration(
    cfg: Mapping[str, Any],
    *,
    fingerprints: list[InputFingerprint],
) -> tuple[CalibrationAuditResult, dict[str, Any]]:
    """Load inputs, fingerprint, and execute :func:`audit_calibration`."""
    _check_config_keys(cfg, _VALID_CALIBRATION_CFG_KEYS, section="calibration")
    raw_input = cfg.get("input")
    if not raw_input:
        raise ValueError("audit-calibration requires an input file path.")
    input_path = _require_file(raw_input)
    fingerprints.append(fingerprint_file(input_path, name="calibration_input"))

    test_bundle = _load_calibration_bundle(input_path, is_val=False)

    val_logits: np.ndarray | None = None
    val_y_true: np.ndarray | None = None
    val_subjects: np.ndarray | None = None
    val_name: str | None = None
    val_subjects_name: str | None = None
    raw_val = cfg.get("val_input")
    if raw_val:
        val_path = _require_file(raw_val)
        val_name = val_path.name
        fingerprints.append(fingerprint_file(val_path, name="calibration_val_input"))
        val_bundle = _load_calibration_bundle(val_path, is_val=True)
        val_logits = val_bundle["logits"]
        val_y_true = val_bundle["y_true"]
        val_subjects = val_bundle.get("subjects")

    raw_val_subj = cfg.get("val_subjects")
    if raw_val_subj is not None:
        if not raw_val:
            raise ValueError("--val-subjects requires --val-input.")
        val_subj_path = _require_file(raw_val_subj)
        val_subjects_name = val_subj_path.name
        fingerprints.append(fingerprint_file(val_subj_path, name="calibration_val_subjects"))
        _, val_subj_table = _load_tabular(val_subj_path)
        raw_subj_col = _resolve_column(
            val_subj_table,
            "val_subjects",
            default_name="subjects",
            plural_alias="subject",
            required=False,
            source_name=val_subj_path.name,
        )
        if raw_subj_col is None:
            raw_subj_col = _resolve_column(
                val_subj_table,
                "subjects",
                default_name="subjects",
                plural_alias="subject",
                required=True,
                source_name=val_subj_path.name,
            )
        val_subjects = _as_1d_string_array(raw_subj_col, field_name="val_subjects")

    n_bins = _as_int_option(cfg.get("n_bins", 15), field_name="n_bins")
    binning = str(cfg.get("binning_strategy", cfg.get("binning", "uniform")))
    min_samples_per_subject = _as_int_option(
        cfg.get("min_samples_per_subject", 1), field_name="min_samples_per_subject"
    )
    max_ece = _as_optional_float_option(cfg.get("max_ece"), field_name="max_ece")
    max_gap = _as_float_option(
        cfg.get("max_pooled_macro_gap", 0.05), field_name="max_pooled_macro_gap"
    )
    if "fail_on_pooled_macro_gap" in cfg:
        fail_on_gap = _require_bool(
            cfg["fail_on_pooled_macro_gap"], "fail_on_pooled_macro_gap"
        )
    elif "fail_on_gap" in cfg:
        fail_on_gap = _require_bool(cfg["fail_on_gap"], "fail_on_gap")
    else:
        fail_on_gap = False

    result = audit_calibration(
        y_true=test_bundle["y_true"],
        probs=test_bundle["probs"],
        logits=test_bundle["logits"],
        subjects=test_bundle["subjects"],
        val_logits=val_logits,
        val_y_true=val_y_true,
        val_subjects=val_subjects,
        n_bins=n_bins,
        binning_strategy=binning,  # type: ignore[arg-type]
        min_samples_per_subject=min_samples_per_subject,
        max_ece=max_ece,
        max_pooled_macro_gap=max_gap,
        fail_on_pooled_macro_gap=fail_on_gap,
    )

    echo = {
        "input": input_path.name,
        "val_input": val_name,
        "val_subjects": val_subjects_name,
        "n_bins": n_bins,
        "binning_strategy": binning,
        "min_samples_per_subject": min_samples_per_subject,
        "max_ece": max_ece,
        "max_pooled_macro_gap": max_gap,
        "fail_on_pooled_macro_gap": fail_on_gap,
    }
    return result, echo


def _run_ood(
    cfg: Mapping[str, Any],
    *,
    fingerprints: list[InputFingerprint],
) -> tuple[OODAuditResult, dict[str, Any]]:
    """Load inputs, fingerprint, and execute :func:`audit_ood`."""
    _check_config_keys(cfg, _VALID_OOD_CFG_KEYS, section="ood")
    raw_input = cfg.get("input")
    if not raw_input:
        raise ValueError("audit-ood requires an input NPZ file path.")
    input_path = _require_file(raw_input)
    if input_path.suffix.lower() != ".npz":
        raise ValueError(f"audit-ood input {input_path.name!r} must be a .npz archive.")
    fingerprints.append(fingerprint_file(input_path, name="ood_input"))

    npz = _load_npz(input_path)
    src = input_path.name
    if "X_id_test" not in npz:
        raise ValueError(f"Missing required array 'X_id_test' in {src!r}.")
    if "X_ood_test" not in npz:
        raise ValueError(f"Missing required array 'X_ood_test' in {src!r}.")

    method = str(cfg.get("method", "mahalanobis"))
    X_id_test = _as_numeric_ndarray(npz["X_id_test"], field_name="X_id_test", allowed_ndims=(1, 2))
    X_ood_test = _as_numeric_ndarray(
        npz["X_ood_test"], field_name="X_ood_test", allowed_ndims=(1, 2)
    )

    X_train: np.ndarray | None = None
    if "X_train" in npz:
        X_train = _as_numeric_ndarray(npz["X_train"], field_name="X_train", allowed_ndims=(1, 2))
    elif method in ("mahalanobis", "knn"):
        raise ValueError(f"Method {method!r} requires 'X_train' in {src!r}.")

    y_train: np.ndarray | None = None
    if "y_train" in npz:
        y_train = _as_1d_int_array(npz["y_train"], field_name="y_train")
        if X_train is not None and y_train.shape[0] != X_train.shape[0]:
            raise ValueError(
                f"Length mismatch between X_train ({X_train.shape[0]}) "
                f"and y_train ({y_train.shape[0]})."
            )

    id_train_groups: np.ndarray | None = None
    if "id_train_groups" in npz:
        id_train_groups = _as_1d_string_array(
            npz["id_train_groups"], field_name="id_train_groups"
        )
        if X_train is not None and id_train_groups.shape[0] != X_train.shape[0]:
            raise ValueError(
                f"Length mismatch between X_train ({X_train.shape[0]}) "
                f"and id_train_groups ({id_train_groups.shape[0]})."
            )

    msp_input_type = str(cfg.get("msp_input_type", "logits"))
    msp_temperature = _as_float_option(
        cfg.get("msp_temperature", 1.0), field_name="msp_temperature"
    )
    cov_method = str(cfg.get("covariance_method", cfg.get("cov_method", "ledoit_wolf")))
    shrinkage = _as_optional_float_option(cfg.get("shrinkage"), field_name="shrinkage")
    ridge_eps = _as_float_option(cfg.get("ridge_eps", 1e-4), field_name="ridge_eps")
    class_conditional = (
        _require_bool(cfg["class_conditional"], "class_conditional")
        if "class_conditional" in cfg
        else True
    )
    standardize = (
        _require_bool(cfg["standardize"], "standardize")
        if "standardize" in cfg
        else False
    )
    k = _as_int_option(cfg.get("k", 10), field_name="k")
    knn_metric = str(cfg.get("knn_metric", "l2"))
    has_no_norm = "no_knn_normalize" in cfg
    has_norm = "knn_normalize" in cfg
    no_norm_val = (
        _require_bool(cfg["no_knn_normalize"], "no_knn_normalize") if has_no_norm else False
    )
    norm_val = _require_bool(cfg["knn_normalize"], "knn_normalize") if has_norm else True
    if has_no_norm and has_norm and no_norm_val == norm_val:
        raise ValueError("Conflicting config options: 'no_knn_normalize' and 'knn_normalize'.")
    knn_normalize = norm_val if has_norm else (not no_norm_val)
    min_auroc = _as_optional_float_option(cfg.get("min_auroc"), field_name="min_auroc")
    max_fpr95 = _as_optional_float_option(cfg.get("max_fpr95"), field_name="max_fpr95")

    result = audit_ood(
        method=method,  # type: ignore[arg-type]
        X_id_test=X_id_test,
        X_ood_test=X_ood_test,
        X_train=X_train,
        y_train=y_train,
        id_train_groups=id_train_groups,
        msp_input_type=msp_input_type,  # type: ignore[arg-type]
        msp_temperature=msp_temperature,
        covariance_method=cov_method,  # type: ignore[arg-type]
        shrinkage=shrinkage,
        ridge_eps=ridge_eps,
        class_conditional=class_conditional,
        standardize=standardize,
        k=k,
        knn_metric=knn_metric,  # type: ignore[arg-type]
        knn_normalize=knn_normalize,
        min_auroc=min_auroc,
        max_fpr95=max_fpr95,
    )

    echo = {
        "input": input_path.name,
        "method": method,
        "covariance_method": cov_method,
        "ridge_eps": ridge_eps,
        "standardize": standardize,
        "k": k,
        "knn_metric": knn_metric,
        "min_auroc": min_auroc,
        "max_fpr95": max_fpr95,
    }
    return result, echo


def _resolve_config_path(raw_path: Any, *, base_dir: Path, field_name: str) -> str:
    """Resolve a path from a JSON config file relative to the config's parent directory."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Config field {field_name!r} must be a non-empty file path string.")
    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    return str(path)


def _load_audit_all_config(
    config_path: Path,
    *,
    fingerprints: list[InputFingerprint],
) -> dict[str, Any]:
    """Load and validate an ``audit-all`` JSON configuration, resolving relative paths."""
    _require_file(config_path)
    fingerprints.append(fingerprint_file(config_path, name="audit_all_config"))
    try:
        text = config_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Config file {config_path.name!r} is not valid UTF-8.") from exc

    parsed = json.loads(text, parse_constant=_reject_non_finite_json)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Config file {config_path.name!r} must contain a top-level JSON object.")
    _check_config_keys(parsed, _VALID_AUDIT_ALL_TOP_KEYS, section="audit-all")

    base_dir = config_path.parent
    normalized: dict[str, Any] = {}
    if "strict" in parsed:
        if not isinstance(parsed["strict"], bool):
            raise ValueError("Config field 'strict' must be a boolean.")
        normalized["strict"] = parsed["strict"]

    path_fields: dict[str, tuple[str, ...]] = {
        "splits": ("input",),
        "overlap": ("metadata", "windows"),
        "calibration": ("input", "val_input", "val_subjects"),
        "ood": ("input",),
    }
    for section, fields in path_fields.items():
        if section not in parsed or parsed[section] is None:
            continue
        sec_val = parsed[section]
        if not isinstance(sec_val, Mapping):
            raise ValueError(f"Config section {section!r} must be a JSON object or null.")
        sec_copy = dict(sec_val)
        for field in fields:
            if field in sec_copy and sec_copy[field] is not None:
                sec_copy[field] = _resolve_config_path(
                    sec_copy[field], base_dir=base_dir, field_name=f"{section}.{field}"
                )
        normalized[section] = sec_copy

    return normalized


def _execute_audit_all(
    args: argparse.Namespace,
    *,
    raw_argv: Sequence[str],
    report: AuditReport,
    fingerprints: list[InputFingerprint],
) -> tuple[bool, dict[str, Any]]:
    """Run all configured modules for ``audit-all`` and return ``(strict, config_echo)``."""
    merged: dict[str, Any] = {}
    cfg_name: str | None = None
    if args.config is not None:
        cfg_path = _require_file(args.config)
        cfg_name = cfg_path.name
        merged = _load_audit_all_config(cfg_path, fingerprints=fingerprints)

    strict = bool(args.strict) or bool(merged.get("strict", False))

    if args.splits_input is not None:
        splits_cfg = dict(merged.get("splits") or {})
        splits_cfg["input"] = args.splits_input
        merged["splits"] = splits_cfg

    if args.overlap_metadata is not None or args.overlap_windows is not None:
        overlap_cfg = dict(merged.get("overlap") or {})
        if args.overlap_metadata is not None:
            overlap_cfg["metadata"] = args.overlap_metadata
        if args.overlap_windows is not None:
            overlap_cfg["windows"] = args.overlap_windows
        merged["overlap"] = overlap_cfg

    if args.calibration_input is not None or args.calibration_val_input is not None:
        cal_cfg = dict(merged.get("calibration") or {})
        if args.calibration_input is not None:
            cal_cfg["input"] = args.calibration_input
        if args.calibration_val_input is not None:
            cal_cfg["val_input"] = args.calibration_val_input
        merged["calibration"] = cal_cfg

    explicit_ood_method = any(
        tok == "--ood-method" or tok.startswith("--ood-method=") for tok in raw_argv
    )
    if args.ood_input is not None or (explicit_ood_method and "ood" in merged):
        ood_cfg = dict(merged.get("ood") or {})
        if args.ood_input is not None:
            ood_cfg["input"] = args.ood_input
        if explicit_ood_method or "method" not in ood_cfg:
            ood_cfg["method"] = args.ood_method
        merged["ood"] = ood_cfg

    enabled = [m for m in ("splits", "overlap", "calibration", "ood") if m in merged]
    if not enabled:
        raise ValueError(
            "audit-all requires --config with at least one module section or "
            "at least one module input flag."
        )

    module_echo: dict[str, Any] = {}
    if cfg_name is not None:
        module_echo["config_file"] = cfg_name

    runners: list[tuple[str, Any]] = [
        ("splits", _run_splits),
        ("overlap", _run_overlap),
        ("calibration", _run_calibration),
        ("ood", _run_ood),
    ]
    for mod_name, runner in runners:
        if mod_name not in merged:
            continue
        try:
            mod_result, mod_echo = runner(merged[mod_name], fingerprints=fingerprints)
            setattr(report, mod_name, mod_result)
            module_echo[mod_name] = mod_echo
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, TypeError) as exc:
            report.findings.append(
                Finding(
                    code="CLI_INPUT_VALIDATION_ERROR",
                    module="input",
                    severity=Severity.ERROR,
                    category="validation",
                    message=f"[{mod_name}] {exc}",
                    details={"module": mod_name, "exception_type": type(exc).__name__},
                )
            )
        except Exception as exc:  # noqa: BLE001
            report.findings.append(
                Finding(
                    code="CLI_RUNTIME_ERROR",
                    module="report",
                    severity=Severity.ERROR,
                    category="runtime",
                    message=f"[{mod_name}] {exc}",
                    details={"module": mod_name, "exception_type": type(exc).__name__},
                )
            )

    return strict, module_echo


def _emit_report(
    report: AuditReport,
    out_path: str | None,
    *,
    output_format: str = "json",
    show_summary: bool = False,
) -> None:
    """Write strict JSON to ``out_path`` (when set) and formatted output/summary to stdout."""
    if out_path is not None:
        report.write_json(out_path, indent=2)
        if show_summary:
            summary_fmt = "markdown" if output_format == "markdown" else "text"
            sys.stdout.write(report.format_summary(summary_fmt) + "\n")
        elif output_format in ("text", "markdown"):
            sys.stdout.write(report.format_summary(output_format) + "\n")
    else:
        if output_format == "markdown":
            sys.stdout.write(report.format_summary("markdown") + "\n")
        elif output_format == "text" or show_summary:
            sys.stdout.write(report.format_summary("text") + "\n")
        else:
            sys.stdout.write(report.to_json(indent=2) + "\n")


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
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        if exc.code == 0 or exc.code is None:
            return int(ExitCode.OK)
        err_report = AuditReport(
            config={"command": None, "strict": False},
            findings=[
                Finding(
                    code="CLI_INPUT_VALIDATION_ERROR",
                    module="input",
                    severity=Severity.ERROR,
                    category="validation",
                    message=f"Invalid CLI invocation (exit={exc.code}).",
                    details={"exception_type": "SystemExit"},
                )
            ],
        ).finalize()
        sys.stdout.write(err_report.to_json(indent=2) + "\n")
        return int(ExitCode.INPUT_VALIDATION_ERROR)
    except _CLIUsageError as exc:
        err_report = AuditReport(
            config={"command": None, "strict": False},
            findings=[
                Finding(
                    code="CLI_INPUT_VALIDATION_ERROR",
                    module="input",
                    severity=Severity.ERROR,
                    category="validation",
                    message=str(exc),
                    details={"exception_type": "CLIUsageError"},
                )
            ],
        ).finalize()
        sys.stdout.write(err_report.to_json(indent=2) + "\n")
        return int(ExitCode.INPUT_VALIDATION_ERROR)

    strict = bool(getattr(args, "strict", False))
    out_path: str | None = getattr(args, "out", None)
    output_format: str = str(getattr(args, "format", "json"))
    show_summary: bool = bool(getattr(args, "summary", False))
    fingerprints: list[InputFingerprint] = []
    config_echo: dict[str, Any] = {"command": args.command, "strict": strict}
    report = AuditReport(input_fingerprints=fingerprints, config=config_echo)

    try:
        if args.command == "audit-splits":
            res_splits, mod_cfg = _run_splits(
                {
                    "input": args.input,
                    "split_col": args.split_col,
                    "subject_col": args.subject_col,
                    "session_col": args.session_col,
                    "block_col": args.block_col,
                    "timestamp_col": args.timestamp_col,
                    "label_col": args.label_col,
                    "min_temporal_gap": args.min_temporal_gap,
                    "imbalance_ratio_threshold": args.imbalance_threshold,
                    "allow_subject_overlap": args.allow_subject_overlap,
                    "allow_session_overlap": args.allow_session_overlap,
                    "allow_block_overlap": args.allow_block_overlap,
                    "require_causal_order": args.require_causal_order,
                    "temporal_group_col": args.temporal_group_col,
                },
                fingerprints=fingerprints,
            )
            report.splits = res_splits
            config_echo.update(mod_cfg)
        elif args.command == "audit-overlap":
            res_overlap, mod_cfg = _run_overlap(
                {
                    "metadata": args.metadata,
                    "windows": args.windows,
                    "split_col": args.split_col,
                    "start_col": args.start_col,
                    "end_col": args.end_col,
                    "group_col": args.group_col,
                    "guard_band": args.guard_band,
                    "metric": args.metric,
                    "threshold": args.threshold,
                    "no_exact_hash": args.no_exact_hash,
                    "guard_band_curve": args.guard_band_curve,
                },
                fingerprints=fingerprints,
            )
            report.overlap = res_overlap
            config_echo.update(mod_cfg)
        elif args.command == "audit-calibration":
            res_cal, mod_cfg = _run_calibration(
                {
                    "input": args.input,
                    "val_input": args.val_input,
                    "val_subjects": args.val_subjects,
                    "n_bins": args.n_bins,
                    "binning_strategy": args.binning,
                    "min_samples_per_subject": args.min_samples_per_subject,
                    "max_ece": args.max_ece,
                    "max_pooled_macro_gap": args.max_pooled_macro_gap,
                    "fail_on_pooled_macro_gap": args.fail_on_gap,
                },
                fingerprints=fingerprints,
            )
            report.calibration = res_cal
            config_echo.update(mod_cfg)
        elif args.command == "audit-ood":
            res_ood, mod_cfg = _run_ood(
                {
                    "input": args.input,
                    "method": args.method,
                    "covariance_method": args.cov_method,
                    "ridge_eps": args.ridge_eps,
                    "standardize": args.standardize,
                    "k": args.k,
                    "knn_metric": args.knn_metric,
                    "no_knn_normalize": args.no_knn_normalize,
                    "min_auroc": args.min_auroc,
                    "max_fpr95": args.max_fpr95,
                },
                fingerprints=fingerprints,
            )
            report.ood = res_ood
            config_echo.update(mod_cfg)
        elif args.command == "audit-all":
            strict, mod_cfg = _execute_audit_all(
                args,
                raw_argv=raw_argv,
                report=report,
                fingerprints=fingerprints,
            )
            config_echo["strict"] = strict
            config_echo.update(mod_cfg)
        else:  # pragma: no cover - guarded by argparse required subcommands
            raise ValueError(f"Unsupported CLI subcommand: {args.command!r}.")
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, TypeError) as exc:
        report.findings.append(
            Finding(
                code="CLI_INPUT_VALIDATION_ERROR",
                module="input",
                severity=Severity.ERROR,
                category="validation",
                message=str(exc),
                details={"exception_type": type(exc).__name__},
            )
        )
    except Exception as exc:  # noqa: BLE001
        report.findings.append(
            Finding(
                code="CLI_RUNTIME_ERROR",
                module="report",
                severity=Severity.ERROR,
                category="runtime",
                message=str(exc),
                details={"exception_type": type(exc).__name__},
            )
        )

    report.finalize(strict=strict)

    try:
        _emit_report(
            report,
            out_path,
            output_format=output_format,
            show_summary=show_summary,
        )
    except OSError as exc:
        report.findings.append(
            Finding(
                code="CLI_OUTPUT_WRITE_ERROR",
                module="report",
                severity=Severity.ERROR,
                category="runtime",
                message=f"Failed to write output report: {type(exc).__name__}.",
                details={"exception_type": type(exc).__name__},
            )
        )
        report.finalize(strict=strict)
        sys.stdout.write(report.to_json(indent=2) + "\n")
        return int(ExitCode.RUNTIME_ERROR)

    return int(report.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["build_parser", "main"]
