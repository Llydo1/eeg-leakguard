"""Versioned audit report schema, deterministic fingerprinting, and CI exit codes.

This module defines the data contracts shared across all ``eeg-leakguard`` audit
modules and the CLI. It uses only the Python standard library and ``numpy``,
enforces strict JSON serialization (never emitting ``NaN`` or ``Infinity``
tokens), and provides deterministic SHA-256 input fingerprinting.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

SCHEMA_VERSION: str = "1.0.0"
PACKAGE_VERSION: str = "0.2.1"

_VALID_FINDING_CATEGORIES: frozenset[str] = frozenset(
    {"leakage", "quality", "validation", "runtime", "info"}
)


class ExitCode(IntEnum):
    """Deterministic CLI exit codes with documented precedence.

    Precedence when multiple conditions occur in a single report:
    ``INPUT_VALIDATION_ERROR (4) > LEAKAGE_DETECTED (2) >
    QUALITY_THRESHOLD_FAILED (3) > RUNTIME_ERROR (1) > OK (0)``.
    """

    OK = 0
    RUNTIME_ERROR = 1
    LEAKAGE_DETECTED = 2
    QUALITY_THRESHOLD_FAILED = 3
    INPUT_VALIDATION_ERROR = 4


class Severity(str, Enum):
    """Severity level of an individual audit finding."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class AuditStatus(str, Enum):
    """Aggregate execution status of a module or overall audit report."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIPPED = "skipped"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format (``YYYY-MM-DDTHH:MM:SSZ``)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_non_finite_constant(token: str) -> Any:
    """Reject non-standard JSON constants (``NaN``, ``Infinity``, ``-Infinity``)."""
    raise ValueError(f"Non-standard JSON token encountered while parsing: {token!r}")


def sanitize_for_json(value: Any, *, strict_finite: bool = False) -> Any:
    """Recursively convert Python/NumPy objects into strict JSON-safe values.

    Parameters
    ----------
    value : Any
        Arbitrary object containing primitives, containers, enums, paths,
        dataclasses with ``to_dict()``, or NumPy scalars/arrays.
    strict_finite : bool, default=False
        If ``True``, raise ``ValueError`` when encountering ``NaN`` or ``Inf``
        floats. If ``False`` (default), convert non-finite floats cleanly to
        ``None`` (serialized as JSON ``null``).

    Returns
    -------
    Any
        JSON-serializable Python object guaranteed to contain no non-finite floats.
    """
    if value is None:
        return None
    if isinstance(value, Enum):
        return sanitize_for_json(value.value, strict_finite=strict_finite)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            if strict_finite:
                raise ValueError(
                    f"Non-finite float encountered during JSON serialization: {fval!r}"
                )
            return None
        return fval
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return sanitize_for_json(value.tolist(), strict_finite=strict_finite)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return sanitize_for_json(
            value.to_dict(sanitize_non_finite=not strict_finite),
            strict_finite=strict_finite,
        )
    if isinstance(value, Mapping):
        return {
            str(k): sanitize_for_json(v, strict_finite=strict_finite)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v, strict_finite=strict_finite) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [sanitize_for_json(v, strict_finite=strict_finite) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False))
    raise TypeError(f"Object of type {type(value).__name__!r} is not JSON serializable.")


def _as_optional_float(value: Any, *, field_name: str) -> float | None:
    """Convert an optional numeric value to a finite float or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Field {field_name!r} must be a float or None, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field {field_name!r} must be numeric or None, got {value!r}.") from exc
    return fval if math.isfinite(fval) else None


def _as_bool(value: Any, *, field_name: str) -> bool:
    """Validate a strict boolean field (rejecting strings such as ``'false'`` or ints)."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"Field {field_name!r} must be a boolean, got {type(value).__name__} ({value!r})."
        )
    return bool(value)


def _as_int(value: Any, *, field_name: str) -> int:
    """Convert a required integer field strictly (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Field {field_name!r} must be an int, got {type(value).__name__}.")
    return int(value)


def _as_optional_int(value: Any, *, field_name: str) -> int | None:
    """Convert an optional integer field strictly."""
    if value is None:
        return None
    return _as_int(value, field_name=field_name)


def _require_mapping(data: Any, *, cls_name: str) -> Mapping[str, Any]:
    """Ensure ``data`` is a mapping before deserializing a dataclass."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls_name}.from_dict() expected a mapping, got {type(data).__name__}.")
    return data


def _require_key(data: Mapping[str, Any], key: str, *, cls_name: str) -> Any:
    """Fetch a required key from ``data`` or raise ``ValueError``."""
    if key not in data:
        raise ValueError(f"Missing required field {key!r} in {cls_name}.")
    return data[key]


def _parse_enum(value: Any, enum_cls: type[Enum], *, field_name: str) -> Any:
    """Parse an Enum instance or raw wire value into ``enum_cls``."""
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as exc:
        valid = [member.value for member in enum_cls]
        raise ValueError(
            f"Invalid value {value!r} for {field_name!r}; expected one of {valid}."
        ) from exc


@dataclass
class Finding:
    """Single structured audit finding emitted by any ``eeg-leakguard`` module.

    Parameters
    ----------
    code : str
        Stable machine-readable code (e.g., ``"SPLIT_SUBJECT_LEAKAGE"``).
    module : str
        Originating module name (``"splits"``, ``"overlap"``, ``"calibration"``,
        ``"ood"``, ``"input"``, or ``"report"``).
    severity : Severity
        Finding severity (``info``, ``warning``, or ``error``).
    message : str
        Human-readable summary of the finding.
    category : str, default="quality"
        Semantic routing category used by :meth:`AuditReport.resolve_exit_code`:
        one of ``"leakage"``, ``"quality"``, ``"validation"``, ``"runtime"``,
        or ``"info"``.
    details : dict[str, Any], optional
        Structured diagnostic context (offending IDs, counts, thresholds).
    """

    code: str
    module: str
    severity: Severity
    message: str
    category: str = "quality"
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.severity = _parse_enum(self.severity, Severity, field_name="severity")
        if self.category not in _VALID_FINDING_CATEGORIES:
            raise ValueError(
                f"Invalid finding category {self.category!r}; "
                f"expected one of {sorted(_VALID_FINDING_CATEGORIES)}."
            )

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "code": self.code,
                "module": self.module,
                "severity": self.severity.value,
                "category": self.category,
                "message": self.message,
                "details": self.details,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Finding:
        """Deserialize a :class:`Finding` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        details = d.get("details", {})
        if not isinstance(details, Mapping):
            raise ValueError("Field 'details' in Finding must be a mapping.")
        return cls(
            code=str(_require_key(d, "code", cls_name=cls.__name__)),
            module=str(_require_key(d, "module", cls_name=cls.__name__)),
            severity=_parse_enum(
                _require_key(d, "severity", cls_name=cls.__name__),
                Severity,
                field_name="severity",
            ),
            message=str(_require_key(d, "message", cls_name=cls.__name__)),
            category=str(d.get("category", "quality")),
            details=dict(details),
        )


@dataclass
class InputFingerprint:
    """Deterministic SHA-256 fingerprint of an audited input artifact.

    Parameters
    ----------
    name : str
        Logical identifier for the audited input (e.g., ``"splits_metadata"``).
    kind : str
        Artifact kind: ``"array"``, ``"mapping"``, ``"file"``, or ``"sequence"``.
    sha256 : str
        64-character lowercase hexadecimal SHA-256 digest.
    shape : list[int] | None, optional
        Array shape when ``kind == "array"``.
    dtype : str | None, optional
        Canonical dtype description when ``kind == "array"``.
    n_bytes : int | None, optional
        Byte size of the hashed payload.
    metadata : dict[str, Any], optional
        Additional non-sensitive metadata (e.g., file basename, sorted keys).
    """

    name: str
    kind: str
    sha256: str
    shape: list[int] | None = None
    dtype: str | None = None
    n_bytes: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "name": self.name,
                "kind": self.kind,
                "sha256": self.sha256,
                "shape": self.shape,
                "dtype": self.dtype,
                "n_bytes": self.n_bytes,
                "metadata": self.metadata,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InputFingerprint:
        """Deserialize an :class:`InputFingerprint` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        raw_shape = d.get("shape")
        shape = None if raw_shape is None else [_as_int(x, field_name="shape") for x in raw_shape]
        metadata = d.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("Field 'metadata' in InputFingerprint must be a mapping.")
        return cls(
            name=str(_require_key(d, "name", cls_name=cls.__name__)),
            kind=str(_require_key(d, "kind", cls_name=cls.__name__)),
            sha256=str(_require_key(d, "sha256", cls_name=cls.__name__)),
            shape=shape,
            dtype=None if d.get("dtype") is None else str(d["dtype"]),
            n_bytes=_as_optional_int(d.get("n_bytes"), field_name="n_bytes"),
            metadata=dict(metadata),
        )


def fingerprint_array(arr: ArrayLike, *, name: str = "array") -> InputFingerprint:
    """Compute a deterministic, architecture-independent SHA-256 fingerprint of an array.

    Numeric arrays are canonicalized to C-contiguous little-endian byte order.
    String and object arrays are serialized element-wise as length-prefixed
    canonical UTF-8/JSON tokens so digests are invariant across Python runs and
    array memory layouts (views, strides, or non-contiguous slices).

    Parameters
    ----------
    arr : ArrayLike
        Input array or sequence convertible via ``numpy.asarray``.
    name : str, default="array"
        Logical input label stored in the fingerprint.

    Returns
    -------
    InputFingerprint
        Fingerprint containing SHA-256 hex digest, shape, canonical dtype, and size.
    """
    np_arr = np.asarray(arr)
    shape = [int(dim) for dim in np_arr.shape]
    hasher = hashlib.sha256()

    if np_arr.dtype.kind in ("O", "U", "S"):
        is_all_str = np_arr.dtype.kind == "U" or (
            np_arr.dtype.kind == "O" and all(isinstance(item, str) for item in np_arr.flat)
        )
        canonical_dtype = (
            "str" if is_all_str else ("bytes" if np_arr.dtype.kind == "S" else "object")
        )
        header = f"eeg-leakguard:array:v1|{canonical_dtype}|{tuple(shape)}\n".encode()
        hasher.update(header)
        n_bytes = 0
        for item in np_arr.flat:
            if isinstance(item, bytes):
                encoded = b"B:" + item
            elif isinstance(item, str):
                encoded = b"S:" + item.encode("utf-8")
            else:
                safe = sanitize_for_json(item, strict_finite=False)
                encoded = b"J:" + json.dumps(
                    safe, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
                ).encode("utf-8")
            prefix = f"{len(encoded)}:".encode("ascii")
            hasher.update(prefix)
            hasher.update(encoded)
            n_bytes += len(encoded)
        return InputFingerprint(
            name=name,
            kind="array",
            sha256=hasher.hexdigest(),
            shape=shape,
            dtype=canonical_dtype,
            n_bytes=n_bytes,
        )

    le_dtype = np_arr.dtype.newbyteorder("<") if np_arr.dtype.itemsize > 1 else np_arr.dtype
    contiguous = np.ascontiguousarray(np_arr, dtype=le_dtype)
    canonical_dtype = str(contiguous.dtype)
    header = f"eeg-leakguard:array:v1|{canonical_dtype}|{tuple(shape)}\n".encode()
    hasher.update(header)
    raw_bytes = contiguous.tobytes(order="C")
    hasher.update(raw_bytes)
    return InputFingerprint(
        name=name,
        kind="array",
        sha256=hasher.hexdigest(),
        shape=shape,
        dtype=canonical_dtype,
        n_bytes=len(raw_bytes),
    )


def fingerprint_mapping(mapping: Mapping[str, Any], *, name: str = "mapping") -> InputFingerprint:
    """Compute a deterministic SHA-256 fingerprint of a JSON-compatible mapping.

    Keys are sorted recursively and serialized in compact canonical JSON before
    hashing so key insertion order does not affect the digest.

    Parameters
    ----------
    mapping : Mapping[str, Any]
        Mapping to fingerprint (e.g., configuration dictionary or metadata record).
    name : str, default="mapping"
        Logical input label stored in the fingerprint.

    Returns
    -------
    InputFingerprint
        Fingerprint with SHA-256 hex digest and top-level sorted key list.
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a mapping, got {type(mapping).__name__}.")
    sanitized = sanitize_for_json(dict(mapping), strict_finite=False)
    canonical_json = json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")
    hasher = hashlib.sha256()
    hasher.update(b"eeg-leakguard:mapping:v1\n")
    hasher.update(canonical_json)
    return InputFingerprint(
        name=name,
        kind="mapping",
        sha256=hasher.hexdigest(),
        n_bytes=len(canonical_json),
        metadata={"keys": sorted(sanitized.keys())},
    )


def fingerprint_file(
    path: str | Path,
    *,
    name: str | None = None,
    chunk_size: int = 65536,
) -> InputFingerprint:
    """Compute a streaming SHA-256 fingerprint of a file on disk.

    Only the file basename (never the absolute local directory path) is recorded
    in ``metadata`` to preserve privacy in shared audit reports.

    Parameters
    ----------
    path : str or Path
        Path to the file to hash.
    name : str | None, optional
        Logical input label; defaults to the file basename.
    chunk_size : int, default=65536
        Read buffer size in bytes.

    Returns
    -------
    InputFingerprint
        Fingerprint containing SHA-256 digest, file size in bytes, and basename.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint non-existent file: {file_path.name}")
    hasher = hashlib.sha256()
    total_bytes = 0
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    basename = file_path.name
    return InputFingerprint(
        name=name if name is not None else basename,
        kind="file",
        sha256=hasher.hexdigest(),
        n_bytes=total_bytes,
        metadata={"filename": basename},
    )


@dataclass
class SplitAuditResult:
    """Structured result from split integrity auditing (:mod:`eeg_leakguard.splits`).

    Captures subject, session, block/recording, and temporal-gap overlaps across
    partitions or CV folds, plus per-split/per-fold class balance diagnostics.
    """

    status: AuditStatus
    n_samples: int
    split_counts: dict[str, int] = field(default_factory=dict)
    n_folds: int | None = None
    subject_overlaps: dict[str, list[str]] = field(default_factory=dict)
    session_overlaps: dict[str, list[str]] = field(default_factory=dict)
    block_overlaps: dict[str, list[str]] = field(default_factory=dict)
    temporal_gap_violations: list[dict[str, Any]] = field(default_factory=list)
    min_temporal_gap_observed: float | None = None
    per_fold_summary: list[dict[str, Any]] = field(default_factory=list)
    single_class_splits: list[str] = field(default_factory=list)
    class_imbalance_warnings: list[dict[str, Any]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = _parse_enum(self.status, AuditStatus, field_name="status")

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "status": self.status.value,
                "n_samples": self.n_samples,
                "split_counts": self.split_counts,
                "n_folds": self.n_folds,
                "subject_overlaps": self.subject_overlaps,
                "session_overlaps": self.session_overlaps,
                "block_overlaps": self.block_overlaps,
                "temporal_gap_violations": self.temporal_gap_violations,
                "min_temporal_gap_observed": self.min_temporal_gap_observed,
                "per_fold_summary": self.per_fold_summary,
                "single_class_splits": self.single_class_splits,
                "class_imbalance_warnings": self.class_imbalance_warnings,
                "findings": [
                    f.to_dict(sanitize_non_finite=sanitize_non_finite) for f in self.findings
                ],
                "summary": self.summary,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SplitAuditResult:
        """Deserialize a :class:`SplitAuditResult` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        return cls(
            status=_parse_enum(
                _require_key(d, "status", cls_name=cls.__name__),
                AuditStatus,
                field_name="status",
            ),
            n_samples=_as_int(
                _require_key(d, "n_samples", cls_name=cls.__name__), field_name="n_samples"
            ),
            split_counts={
                str(k): _as_int(v, field_name="split_counts")
                for k, v in d.get("split_counts", {}).items()
            },
            n_folds=_as_optional_int(d.get("n_folds"), field_name="n_folds"),
            subject_overlaps={
                str(k): [str(x) for x in v] for k, v in d.get("subject_overlaps", {}).items()
            },
            session_overlaps={
                str(k): [str(x) for x in v] for k, v in d.get("session_overlaps", {}).items()
            },
            block_overlaps={
                str(k): [str(x) for x in v] for k, v in d.get("block_overlaps", {}).items()
            },
            temporal_gap_violations=[dict(x) for x in d.get("temporal_gap_violations", [])],
            min_temporal_gap_observed=_as_optional_float(
                d.get("min_temporal_gap_observed"), field_name="min_temporal_gap_observed"
            ),
            per_fold_summary=[dict(x) for x in d.get("per_fold_summary", [])],
            single_class_splits=[str(x) for x in d.get("single_class_splits", [])],
            class_imbalance_warnings=[dict(x) for x in d.get("class_imbalance_warnings", [])],
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            summary=dict(d.get("summary", {})),
        )


@dataclass
class OverlapAuditResult:
    """Structured result from window overlap auditing (:mod:`eeg_leakguard.overlap`).

    Captures cross-split sliding-window interval overlaps, guard-band violations,
    exact hash matches, cosine/Pearson near-duplicates, and optional guard-band
    sensitivity curves.
    """

    status: AuditStatus
    n_windows: int
    cross_split_interval_overlaps: int = 0
    max_overlap_duration: float = 0.0
    overlap_pairs: list[dict[str, Any]] = field(default_factory=list)
    guard_band: float | None = None
    guard_band_violations: int = 0
    guard_band_violation_pairs: list[dict[str, Any]] = field(default_factory=list)
    exact_duplicate_pairs: int = 0
    exact_duplicate_examples: list[dict[str, Any]] = field(default_factory=list)
    near_duplicate_metric: str | None = None
    near_duplicate_threshold: float | None = None
    near_duplicate_pairs: int = 0
    max_cross_split_similarity: float | None = None
    near_duplicate_examples: list[dict[str, Any]] = field(default_factory=list)
    guard_band_curve: list[dict[str, Any]] | None = None
    findings: list[Finding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = _parse_enum(self.status, AuditStatus, field_name="status")
        if isinstance(self.max_overlap_duration, bool):
            raise ValueError("max_overlap_duration must be a non-negative finite float.")
        val = float(self.max_overlap_duration)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                "max_overlap_duration must be finite and >= 0.0, "
                f"got {self.max_overlap_duration!r}."
            )
        self.max_overlap_duration = val

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "status": self.status.value,
                "n_windows": self.n_windows,
                "cross_split_interval_overlaps": self.cross_split_interval_overlaps,
                "max_overlap_duration": self.max_overlap_duration,
                "overlap_pairs": self.overlap_pairs,
                "guard_band": self.guard_band,
                "guard_band_violations": self.guard_band_violations,
                "guard_band_violation_pairs": self.guard_band_violation_pairs,
                "exact_duplicate_pairs": self.exact_duplicate_pairs,
                "exact_duplicate_examples": self.exact_duplicate_examples,
                "near_duplicate_metric": self.near_duplicate_metric,
                "near_duplicate_threshold": self.near_duplicate_threshold,
                "near_duplicate_pairs": self.near_duplicate_pairs,
                "max_cross_split_similarity": self.max_cross_split_similarity,
                "near_duplicate_examples": self.near_duplicate_examples,
                "guard_band_curve": self.guard_band_curve,
                "findings": [
                    f.to_dict(sanitize_non_finite=sanitize_non_finite) for f in self.findings
                ],
                "summary": self.summary,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlapAuditResult:
        """Deserialize an :class:`OverlapAuditResult` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        raw_curve = d.get("guard_band_curve")
        curve = None if raw_curve is None else [dict(x) for x in raw_curve]
        if "max_overlap_duration" in d:
            if d["max_overlap_duration"] is None:
                raise ValueError(
                    "Field 'max_overlap_duration' must be a non-negative finite float, got None."
                )
            max_ov = _as_optional_float(
                d["max_overlap_duration"], field_name="max_overlap_duration"
            )
            if max_ov is None:
                raise ValueError(
                    "Field 'max_overlap_duration' must be a non-negative finite float."
                )
        else:
            max_ov = 0.0
        return cls(
            status=_parse_enum(
                _require_key(d, "status", cls_name=cls.__name__),
                AuditStatus,
                field_name="status",
            ),
            n_windows=_as_int(
                _require_key(d, "n_windows", cls_name=cls.__name__), field_name="n_windows"
            ),
            cross_split_interval_overlaps=_as_int(
                d.get("cross_split_interval_overlaps", 0),
                field_name="cross_split_interval_overlaps",
            ),
            max_overlap_duration=max_ov,
            overlap_pairs=[dict(x) for x in d.get("overlap_pairs", [])],
            guard_band=_as_optional_float(d.get("guard_band"), field_name="guard_band"),
            guard_band_violations=_as_int(
                d.get("guard_band_violations", 0), field_name="guard_band_violations"
            ),
            guard_band_violation_pairs=[dict(x) for x in d.get("guard_band_violation_pairs", [])],
            exact_duplicate_pairs=_as_int(
                d.get("exact_duplicate_pairs", 0), field_name="exact_duplicate_pairs"
            ),
            exact_duplicate_examples=[dict(x) for x in d.get("exact_duplicate_examples", [])],
            near_duplicate_metric=None
            if d.get("near_duplicate_metric") is None
            else str(d["near_duplicate_metric"]),
            near_duplicate_threshold=_as_optional_float(
                d.get("near_duplicate_threshold"), field_name="near_duplicate_threshold"
            ),
            near_duplicate_pairs=_as_int(
                d.get("near_duplicate_pairs", 0), field_name="near_duplicate_pairs"
            ),
            max_cross_split_similarity=_as_optional_float(
                d.get("max_cross_split_similarity"), field_name="max_cross_split_similarity"
            ),
            near_duplicate_examples=[dict(x) for x in d.get("near_duplicate_examples", [])],
            guard_band_curve=curve,
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            summary=dict(d.get("summary", {})),
        )


@dataclass
class TemperatureScalingResult:
    """Validation-only temperature scaling diagnostics.

    Records the fitted scalar temperature (always fit strictly on ``fit_split="val"``),
    validation NLL before/after fitting, and held-out test calibration metrics before
    and after applying the frozen temperature.
    """

    temperature: float
    val_nll_before: float | None
    val_nll_after: float | None
    fit_split: str = "val"
    test_ece_before: float | None = None
    test_ece_after: float | None = None
    test_subject_macro_ece_before: float | None = None
    test_subject_macro_ece_after: float | None = None
    test_nll_before: float | None = None
    test_nll_after: float | None = None
    test_brier_before: float | None = None
    test_brier_after: float | None = None
    test_subject_macro_nll_before: float | None = None
    test_subject_macro_nll_after: float | None = None
    test_subject_macro_brier_before: float | None = None
    test_subject_macro_brier_after: float | None = None
    test_subject_level_after: dict[str, Any] | None = None
    converged: bool = True

    def __post_init__(self) -> None:
        if self.fit_split != "val":
            raise ValueError(
                f"TemperatureScalingResult requires fit_split='val' to prevent test contamination, "
                f"got {self.fit_split!r}."
            )

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "fit_split": self.fit_split,
                "temperature": self.temperature,
                "val_nll_before": self.val_nll_before,
                "val_nll_after": self.val_nll_after,
                "test_ece_before": self.test_ece_before,
                "test_ece_after": self.test_ece_after,
                "test_subject_macro_ece_before": self.test_subject_macro_ece_before,
                "test_subject_macro_ece_after": self.test_subject_macro_ece_after,
                "test_nll_before": self.test_nll_before,
                "test_nll_after": self.test_nll_after,
                "test_brier_before": self.test_brier_before,
                "test_brier_after": self.test_brier_after,
                "test_subject_macro_nll_before": self.test_subject_macro_nll_before,
                "test_subject_macro_nll_after": self.test_subject_macro_nll_after,
                "test_subject_macro_brier_before": self.test_subject_macro_brier_before,
                "test_subject_macro_brier_after": self.test_subject_macro_brier_after,
                "test_subject_level_after": self.test_subject_level_after,
                "converged": self.converged,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemperatureScalingResult:
        """Deserialize a :class:`TemperatureScalingResult` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        temp = _as_optional_float(
            _require_key(d, "temperature", cls_name=cls.__name__), field_name="temperature"
        )
        if temp is None or temp <= 0.0:
            raise ValueError(
                f"Temperature must be a positive finite float, got {d.get('temperature')!r}."
            )
        raw_tsla = d.get("test_subject_level_after")
        tsla = (
            None
            if raw_tsla is None
            else dict(_require_mapping(raw_tsla, cls_name="test_subject_level_after"))
        )
        return cls(
            fit_split=str(d.get("fit_split", "val")),
            temperature=temp,
            val_nll_before=_as_optional_float(d.get("val_nll_before"), field_name="val_nll_before"),
            val_nll_after=_as_optional_float(d.get("val_nll_after"), field_name="val_nll_after"),
            test_ece_before=_as_optional_float(
                d.get("test_ece_before"), field_name="test_ece_before"
            ),
            test_ece_after=_as_optional_float(d.get("test_ece_after"), field_name="test_ece_after"),
            test_subject_macro_ece_before=_as_optional_float(
                d.get("test_subject_macro_ece_before"), field_name="test_subject_macro_ece_before"
            ),
            test_subject_macro_ece_after=_as_optional_float(
                d.get("test_subject_macro_ece_after"), field_name="test_subject_macro_ece_after"
            ),
            test_nll_before=_as_optional_float(
                d.get("test_nll_before"), field_name="test_nll_before"
            ),
            test_nll_after=_as_optional_float(d.get("test_nll_after"), field_name="test_nll_after"),
            test_brier_before=_as_optional_float(
                d.get("test_brier_before"), field_name="test_brier_before"
            ),
            test_brier_after=_as_optional_float(
                d.get("test_brier_after"), field_name="test_brier_after"
            ),
            test_subject_macro_nll_before=_as_optional_float(
                d.get("test_subject_macro_nll_before"), field_name="test_subject_macro_nll_before"
            ),
            test_subject_macro_nll_after=_as_optional_float(
                d.get("test_subject_macro_nll_after"), field_name="test_subject_macro_nll_after"
            ),
            test_subject_macro_brier_before=_as_optional_float(
                d.get("test_subject_macro_brier_before"),
                field_name="test_subject_macro_brier_before",
            ),
            test_subject_macro_brier_after=_as_optional_float(
                d.get("test_subject_macro_brier_after"),
                field_name="test_subject_macro_brier_after",
            ),
            test_subject_level_after=tsla,
            converged=_as_bool(d["converged"], field_name="converged")
            if "converged" in d
            else True,
        )


@dataclass
class CalibrationAuditResult:
    """Structured result from calibration auditing (:mod:`eeg_leakguard.calibration`)."""

    status: AuditStatus
    n_samples: int
    n_classes: int
    n_subjects: int | None = None
    pooled_ece: float | None = None
    subject_macro_ece: float | None = None
    subject_ece_std: float | None = None
    subject_ece_min: float | None = None
    subject_ece_max: float | None = None
    pooled_vs_macro_gap: float | None = None
    brier_score: float | None = None
    nll: float | None = None
    n_bins: int = 15
    binning_strategy: str = "uniform"
    reliability_bins: list[dict[str, Any]] = field(default_factory=list)
    per_subject_ece: dict[str, dict[str, Any]] = field(default_factory=dict)
    temperature_scaling: TemperatureScalingResult | None = None
    subject_level_summary: dict[str, Any] | None = None
    findings: list[Finding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = _parse_enum(self.status, AuditStatus, field_name="status")

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "status": self.status.value,
                "n_samples": self.n_samples,
                "n_classes": self.n_classes,
                "n_subjects": self.n_subjects,
                "pooled_ece": self.pooled_ece,
                "subject_macro_ece": self.subject_macro_ece,
                "subject_ece_std": self.subject_ece_std,
                "subject_ece_min": self.subject_ece_min,
                "subject_ece_max": self.subject_ece_max,
                "pooled_vs_macro_gap": self.pooled_vs_macro_gap,
                "brier_score": self.brier_score,
                "nll": self.nll,
                "n_bins": self.n_bins,
                "binning_strategy": self.binning_strategy,
                "reliability_bins": self.reliability_bins,
                "per_subject_ece": self.per_subject_ece,
                "temperature_scaling": None
                if self.temperature_scaling is None
                else self.temperature_scaling.to_dict(sanitize_non_finite=sanitize_non_finite),
                "subject_level_summary": self.subject_level_summary,
                "findings": [
                    f.to_dict(sanitize_non_finite=sanitize_non_finite) for f in self.findings
                ],
                "summary": self.summary,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationAuditResult:
        """Deserialize a :class:`CalibrationAuditResult` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        raw_ts = d.get("temperature_scaling")
        ts = None if raw_ts is None else TemperatureScalingResult.from_dict(raw_ts)
        raw_sls = d.get("subject_level_summary")
        sls = (
            None
            if raw_sls is None
            else dict(_require_mapping(raw_sls, cls_name="subject_level_summary"))
        )
        return cls(
            status=_parse_enum(
                _require_key(d, "status", cls_name=cls.__name__),
                AuditStatus,
                field_name="status",
            ),
            n_samples=_as_int(
                _require_key(d, "n_samples", cls_name=cls.__name__), field_name="n_samples"
            ),
            n_classes=_as_int(
                _require_key(d, "n_classes", cls_name=cls.__name__), field_name="n_classes"
            ),
            n_subjects=_as_optional_int(d.get("n_subjects"), field_name="n_subjects"),
            pooled_ece=_as_optional_float(d.get("pooled_ece"), field_name="pooled_ece"),
            subject_macro_ece=_as_optional_float(
                d.get("subject_macro_ece"), field_name="subject_macro_ece"
            ),
            subject_ece_std=_as_optional_float(
                d.get("subject_ece_std"), field_name="subject_ece_std"
            ),
            subject_ece_min=_as_optional_float(
                d.get("subject_ece_min"), field_name="subject_ece_min"
            ),
            subject_ece_max=_as_optional_float(
                d.get("subject_ece_max"), field_name="subject_ece_max"
            ),
            pooled_vs_macro_gap=_as_optional_float(
                d.get("pooled_vs_macro_gap"), field_name="pooled_vs_macro_gap"
            ),
            brier_score=_as_optional_float(d.get("brier_score"), field_name="brier_score"),
            nll=_as_optional_float(d.get("nll"), field_name="nll"),
            n_bins=_as_int(d.get("n_bins", 15), field_name="n_bins"),
            binning_strategy=str(d.get("binning_strategy", "uniform")),
            reliability_bins=[dict(b) for b in d.get("reliability_bins", [])],
            per_subject_ece={str(k): dict(v) for k, v in d.get("per_subject_ece", {}).items()},
            temperature_scaling=ts,
            subject_level_summary=sls,
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            summary=dict(d.get("summary", {})),
        )


@dataclass
class OODAuditResult:
    """Structured result from train-only OOD detection auditing (:mod:`eeg_leakguard.ood`).

    Enforces two explicit conventions recorded directly in every report:
    - ``score_direction = "higher_is_ood"``: larger scores denote higher OOD likelihood.
    - ``fpr95_definition = "fpr_ood_at_95_tpr_id"``: fraction of OOD test samples
      falsely accepted as ID at the threshold achieving ``>= 95%`` ID true positive rate.
    """

    status: AuditStatus
    method: str
    score_direction: str = "higher_is_ood"
    fpr95_definition: str = "fpr_ood_at_95_tpr_id"
    fit_split: str = "train"
    covariance_method: str | None = None
    shrinkage_alpha: float | None = None
    feature_dim: int | None = None
    n_train: int = 0
    n_id_test: int = 0
    n_ood_test: int = 0
    auroc: float | None = None
    auprc: float | None = None
    fpr_at_95_tpr: float | None = None
    threshold_at_95_tpr: float | None = None
    id_score_stats: dict[str, float | None] = field(default_factory=dict)
    ood_score_stats: dict[str, float | None] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = _parse_enum(self.status, AuditStatus, field_name="status")
        if self.score_direction != "higher_is_ood":
            raise ValueError(
                "OODAuditResult enforces score_direction='higher_is_ood', "
                f"got {self.score_direction!r}."
            )
        if self.fpr95_definition != "fpr_ood_at_95_tpr_id":
            raise ValueError(
                f"OODAuditResult enforces fpr95_definition='fpr_ood_at_95_tpr_id', "
                f"got {self.fpr95_definition!r}."
            )
        if self.fit_split != "train":
            raise ValueError(
                f"OODAuditResult enforces fit_split='train' to prevent test contamination, "
                f"got {self.fit_split!r}."
            )

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "status": self.status.value,
                "method": self.method,
                "score_direction": self.score_direction,
                "fpr95_definition": self.fpr95_definition,
                "fit_split": self.fit_split,
                "covariance_method": self.covariance_method,
                "shrinkage_alpha": self.shrinkage_alpha,
                "feature_dim": self.feature_dim,
                "n_train": self.n_train,
                "n_id_test": self.n_id_test,
                "n_ood_test": self.n_ood_test,
                "auroc": self.auroc,
                "auprc": self.auprc,
                "fpr_at_95_tpr": self.fpr_at_95_tpr,
                "threshold_at_95_tpr": self.threshold_at_95_tpr,
                "id_score_stats": self.id_score_stats,
                "ood_score_stats": self.ood_score_stats,
                "findings": [
                    f.to_dict(sanitize_non_finite=sanitize_non_finite) for f in self.findings
                ],
                "summary": self.summary,
            },
            strict_finite=not sanitize_non_finite,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OODAuditResult:
        """Deserialize an :class:`OODAuditResult` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        return cls(
            status=_parse_enum(
                _require_key(d, "status", cls_name=cls.__name__),
                AuditStatus,
                field_name="status",
            ),
            method=str(_require_key(d, "method", cls_name=cls.__name__)),
            score_direction=str(d.get("score_direction", "higher_is_ood")),
            fpr95_definition=str(d.get("fpr95_definition", "fpr_ood_at_95_tpr_id")),
            fit_split=str(d.get("fit_split", "train")),
            covariance_method=None
            if d.get("covariance_method") is None
            else str(d["covariance_method"]),
            shrinkage_alpha=_as_optional_float(
                d.get("shrinkage_alpha"), field_name="shrinkage_alpha"
            ),
            feature_dim=_as_optional_int(d.get("feature_dim"), field_name="feature_dim"),
            n_train=_as_int(d.get("n_train", 0), field_name="n_train"),
            n_id_test=_as_int(d.get("n_id_test", 0), field_name="n_id_test"),
            n_ood_test=_as_int(d.get("n_ood_test", 0), field_name="n_ood_test"),
            auroc=_as_optional_float(d.get("auroc"), field_name="auroc"),
            auprc=_as_optional_float(d.get("auprc"), field_name="auprc"),
            fpr_at_95_tpr=_as_optional_float(d.get("fpr_at_95_tpr"), field_name="fpr_at_95_tpr"),
            threshold_at_95_tpr=_as_optional_float(
                d.get("threshold_at_95_tpr"), field_name="threshold_at_95_tpr"
            ),
            id_score_stats={
                str(k): _as_optional_float(v, field_name=f"id_score_stats.{k}")
                for k, v in d.get("id_score_stats", {}).items()
            },
            ood_score_stats={
                str(k): _as_optional_float(v, field_name=f"ood_score_stats.{k}")
                for k, v in d.get("ood_score_stats", {}).items()
            },
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            summary=dict(d.get("summary", {})),
        )


@dataclass
class AuditReport:
    """Top-level versioned audit report emitted by ``eeg-leakguard``.

    Aggregates one or more module results (``splits``, ``overlap``,
    ``calibration``, ``ood``), SHA-256 input fingerprints, configuration
    metadata, findings, overall status, and deterministic CI exit code.
    """

    schema_version: str = SCHEMA_VERSION
    package_version: str = PACKAGE_VERSION
    timestamp_utc: str = field(default_factory=utc_now_iso)
    input_fingerprints: list[InputFingerprint] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    status: AuditStatus = AuditStatus.PASS
    exit_code: ExitCode = ExitCode.OK
    findings: list[Finding] = field(default_factory=list)
    splits: SplitAuditResult | None = None
    overlap: OverlapAuditResult | None = None
    calibration: CalibrationAuditResult | None = None
    ood: OODAuditResult | None = None

    def __post_init__(self) -> None:
        self.status = _parse_enum(self.status, AuditStatus, field_name="status")
        self.exit_code = _parse_enum(self.exit_code, ExitCode, field_name="exit_code")
        major = self.schema_version.split(".", maxsplit=1)[0]
        expected_major = SCHEMA_VERSION.split(".", maxsplit=1)[0]
        if major != expected_major:
            raise ValueError(
                f"Unsupported schema major version {self.schema_version!r}; "
                f"expected major version {expected_major}.x.y."
            )

    def _module_results(
        self,
    ) -> tuple[
        SplitAuditResult | OverlapAuditResult | CalibrationAuditResult | OODAuditResult,
        ...,
    ]:
        """Return all populated sub-module results in canonical order."""
        results = []
        for mod in (self.splits, self.overlap, self.calibration, self.ood):
            if mod is not None:
                results.append(mod)
        return tuple(results)

    def all_findings(self) -> list[Finding]:
        """Return top-level and sub-module findings in canonical order without exact duplicates."""
        combined: list[Finding] = []
        seen: set[str] = set()
        sources: list[Sequence[Finding]] = [self.findings] + [
            mod.findings for mod in self._module_results()
        ]
        for group in sources:
            for item in group:
                key = json.dumps(item.to_dict(), sort_keys=True, allow_nan=False)
                if key not in seen:
                    seen.add(key)
                    combined.append(item)
        return combined

    def resolve_status(self, *, strict: bool = False) -> AuditStatus:
        """Compute aggregate :class:`AuditStatus` from sub-modules and findings.

        Parameters
        ----------
        strict : bool, default=False
            If ``True``, treat any ``WARNING`` finding or ``WARN`` module status
            as ``FAIL``.

        Returns
        -------
        AuditStatus
            Resolved aggregate status.
        """
        modules = self._module_results()
        findings = self.all_findings()

        has_error = any(m.status == AuditStatus.FAIL for m in modules) or any(
            f.severity == Severity.ERROR for f in findings
        )
        has_warning = any(m.status == AuditStatus.WARN for m in modules) or any(
            f.severity == Severity.WARNING for f in findings
        )

        if has_error or (strict and has_warning):
            return AuditStatus.FAIL
        if has_warning:
            return AuditStatus.WARN
        if any(m.status != AuditStatus.SKIPPED for m in modules):
            return AuditStatus.PASS
        if not modules and not findings:
            return AuditStatus.SKIPPED
        return AuditStatus.PASS

    def resolve_exit_code(self, *, strict: bool = False) -> ExitCode:
        """Compute deterministic :class:`ExitCode` with strict category precedence.

        Precedence order:
        1. ``INPUT_VALIDATION_ERROR (4)``: ``validation`` finding at ``ERROR`` (or
           ``WARNING`` if ``strict``).
        2. ``LEAKAGE_DETECTED (2)``: ``splits``/``overlap`` ``FAIL`` status or
           ``leakage`` finding at ``ERROR`` (or ``WARNING`` if ``strict``).
        3. ``QUALITY_THRESHOLD_FAILED (3)``: ``calibration``/``ood`` ``FAIL`` status,
           ``quality`` finding at ``ERROR`` (or ``WARNING`` if ``strict``), or any
           remaining non-runtime ``WARNING`` if ``strict``.
        4. ``RUNTIME_ERROR (1)``: ``runtime`` finding at ``ERROR`` (or ``WARNING`` if
           ``strict``) or any remaining ``ERROR`` finding.
        5. ``OK (0)``: clean audit.

        Parameters
        ----------
        strict : bool, default=False
            Promote warnings to failures routed strictly by ``finding.category``.

        Returns
        -------
        ExitCode
            Resolved exit code.
        """
        findings = self.all_findings()

        def _finding_triggered(f: Finding) -> bool:
            return f.severity == Severity.ERROR or (strict and f.severity == Severity.WARNING)

        def _module_failed(mod: Any) -> bool:
            return mod is not None and mod.status == AuditStatus.FAIL

        if any(f.category == "validation" and _finding_triggered(f) for f in findings):
            return ExitCode.INPUT_VALIDATION_ERROR

        if (
            _module_failed(self.splits)
            or _module_failed(self.overlap)
            or any(f.category == "leakage" and _finding_triggered(f) for f in findings)
        ):
            return ExitCode.LEAKAGE_DETECTED

        if (
            _module_failed(self.calibration)
            or _module_failed(self.ood)
            or any(f.category == "quality" and _finding_triggered(f) for f in findings)
            or (
                strict
                and any(
                    f.severity == Severity.WARNING and f.category != "runtime"
                    for f in findings
                )
            )
        ):
            return ExitCode.QUALITY_THRESHOLD_FAILED

        if any(f.category == "runtime" and _finding_triggered(f) for f in findings) or any(
            f.severity == Severity.ERROR for f in findings
        ):
            return ExitCode.RUNTIME_ERROR

        return ExitCode.OK

    def finalize(self, *, strict: bool = False) -> AuditReport:
        """Recompute and store ``status`` and ``exit_code`` in place, returning ``self``."""
        self.status = self.resolve_status(strict=strict)
        self.exit_code = self.resolve_exit_code(strict=strict)
        return self

    def format_summary(self, fmt: Literal["text", "markdown"] = "text") -> str:
        """Format a concise human-readable summary in plain text or Markdown.

        Parameters
        ----------
        fmt : {"text", "markdown"}, default="text"
            Output formatting style (pure stdlib, no external dependencies).

        Returns
        -------
        str
            Formatted report summary summarizing verdict, exit code, module
            metrics, and aggregated findings.
        """
        if fmt not in ("text", "markdown"):
            raise ValueError(f"Unsupported summary format {fmt!r}; expected 'text' or 'markdown'.")

        is_md = fmt == "markdown"
        lines: list[str] = []
        verdict = self.status.value.upper()
        code_val = int(self.exit_code)
        code_name = self.exit_code.name

        if is_md:
            lines.append(f"## eeg-leakguard Audit Report — {verdict} (exit {code_val})")
            lines.append("")
            lines.append(
                f"- **Status**: `{verdict}` (`{code_name}`, exit code `{code_val}`)"
            )
            lines.append(
                f"- **Version**: package `{self.package_version}` / schema `{self.schema_version}`"
            )
            lines.append(f"- **Timestamp (UTC)**: `{self.timestamp_utc}`")
            if self.input_fingerprints:
                names = ", ".join(
                    f"`{fp.metadata.get('filename', fp.name)}`" for fp in self.input_fingerprints
                )
                lines.append(f"- **Inputs**: {names}")
        else:
            lines.append(f"eeg-leakguard Audit Report: {verdict} ({code_name}, exit={code_val})")
            lines.append(
                f"Version: package={self.package_version} schema={self.schema_version} "
                f"timestamp={self.timestamp_utc}"
            )
            if self.input_fingerprints:
                names = ", ".join(
                    str(fp.metadata.get("filename", fp.name)) for fp in self.input_fingerprints
                )
                lines.append(f"Inputs: {names}")

        def _fmt_num(val: float | None, digits: int = 4) -> str:
            return "n/a" if val is None else f"{val:.{digits}f}"

        mod_rows: list[tuple[str, str, str]] = []
        if self.splits is not None:
            s = self.splits
            total_gap_viol = s.summary.get(
                "total_temporal_gap_violations", len(s.temporal_gap_violations)
            )
            gap_suffix = (
                " (truncated)" if s.summary.get("temporal_gap_violations_truncated") else ""
            )
            detail = (
                f"n={s.n_samples}, subj_ov={len(s.subject_overlaps)}, "
                f"ses_ov={len(s.session_overlaps)}, blk_ov={len(s.block_overlaps)}, "
                f"gap_viol={total_gap_viol}{gap_suffix}, "
                f"min_gap={_fmt_num(s.min_temporal_gap_observed)}"
            )
            mod_rows.append(("splits", s.status.value.upper(), detail))
        if self.overlap is not None:
            o = self.overlap
            detail = (
                f"n={o.n_windows}, overlaps={o.cross_split_interval_overlaps}, "
                f"guard_viol={o.guard_band_violations}, "
                f"exact_dups={o.exact_duplicate_pairs}, "
                f"near_dups={o.near_duplicate_pairs}"
            )
            mod_rows.append(("overlap", o.status.value.upper(), detail))
        if self.calibration is not None:
            c = self.calibration
            detail = (
                f"n={c.n_samples}, pooled_ece={_fmt_num(c.pooled_ece)}, "
                f"macro_ece={_fmt_num(c.subject_macro_ece)}, "
                f"gap={_fmt_num(c.pooled_vs_macro_gap)}, "
                f"brier={_fmt_num(c.brier_score)}, nll={_fmt_num(c.nll)}"
            )
            if c.temperature_scaling is not None:
                detail += f", T={c.temperature_scaling.temperature:.4f}"
            mod_rows.append(("calibration", c.status.value.upper(), detail))
        if self.ood is not None:
            d = self.ood
            detail = (
                f"method={d.method}, auroc={_fmt_num(d.auroc)}, "
                f"auprc={_fmt_num(d.auprc)}, fpr95={_fmt_num(d.fpr_at_95_tpr)}"
            )
            mod_rows.append(("ood", d.status.value.upper(), detail))

        if mod_rows:
            if is_md:
                lines.append("")
                lines.append("### Modules")
                lines.append("| Module | Status | Key Metrics |")
                lines.append("| --- | --- | --- |")
                for mod_name, mod_status, detail in mod_rows:
                    lines.append(f"| `{mod_name}` | `{mod_status}` | {detail} |")
            else:
                lines.append("")
                lines.append("Modules:")
                for mod_name, mod_status, detail in mod_rows:
                    lines.append(f"  - {mod_name} [{mod_status}]: {detail}")

        findings = self.all_findings()
        if findings:
            if is_md:
                lines.append("")
                lines.append(f"### Findings ({len(findings)})")
                for f in findings:
                    lines.append(
                        f"- **`{f.severity.value.upper()}`** (`{f.category}` / `{f.module}` / "
                        f"`{f.code}`): {f.message}"
                    )
            else:
                lines.append("")
                lines.append(f"Findings ({len(findings)}):")
                for f in findings:
                    lines.append(
                        f"  - [{f.severity.value.upper()}] ({f.category}/{f.module}) "
                        f"{f.code}: {f.message}"
                    )
        else:
            lines.append("")
            lines.append("### Findings" if is_md else "Findings: none")
            if is_md:
                lines.append("No findings reported.")

        return "\n".join(lines)

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        """Serialize the full report to a JSON-compatible dictionary."""
        return sanitize_for_json(
            {
                "schema_version": self.schema_version,
                "package_version": self.package_version,
                "timestamp_utc": self.timestamp_utc,
                "input_fingerprints": [
                    fp.to_dict(sanitize_non_finite=sanitize_non_finite)
                    for fp in self.input_fingerprints
                ],
                "config": self.config,
                "status": self.status.value,
                "exit_code": int(self.exit_code),
                "findings": [
                    f.to_dict(sanitize_non_finite=sanitize_non_finite) for f in self.findings
                ],
                "splits": None
                if self.splits is None
                else self.splits.to_dict(sanitize_non_finite=sanitize_non_finite),
                "overlap": None
                if self.overlap is None
                else self.overlap.to_dict(sanitize_non_finite=sanitize_non_finite),
                "calibration": None
                if self.calibration is None
                else self.calibration.to_dict(sanitize_non_finite=sanitize_non_finite),
                "ood": None
                if self.ood is None
                else self.ood.to_dict(sanitize_non_finite=sanitize_non_finite),
            },
            strict_finite=not sanitize_non_finite,
        )

    def to_json(
        self,
        *,
        indent: int | None = 2,
        sort_keys: bool = False,
        strict_finite: bool = False,
    ) -> str:
        """Serialize the report to a strict JSON string (no ``NaN``/``Infinity``).

        Always uses ``allow_nan=False`` so ``NaN`` and ``Infinity`` tokens can
        never appear in the output.

        Parameters
        ----------
        indent : int | None, default=2
            JSON indentation level (``None`` for compact single-line output).
        sort_keys : bool, default=False
            Whether to sort dictionary keys lexicographically.
        strict_finite : bool, default=False
            If ``True``, raise ``ValueError`` if any non-finite float is present.
            If ``False`` (default), convert non-finite floats cleanly to ``null``.

        Returns
        -------
        str
            Strict JSON text.
        """
        payload = self.to_dict(sanitize_non_finite=not strict_finite)
        return json.dumps(
            payload,
            indent=indent,
            sort_keys=sort_keys,
            allow_nan=False,
            ensure_ascii=False,
        )

    def write_json(
        self,
        path: str | Path,
        *,
        indent: int | None = 2,
        sort_keys: bool = False,
        strict_finite: bool = False,
    ) -> Path:
        """Write the report to disk as UTF-8 encoded strict JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            self.to_json(indent=indent, sort_keys=sort_keys, strict_finite=strict_finite) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditReport:
        """Deserialize an :class:`AuditReport` from a dictionary."""
        d = _require_mapping(data, cls_name=cls.__name__)
        raw_splits = d.get("splits")
        raw_overlap = d.get("overlap")
        raw_cal = d.get("calibration")
        raw_ood = d.get("ood")
        config = d.get("config", {})
        if not isinstance(config, Mapping):
            raise ValueError("Field 'config' in AuditReport must be a mapping.")
        return cls(
            schema_version=str(_require_key(d, "schema_version", cls_name=cls.__name__)),
            package_version=str(_require_key(d, "package_version", cls_name=cls.__name__)),
            timestamp_utc=str(_require_key(d, "timestamp_utc", cls_name=cls.__name__)),
            input_fingerprints=[
                InputFingerprint.from_dict(fp) for fp in d.get("input_fingerprints", [])
            ],
            config=dict(config),
            status=_parse_enum(
                _require_key(d, "status", cls_name=cls.__name__),
                AuditStatus,
                field_name="status",
            ),
            exit_code=_parse_enum(
                _require_key(d, "exit_code", cls_name=cls.__name__),
                ExitCode,
                field_name="exit_code",
            ),
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
            splits=None if raw_splits is None else SplitAuditResult.from_dict(raw_splits),
            overlap=None if raw_overlap is None else OverlapAuditResult.from_dict(raw_overlap),
            calibration=None if raw_cal is None else CalibrationAuditResult.from_dict(raw_cal),
            ood=None if raw_ood is None else OODAuditResult.from_dict(raw_ood),
        )

    @classmethod
    def from_json(cls, payload: str) -> AuditReport:
        """Parse a strict JSON string into an :class:`AuditReport`.

        Rejects non-standard ``NaN``, ``Infinity``, and ``-Infinity`` tokens.
        """
        parsed = json.loads(payload, parse_constant=_reject_non_finite_constant)
        return cls.from_dict(parsed)

    @classmethod
    def read_json(cls, path: str | Path) -> AuditReport:
        """Read a UTF-8 JSON report file from disk and deserialize it."""
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_json(text)


def get_audit_report_json_schema() -> dict[str, Any]:
    """Return the JSON Schema specification for :class:`AuditReport`.

    Returns
    -------
    dict[str, Any]
        Pure-Python JSON Schema dictionary describing ``audit_report.json``.
    """
    nullable_number = {"type": ["number", "null"]}
    nullable_integer = {"type": ["integer", "null"]}
    nullable_string = {"type": ["string", "null"]}
    string_list = {"type": "array", "items": {"type": "string"}}

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": (
            f"https://github.com/Llydo1/eeg-leakguard/schemas/audit_report/{SCHEMA_VERSION}.json"
        ),
        "title": "eeg-leakguard AuditReport",
        "description": "Versioned JSON report emitted by eeg-leakguard biosignal ML audits.",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "package_version",
            "timestamp_utc",
            "input_fingerprints",
            "config",
            "status",
            "exit_code",
            "findings",
            "splits",
            "overlap",
            "calibration",
            "ood",
        ],
        "properties": {
            "schema_version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
            "package_version": {"type": "string", "minLength": 1},
            "timestamp_utc": {"type": "string", "format": "date-time"},
            "input_fingerprints": {
                "type": "array",
                "items": {"$ref": "#/$defs/InputFingerprint"},
            },
            "config": {"type": "object"},
            "status": {"$ref": "#/$defs/AuditStatus"},
            "exit_code": {"$ref": "#/$defs/ExitCode"},
            "findings": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
            "splits": {"anyOf": [{"$ref": "#/$defs/SplitAuditResult"}, {"type": "null"}]},
            "overlap": {"anyOf": [{"$ref": "#/$defs/OverlapAuditResult"}, {"type": "null"}]},
            "calibration": {
                "anyOf": [{"$ref": "#/$defs/CalibrationAuditResult"}, {"type": "null"}]
            },
            "ood": {"anyOf": [{"$ref": "#/$defs/OODAuditResult"}, {"type": "null"}]},
        },
        "$defs": {
            "Severity": {
                "type": "string",
                "enum": [s.value for s in Severity],
            },
            "AuditStatus": {
                "type": "string",
                "enum": [s.value for s in AuditStatus],
            },
            "ExitCode": {
                "type": "integer",
                "enum": [int(c) for c in ExitCode],
            },
            "Finding": {
                "type": "object",
                "additionalProperties": False,
                "required": ["code", "module", "severity", "category", "message", "details"],
                "properties": {
                    "code": {"type": "string", "minLength": 1},
                    "module": {"type": "string", "minLength": 1},
                    "severity": {"$ref": "#/$defs/Severity"},
                    "category": {
                        "type": "string",
                        "enum": sorted(_VALID_FINDING_CATEGORIES),
                    },
                    "message": {"type": "string"},
                    "details": {"type": "object"},
                },
            },
            "InputFingerprint": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "kind", "sha256", "shape", "dtype", "n_bytes", "metadata"],
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["array", "mapping", "file", "sequence"]},
                    "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                    "shape": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer", "minimum": 0}},
                            {"type": "null"},
                        ]
                    },
                    "dtype": nullable_string,
                    "n_bytes": {"type": ["integer", "null"], "minimum": 0},
                    "metadata": {"type": "object"},
                },
            },
            "SplitAuditResult": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "status",
                    "n_samples",
                    "split_counts",
                    "n_folds",
                    "subject_overlaps",
                    "session_overlaps",
                    "block_overlaps",
                    "temporal_gap_violations",
                    "min_temporal_gap_observed",
                    "per_fold_summary",
                    "single_class_splits",
                    "class_imbalance_warnings",
                    "findings",
                    "summary",
                ],
                "properties": {
                    "status": {"$ref": "#/$defs/AuditStatus"},
                    "n_samples": {"type": "integer", "minimum": 0},
                    "split_counts": {
                        "type": "object",
                        "additionalProperties": {"type": "integer", "minimum": 0},
                    },
                    "n_folds": nullable_integer,
                    "subject_overlaps": {"type": "object", "additionalProperties": string_list},
                    "session_overlaps": {"type": "object", "additionalProperties": string_list},
                    "block_overlaps": {"type": "object", "additionalProperties": string_list},
                    "temporal_gap_violations": {"type": "array", "items": {"type": "object"}},
                    "min_temporal_gap_observed": nullable_number,
                    "per_fold_summary": {"type": "array", "items": {"type": "object"}},
                    "single_class_splits": string_list,
                    "class_imbalance_warnings": {"type": "array", "items": {"type": "object"}},
                    "findings": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
                    "summary": {"type": "object"},
                },
            },
            "OverlapAuditResult": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "status",
                    "n_windows",
                    "cross_split_interval_overlaps",
                    "max_overlap_duration",
                    "overlap_pairs",
                    "guard_band",
                    "guard_band_violations",
                    "guard_band_violation_pairs",
                    "exact_duplicate_pairs",
                    "exact_duplicate_examples",
                    "near_duplicate_metric",
                    "near_duplicate_threshold",
                    "near_duplicate_pairs",
                    "max_cross_split_similarity",
                    "near_duplicate_examples",
                    "guard_band_curve",
                    "findings",
                    "summary",
                ],
                "properties": {
                    "status": {"$ref": "#/$defs/AuditStatus"},
                    "n_windows": {"type": "integer", "minimum": 0},
                    "cross_split_interval_overlaps": {"type": "integer", "minimum": 0},
                    "max_overlap_duration": {"type": "number", "minimum": 0.0},
                    "overlap_pairs": {"type": "array", "items": {"type": "object"}},
                    "guard_band": nullable_number,
                    "guard_band_violations": {"type": "integer", "minimum": 0},
                    "guard_band_violation_pairs": {"type": "array", "items": {"type": "object"}},
                    "exact_duplicate_pairs": {"type": "integer", "minimum": 0},
                    "exact_duplicate_examples": {"type": "array", "items": {"type": "object"}},
                    "near_duplicate_metric": nullable_string,
                    "near_duplicate_threshold": nullable_number,
                    "near_duplicate_pairs": {"type": "integer", "minimum": 0},
                    "max_cross_split_similarity": nullable_number,
                    "near_duplicate_examples": {"type": "array", "items": {"type": "object"}},
                    "guard_band_curve": {
                        "anyOf": [{"type": "array", "items": {"type": "object"}}, {"type": "null"}]
                    },
                    "findings": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
                    "summary": {"type": "object"},
                },
            },
            "TemperatureScalingResult": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "fit_split",
                    "temperature",
                    "val_nll_before",
                    "val_nll_after",
                    "test_ece_before",
                    "test_ece_after",
                    "test_subject_macro_ece_before",
                    "test_subject_macro_ece_after",
                    "test_nll_before",
                    "test_nll_after",
                    "test_brier_before",
                    "test_brier_after",
                    "converged",
                ],
                "properties": {
                    "fit_split": {"type": "string", "const": "val"},
                    "temperature": {"type": "number", "exclusiveMinimum": 0.0},
                    "val_nll_before": nullable_number,
                    "val_nll_after": nullable_number,
                    "test_ece_before": nullable_number,
                    "test_ece_after": nullable_number,
                    "test_subject_macro_ece_before": nullable_number,
                    "test_subject_macro_ece_after": nullable_number,
                    "test_nll_before": nullable_number,
                    "test_nll_after": nullable_number,
                    "test_brier_before": nullable_number,
                    "test_brier_after": nullable_number,
                    "test_subject_macro_nll_before": nullable_number,
                    "test_subject_macro_nll_after": nullable_number,
                    "test_subject_macro_brier_before": nullable_number,
                    "test_subject_macro_brier_after": nullable_number,
                    "test_subject_level_after": {"type": ["object", "null"]},
                    "converged": {"type": "boolean"},
                },
            },
            "CalibrationAuditResult": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "status",
                    "n_samples",
                    "n_classes",
                    "n_subjects",
                    "pooled_ece",
                    "subject_macro_ece",
                    "subject_ece_std",
                    "subject_ece_min",
                    "subject_ece_max",
                    "pooled_vs_macro_gap",
                    "brier_score",
                    "nll",
                    "n_bins",
                    "binning_strategy",
                    "reliability_bins",
                    "per_subject_ece",
                    "temperature_scaling",
                    "findings",
                    "summary",
                ],
                "properties": {
                    "status": {"$ref": "#/$defs/AuditStatus"},
                    "n_samples": {"type": "integer", "minimum": 0},
                    "n_classes": {"type": "integer", "minimum": 0},
                    "n_subjects": nullable_integer,
                    "pooled_ece": nullable_number,
                    "subject_macro_ece": nullable_number,
                    "subject_ece_std": nullable_number,
                    "subject_ece_min": nullable_number,
                    "subject_ece_max": nullable_number,
                    "pooled_vs_macro_gap": nullable_number,
                    "brier_score": nullable_number,
                    "nll": nullable_number,
                    "n_bins": {"type": "integer", "minimum": 1},
                    "binning_strategy": {"type": "string", "enum": ["uniform", "quantile"]},
                    "reliability_bins": {"type": "array", "items": {"type": "object"}},
                    "per_subject_ece": {
                        "type": "object",
                        "additionalProperties": {"type": "object"},
                    },
                    "temperature_scaling": {
                        "anyOf": [{"$ref": "#/$defs/TemperatureScalingResult"}, {"type": "null"}]
                    },
                    "subject_level_summary": {"type": ["object", "null"]},
                    "findings": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
                    "summary": {"type": "object"},
                },
            },
            "OODAuditResult": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "status",
                    "method",
                    "score_direction",
                    "fpr95_definition",
                    "fit_split",
                    "covariance_method",
                    "shrinkage_alpha",
                    "feature_dim",
                    "n_train",
                    "n_id_test",
                    "n_ood_test",
                    "auroc",
                    "auprc",
                    "fpr_at_95_tpr",
                    "threshold_at_95_tpr",
                    "id_score_stats",
                    "ood_score_stats",
                    "findings",
                    "summary",
                ],
                "properties": {
                    "status": {"$ref": "#/$defs/AuditStatus"},
                    "method": {"type": "string", "enum": ["msp", "mahalanobis", "knn"]},
                    "score_direction": {"type": "string", "const": "higher_is_ood"},
                    "fpr95_definition": {"type": "string", "const": "fpr_ood_at_95_tpr_id"},
                    "fit_split": {"type": "string", "const": "train"},
                    "covariance_method": nullable_string,
                    "shrinkage_alpha": nullable_number,
                    "feature_dim": nullable_integer,
                    "n_train": {"type": "integer", "minimum": 0},
                    "n_id_test": {"type": "integer", "minimum": 0},
                    "n_ood_test": {"type": "integer", "minimum": 0},
                    "auroc": nullable_number,
                    "auprc": nullable_number,
                    "fpr_at_95_tpr": nullable_number,
                    "threshold_at_95_tpr": nullable_number,
                    "id_score_stats": {
                        "type": "object",
                        "additionalProperties": nullable_number,
                    },
                    "ood_score_stats": {
                        "type": "object",
                        "additionalProperties": nullable_number,
                    },
                    "findings": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
                    "summary": {"type": "object"},
                },
            },
        },
    }


__all__ = [
    "SCHEMA_VERSION",
    "PACKAGE_VERSION",
    "ExitCode",
    "Severity",
    "AuditStatus",
    "Finding",
    "InputFingerprint",
    "SplitAuditResult",
    "OverlapAuditResult",
    "TemperatureScalingResult",
    "CalibrationAuditResult",
    "OODAuditResult",
    "AuditReport",
    "utc_now_iso",
    "sanitize_for_json",
    "fingerprint_array",
    "fingerprint_mapping",
    "fingerprint_file",
    "get_audit_report_json_schema",
]
