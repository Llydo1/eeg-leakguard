"""Split integrity auditing for subject/session/block and temporal-gap leakage.

This module detects cross-split group contamination (subjects, sessions,
recording blocks) and temporal-proximity violations across train/val/test
partitions and cross-validation folds.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from eeg_leakguard.schema import AuditStatus, Finding, Severity, SplitAuditResult

_STANDARD_SPLIT_PRIORITY: dict[str, int] = {
    "train": 0,
    "val": 1,
    "validation": 2,
    "dev": 3,
    "test": 4,
}

_MAX_TEMPORAL_VIOLATION_EXAMPLES: int = 100
_MAX_CV_INDEX_OVERLAP_EXAMPLES: int = 100
_TEMPORAL_GAP_TOL: float = 1e-12


def _gap_meets_threshold(gap: float, threshold: float, t_a: float, t_b: float) -> bool:
    """Return True if ``gap`` meets ``threshold`` with relative FP tolerance.

    Applies ``tol = 1e-12 * max(threshold, |t_a|, |t_b|)`` only when ``gap > 0.0``
    so exact ties (``gap == 0.0``) remain flagged even for subnormal thresholds.
    """
    if gap >= threshold:
        return True
    if gap <= 0.0:
        return False
    tol = _TEMPORAL_GAP_TOL * max(threshold, abs(t_a), abs(t_b))
    return gap + tol >= threshold


def _split_sort_key(split_name: str) -> tuple[int, str]:
    """Return a deterministic canonical sort key for split names."""
    return (_STANDARD_SPLIT_PRIORITY.get(split_name, 5), split_name)


def _validate_positive_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite strictly positive float (not bool)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite float, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.") from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {value!r}.")
    return fval


def _validate_non_negative_optional_float(value: Any, *, name: str) -> float | None:
    """Validate an optional finite non-negative float (not bool)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative finite float or None, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric or None, got {value!r}.") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}.")
    return fval


def _validate_1d_categorical(
    arr: ArrayLike,
    *,
    name: str,
    expected_len: int | None = None,
) -> list[str]:
    """Validate a 1D non-empty categorical identifier array and normalize to strings."""
    np_arr = np.asarray(arr)
    if np_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {np_arr.ndim}D.")
    if np_arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if expected_len is not None and np_arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} length ({np_arr.shape[0]}) does not match expected length ({expected_len})."
        )
    if np_arr.dtype.kind == "c":
        raise ValueError(f"{name} cannot contain complex values.")
    if np_arr.dtype.kind == "f" and not np.all(np.isfinite(np_arr)):
        raise ValueError(f"{name} must not contain NaN or Inf values.")
    if np_arr.dtype.kind == "O":
        items = np_arr.tolist()
        out: list[str] = []
        for item in items:
            if item is None:
                raise ValueError(f"{name} must not contain None values.")
            if isinstance(item, (float, np.floating)) and not math.isfinite(float(item)):
                raise ValueError(f"{name} must not contain NaN or Inf values.")
            out.append(str(item))
        return out
    return [str(x) for x in np_arr.tolist()]


def _validate_1d_finite_float(
    arr: ArrayLike,
    *,
    name: str,
    expected_len: int | None = None,
) -> np.ndarray:
    """Validate a 1D non-empty finite real numeric array and return ``float64``."""
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {raw.ndim}D.")
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if expected_len is not None and raw.shape[0] != expected_len:
        raise ValueError(
            f"{name} length ({raw.shape[0]}) does not match expected length ({expected_len})."
        )
    if raw.dtype.kind in ("b", "c"):
        raise ValueError(f"{name} must be a real numeric array, got dtype {raw.dtype}.")
    if raw.dtype.kind == "O":
        for item in raw.tolist():
            if item is None or isinstance(item, (bool, np.bool_)):
                raise ValueError(f"{name} must contain only finite real numbers.")
    try:
        out = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float64.") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _build_scoped_entities(
    *,
    n_samples: int,
    subjects: list[str] | None,
    sessions: list[str] | None,
    blocks: list[str] | None,
) -> tuple[
    list[tuple[str, ...]] | None,
    list[tuple[str, ...]] | None,
    list[tuple[str, ...]] | None,
]:
    """Construct BIDS-safe hierarchical tuple keys for subjects, sessions, and blocks.

    Internally using tuple keys prevents delimiter collisions even if raw
    identifiers contain ``"/"`` characters, while serialization formats tuples
    with ``"/"`` (e.g., ``"sub-01/ses-01"``).
    """
    subj_keys: list[tuple[str, ...]] | None = None
    ses_keys: list[tuple[str, ...]] | None = None
    blk_keys: list[tuple[str, ...]] | None = None

    if subjects is not None:
        subj_keys = [(s,) for s in subjects]

    if sessions is not None:
        if subjects is not None:
            ses_keys = [(subjects[i], sessions[i]) for i in range(n_samples)]
        else:
            ses_keys = [(sessions[i],) for i in range(n_samples)]

    if blocks is not None:
        if subjects is not None and sessions is not None:
            blk_keys = [(subjects[i], sessions[i], blocks[i]) for i in range(n_samples)]
        elif subjects is not None:
            blk_keys = [(subjects[i], blocks[i]) for i in range(n_samples)]
        elif sessions is not None:
            blk_keys = [(sessions[i], blocks[i]) for i in range(n_samples)]
        else:
            blk_keys = [(blocks[i],) for i in range(n_samples)]

    return subj_keys, ses_keys, blk_keys


def _format_entity_key(key: tuple[str, ...]) -> str:
    """Format a scoped entity tuple as a readable BIDS-style slash-delimited string."""
    return "/".join(key)


def _build_temporal_groups(
    *,
    n_samples: int,
    temporal_group_keys: list[str] | None,
    subjects: list[str] | None,
    sessions: list[str] | None,
    blocks: list[str] | None,
) -> list[tuple[str, ...]]:
    """Build per-sample temporal grouping keys for temporal-gap auditing."""
    if temporal_group_keys is not None:
        return [(k,) for k in temporal_group_keys]

    parts = [arr for arr in (subjects, sessions, blocks) if arr is not None]
    if not parts:
        return [("__global__",)] * n_samples

    return [tuple(part[i] for part in parts) for i in range(n_samples)]


def _check_temporal_gaps(
    timestamps: np.ndarray,
    split_labels: Sequence[str],
    temporal_groups: Sequence[tuple[str, ...]],
    *,
    orig_indices: Sequence[int],
    min_temporal_gap: float | None,
    max_examples: int = _MAX_TEMPORAL_VIOLATION_EXAMPLES,
    fold: int | None = None,
) -> tuple[float | None, int, list[dict[str, Any]]]:
    """Compute exact minimum cross-split temporal gap and violations in O(N log N + V).

    Within each temporal group, sorting samples by timestamp guarantees:
    1. The exact minimum ``|t_i - t_j|`` across cross-split pairs is achieved
       by an adjacent cross-split pair in sorted order.
    2. All violations ``|t_i - t_j| < min_temporal_gap`` are counted exactly in
       O(N log N) via a sliding window with per-split active counts, while
       retained example dicts are capped at ``max_examples``.
    """
    grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for pos, grp in enumerate(temporal_groups):
        grouped[grp].append(pos)

    min_gap_observed: float | None = None
    total_violations = 0
    examples: list[dict[str, Any]] = []
    check_threshold = min_temporal_gap is not None and min_temporal_gap > 0.0
    threshold = float(min_temporal_gap) if check_threshold else 0.0

    for grp in sorted(grouped.keys()):
        positions = grouped[grp]
        if len(positions) < 2:
            continue

        # Sort by (timestamp, original_index, position) for strict determinism
        positions.sort(key=lambda pos: (float(timestamps[pos]), int(orig_indices[pos]), pos))
        grp_label = _format_entity_key(grp)

        # 1. Exact minimum cross-split temporal gap via adjacent cross-split pairs
        for idx in range(len(positions) - 1):
            p0 = positions[idx]
            p1 = positions[idx + 1]
            if split_labels[p0] != split_labels[p1]:
                gap = float(timestamps[p1] - timestamps[p0])
                if gap == 0.0:
                    gap = 0.0
                if min_gap_observed is None or gap < min_gap_observed:
                    min_gap_observed = gap

        # 2. Exact temporal-gap violation count & capped examples via sliding window
        if not check_threshold:
            continue

        left = 0
        window_split_counts: Counter[str] = Counter()
        for right, pos_r in enumerate(positions):
            t_r = float(timestamps[pos_r])
            sp_r = split_labels[pos_r]

            while left < right:
                t_l = float(timestamps[positions[left]])
                if not _gap_meets_threshold(t_r - t_l, threshold, t_l, t_r):
                    break
                sp_l = split_labels[positions[left]]
                window_split_counts[sp_l] -= 1
                if window_split_counts[sp_l] == 0:
                    del window_split_counts[sp_l]
                left += 1

            window_size = right - left
            n_cross_split = window_size - window_split_counts.get(sp_r, 0)
            if n_cross_split > 0:
                total_violations += n_cross_split
                if len(examples) < max_examples:
                    for u in range(left, right):
                        pos_u = positions[u]
                        sp_u = split_labels[pos_u]
                        if sp_u == sp_r:
                            continue
                        t_u = float(timestamps[pos_u])
                        gap_val = float(t_r - t_u)
                        if gap_val == 0.0:
                            gap_val = 0.0
                        record: dict[str, Any] = {
                            "index_a": int(orig_indices[pos_u]),
                            "index_b": int(orig_indices[pos_r]),
                            "split_a": sp_u,
                            "split_b": sp_r,
                            "timestamp_a": t_u,
                            "timestamp_b": t_r,
                            "gap": gap_val,
                            "group": grp_label,
                        }
                        if fold is not None:
                            record["fold"] = fold
                        examples.append(record)
                        if len(examples) >= max_examples:
                            break

            window_split_counts[sp_r] += 1

    return min_gap_observed, total_violations, examples


def _check_class_structure(
    partition_name: str,
    partition_labels: Sequence[str],
    *,
    imbalance_ratio_threshold: float,
    fold: int | None = None,
) -> tuple[bool, dict[str, Any] | None, list[Finding]]:
    """Diagnose single-class partitions and severe class imbalance."""
    counts = Counter(partition_labels)
    n_classes = len(counts)
    findings: list[Finding] = []

    if n_classes < 2:
        present = sorted(counts.keys())
        details: dict[str, Any] = {
            "split": partition_name,
            "n_samples": len(partition_labels),
            "classes_present": present,
        }
        if fold is not None:
            details["fold"] = fold
        findings.append(
            Finding(
                code="SPLIT_SINGLE_CLASS",
                module="splits",
                severity=Severity.WARNING,
                category="quality",
                message=(
                    f"Split {partition_name!r} contains only {n_classes} distinct class "
                    f"({present}); classification metrics may be undefined."
                ),
                details=details,
            )
        )
        return True, None, findings

    ordered_counts = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    maj_cls, maj_count = ordered_counts[0]
    min_cls, min_count = min(counts.items(), key=lambda kv: (kv[1], kv[0]))
    ratio = float(maj_count) / float(min_count)

    if ratio > imbalance_ratio_threshold:
        warning_record: dict[str, Any] = {
            "split": partition_name,
            "imbalance_ratio": ratio,
            "threshold": float(imbalance_ratio_threshold),
            "majority_class": maj_cls,
            "majority_count": int(maj_count),
            "minority_class": min_cls,
            "minority_count": int(min_count),
            "class_counts": {k: int(v) for k, v in sorted(counts.items())},
        }
        if fold is not None:
            warning_record["fold"] = fold
        findings.append(
            Finding(
                code="SPLIT_CLASS_IMBALANCE",
                module="splits",
                severity=Severity.WARNING,
                category="quality",
                message=(
                    f"Split {partition_name!r} has class imbalance ratio {ratio:.2f} "
                    f"({maj_cls!r}: {maj_count} vs {min_cls!r}: {min_count}), "
                    f"exceeding threshold {imbalance_ratio_threshold:.2f}."
                ),
                details=dict(warning_record),
            )
        )
        return False, warning_record, findings

    return False, None, findings


def _resolve_module_status(findings: Sequence[Finding]) -> AuditStatus:
    """Resolve module-level AuditStatus from its findings."""
    if any(f.severity == Severity.ERROR for f in findings):
        return AuditStatus.FAIL
    if any(f.severity == Severity.WARNING for f in findings):
        return AuditStatus.WARN
    return AuditStatus.PASS


def _make_overlap_finding(
    *,
    entity_kind: str,
    pair_key: str,
    split_a: str,
    split_b: str,
    overlaps: list[str],
    require_disjoint: bool,
    fold: int | None = None,
) -> Finding:
    """Build a structured leakage ERROR or WARNING finding for entity overlap."""
    kind_upper = entity_kind.upper()
    code = (
        f"SPLIT_{kind_upper}_LEAKAGE"
        if require_disjoint
        else f"SPLIT_{kind_upper}_OVERLAP_ALLOWED"
    )
    severity = Severity.ERROR if require_disjoint else Severity.WARNING
    plural_key = f"{entity_kind}s"
    prefix = f"Fold {fold}: " if fold is not None else ""
    if require_disjoint:
        message = (
            f"{prefix}{entity_kind.capitalize()}(s) {overlaps} appear in both "
            f"{split_a!r} and {split_b!r}."
        )
    else:
        message = (
            f"{prefix}{entity_kind.capitalize()}(s) {overlaps} appear in both "
            f"{split_a!r} and {split_b!r} (allowed by require_{entity_kind}_disjoint=False)."
        )
    details: dict[str, Any] = {
        "pair": pair_key,
        "split_a": split_a,
        "split_b": split_b,
        plural_key: overlaps,
        "n_overlaps": len(overlaps),
        "require_disjoint": bool(require_disjoint),
    }
    if fold is not None:
        details["fold"] = fold
    return Finding(
        code=code,
        module="splits",
        severity=severity,
        category="leakage",
        message=message,
        details=details,
    )


def _validate_causal_split_order(causal_split_order: Sequence[str]) -> tuple[str, ...]:
    """Validate a non-empty sequence of unique split names defining causal order."""
    if isinstance(causal_split_order, (str, bytes)) or not isinstance(
        causal_split_order, Sequence
    ):
        raise ValueError(
            "causal_split_order must be a non-empty sequence of unique split names."
        )
    cleaned = [str(item) for item in causal_split_order]
    if len(cleaned) < 2:
        raise ValueError("causal_split_order must contain at least 2 distinct split names.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("causal_split_order must not contain duplicate split names.")
    return tuple(cleaned)


def _check_causal_order(
    timestamps: np.ndarray,
    split_labels: Sequence[str],
    temporal_groups: Sequence[tuple[str, ...]],
    *,
    causal_split_order: Sequence[str],
    min_gap: float,
    max_examples: int = _MAX_TEMPORAL_VIOLATION_EXAMPLES,
) -> tuple[int, list[dict[str, Any]]]:
    """Check that later splits in ``causal_split_order`` do not precede earlier splits.

    Within each temporal group, for any split pair ``(earlier, later)`` with
    ``rank(earlier) < rank(later)``, flags violations where
    ``t_later - t_earlier < min_gap`` beyond the relative floating-point tolerance
    ``1e-12 * max(min_gap, |t_earlier|, |t_later|)`` (applied only when
    ``t_later - t_earlier > 0.0`` so exact ties are preserved).
    """
    rank_map = {name: idx for idx, name in enumerate(causal_split_order)}
    grouped: dict[tuple[str, ...], dict[str, list[tuple[float, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pos, (grp, sp) in enumerate(zip(temporal_groups, split_labels, strict=True)):
        if sp in rank_map:
            grouped[grp][sp].append((float(timestamps[pos]), pos))

    n_violations = 0
    examples: list[dict[str, Any]] = []
    req_gap = float(min_gap)

    for grp in sorted(grouped.keys()):
        by_split = grouped[grp]
        present = sorted(by_split.keys(), key=lambda s: rank_map[s])
        if len(present) < 2:
            continue
        grp_label = _format_entity_key(grp)
        for i in range(len(present)):
            sp_earlier = present[i]
            earlier_pts = by_split[sp_earlier]
            max_t_earlier, pos_max_e = max(earlier_pts, key=lambda x: (x[0], -x[1]))
            for j in range(i + 1, len(present)):
                sp_later = present[j]
                later_pts = by_split[sp_later]
                min_t_later, pos_min_l = min(later_pts, key=lambda x: (x[0], x[1]))
                delta = min_t_later - max_t_earlier
                if not _gap_meets_threshold(delta, req_gap, max_t_earlier, min_t_later):
                    n_violations += 1
                    if len(examples) < max_examples:
                        examples.append(
                            {
                                "group": grp_label,
                                "earlier_split": sp_earlier,
                                "later_split": sp_later,
                                "max_earlier_timestamp": float(max_t_earlier),
                                "min_later_timestamp": float(min_t_later),
                                "gap": float(delta),
                                "required_gap": req_gap,
                                "earlier_index": int(pos_max_e),
                                "later_index": int(pos_min_l),
                            }
                        )

    return n_violations, examples


def audit_splits(
    splits: ArrayLike,
    *,
    subjects: ArrayLike | None = None,
    sessions: ArrayLike | None = None,
    blocks: ArrayLike | None = None,
    timestamps: ArrayLike | None = None,
    labels: ArrayLike | None = None,
    min_temporal_gap: float | None = None,
    temporal_group_keys: ArrayLike | None = None,
    imbalance_ratio_threshold: float = 10.0,
    require_subject_disjoint: bool = True,
    require_session_disjoint: bool = True,
    require_block_disjoint: bool = True,
    require_causal_order: bool = False,
    causal_split_order: Sequence[str] = ("train", "val", "test"),
) -> SplitAuditResult:
    """Audit a flat sample-level split assignment for group and temporal leakage.

    Parameters
    ----------
    splits : ArrayLike
        1D array of split labels of shape ``(N,)`` (e.g., ``"train"``, ``"val"``,
        ``"test"``).
    subjects : ArrayLike | None, optional
        1D array of subject identifiers of shape ``(N,)``.
    sessions : ArrayLike | None, optional
        1D array of session identifiers of shape ``(N,)``. When ``subjects`` is
        also provided, session uniqueness is scoped by ``(subject, session)`` to
        prevent false collisions across BIDS-style ``ses-01`` labels.
    blocks : ArrayLike | None, optional
        1D array of block/recording/run identifiers of shape ``(N,)``. Scoped by
        ``(subject, session, block)`` whenever parent identifiers are provided.
    timestamps : ArrayLike | None, optional
        1D finite numeric array of epoch onset/reference timestamps of shape
        ``(N,)`` (in seconds or sample indices).
    labels : ArrayLike | None, optional
        1D array of class labels of shape ``(N,)`` for single-class and
        class-imbalance diagnostics.
    min_temporal_gap : float | None, optional
        Minimum required separation ``|t_i - t_j| >= min_temporal_gap`` between
        samples in different splits belonging to the same temporal group.
    temporal_group_keys : ArrayLike | None, optional
        Optional explicit 1D recording-group key per sample for temporal-gap
        checks. Defaults to the composite of provided ``(subjects, sessions,
        blocks)`` identifiers, or a single global recording if none are given.
    imbalance_ratio_threshold : float, default=10.0
        Ratio ``max_class_count / min_class_count`` above which a class-imbalance
        warning is emitted for a split.
    require_subject_disjoint : bool, default=True
        If ``True``, cross-split subject overlap emits a ``leakage`` ``ERROR``
        finding; if ``False`` (explicit within-subject protocol), emits a
        ``WARNING``.
    require_session_disjoint : bool, default=True
        If ``True``, cross-split session overlap emits a ``leakage`` ``ERROR``.
    require_block_disjoint : bool, default=True
        If ``True``, cross-split block overlap emits a ``leakage`` ``ERROR``.
    require_causal_order : bool, default=False
        If ``True`` and ``timestamps`` is provided, verify that within each
        temporal group every later split in ``causal_split_order`` starts at
        least ``min_temporal_gap or 0.0`` after every earlier split ends.
    causal_split_order : Sequence[str], default=("train", "val", "test")
        Ordered split names enforced when ``require_causal_order=True``.

    Returns
    -------
    SplitAuditResult
        Structured split integrity audit result.
    """
    imbalance_threshold = _validate_positive_float(
        imbalance_ratio_threshold, name="imbalance_ratio_threshold"
    )
    min_gap_val = _validate_non_negative_optional_float(
        min_temporal_gap, name="min_temporal_gap"
    )
    causal_order_tuple = _validate_causal_split_order(causal_split_order)

    split_list = _validate_1d_categorical(splits, name="splits")
    n_samples = len(split_list)

    subject_list = (
        None
        if subjects is None
        else _validate_1d_categorical(subjects, name="subjects", expected_len=n_samples)
    )
    session_list = (
        None
        if sessions is None
        else _validate_1d_categorical(sessions, name="sessions", expected_len=n_samples)
    )
    block_list = (
        None
        if blocks is None
        else _validate_1d_categorical(blocks, name="blocks", expected_len=n_samples)
    )
    label_list = (
        None
        if labels is None
        else _validate_1d_categorical(labels, name="labels", expected_len=n_samples)
    )
    temp_key_list = (
        None
        if temporal_group_keys is None
        else _validate_1d_categorical(
            temporal_group_keys, name="temporal_group_keys", expected_len=n_samples
        )
    )
    ts_arr = (
        None
        if timestamps is None
        else _validate_1d_finite_float(timestamps, name="timestamps", expected_len=n_samples)
    )

    split_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sp in enumerate(split_list):
        split_indices[sp].append(idx)

    ordered_splits = sorted(split_indices.keys(), key=_split_sort_key)
    split_counts = {sp: len(split_indices[sp]) for sp in ordered_splits}

    findings: list[Finding] = []
    if len(ordered_splits) < 2:
        findings.append(
            Finding(
                code="SPLIT_SINGLE_PARTITION",
                module="splits",
                severity=Severity.INFO,
                category="info",
                message=(
                    f"Only a single split ({ordered_splits[0]!r}) is present; "
                    "no cross-split pairs exist to audit."
                ),
                details={"splits": ordered_splits, "n_samples": n_samples},
            )
        )

    # Hierarchical BIDS-safe entity overlap checks
    subj_keys, ses_keys, blk_keys = _build_scoped_entities(
        n_samples=n_samples,
        subjects=subject_list,
        sessions=session_list,
        blocks=block_list,
    )

    subject_overlaps: dict[str, list[str]] = {}
    session_overlaps: dict[str, list[str]] = {}
    block_overlaps: dict[str, list[str]] = {}

    entity_specs: list[
        tuple[str, list[tuple[str, ...]] | None, dict[str, list[str]], bool]
    ] = [
        ("subject", subj_keys, subject_overlaps, bool(require_subject_disjoint)),
        ("session", ses_keys, session_overlaps, bool(require_session_disjoint)),
        ("block", blk_keys, block_overlaps, bool(require_block_disjoint)),
    ]

    for entity_kind, keys, target_dict, require_disjoint in entity_specs:
        if keys is None or len(ordered_splits) < 2:
            continue
        per_split_sets: dict[str, set[tuple[str, ...]]] = {
            sp: {keys[i] for i in split_indices[sp]} for sp in ordered_splits
        }
        for i in range(len(ordered_splits)):
            sp_a = ordered_splits[i]
            set_a = per_split_sets[sp_a]
            for j in range(i + 1, len(ordered_splits)):
                sp_b = ordered_splits[j]
                shared = set_a & per_split_sets[sp_b]
                if shared:
                    pair_key = f"{sp_a}__{sp_b}"
                    formatted = sorted(_format_entity_key(k) for k in shared)
                    target_dict[pair_key] = formatted
                    findings.append(
                        _make_overlap_finding(
                            entity_kind=entity_kind,
                            pair_key=pair_key,
                            split_a=sp_a,
                            split_b=sp_b,
                            overlaps=formatted,
                            require_disjoint=require_disjoint,
                        )
                    )

    # Temporal-gap and optional causal-order checks
    min_temporal_gap_observed: float | None = None
    total_temporal_violations = 0
    temporal_gap_violations: list[dict[str, Any]] = []
    total_causal_violations = 0

    if ts_arr is not None:
        if len(ordered_splits) >= 2:
            temp_groups = _build_temporal_groups(
                n_samples=n_samples,
                temporal_group_keys=temp_key_list,
                subjects=subject_list,
                sessions=session_list,
                blocks=block_list,
            )
            (
                min_temporal_gap_observed,
                total_temporal_violations,
                temporal_gap_violations,
            ) = _check_temporal_gaps(
                ts_arr,
                split_list,
                temp_groups,
                orig_indices=range(n_samples),
                min_temporal_gap=min_gap_val,
            )
            if total_temporal_violations > 0:
                findings.append(
                    Finding(
                        code="SPLIT_TEMPORAL_GAP_VIOLATION",
                        module="splits",
                        severity=Severity.ERROR,
                        category="leakage",
                        message=(
                            f"Detected {total_temporal_violations} cross-split temporal-gap "
                            f"violation(s) below min_temporal_gap={min_gap_val} "
                            f"(min observed gap={min_temporal_gap_observed})."
                        ),
                        details={
                            "min_temporal_gap": min_gap_val,
                            "min_temporal_gap_observed": min_temporal_gap_observed,
                            "n_violations": total_temporal_violations,
                        },
                    )
                )
            if require_causal_order:
                total_causal_violations, causal_examples = _check_causal_order(
                    ts_arr,
                    split_list,
                    temp_groups,
                    causal_split_order=causal_order_tuple,
                    min_gap=0.0 if min_gap_val is None else min_gap_val,
                )
                if total_causal_violations > 0:
                    findings.append(
                        Finding(
                            code="SPLIT_CAUSAL_ORDER_VIOLATION",
                            module="splits",
                            severity=Severity.ERROR,
                            category="leakage",
                            message=(
                                f"Detected {total_causal_violations} causal-order violation(s) "
                                f"against order {list(causal_order_tuple)}."
                            ),
                            details={
                                "causal_split_order": list(causal_order_tuple),
                                "min_temporal_gap": 0.0 if min_gap_val is None else min_gap_val,
                                "n_violations": total_causal_violations,
                                "examples": causal_examples,
                            },
                        )
                    )
    else:
        if min_gap_val is not None:
            findings.append(
                Finding(
                    code="SPLIT_TEMPORAL_GAP_SKIPPED",
                    module="splits",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        "min_temporal_gap was specified without timestamps; "
                        "temporal-gap leakage check was skipped."
                    ),
                    details={"min_temporal_gap": min_gap_val},
                )
            )
        if require_causal_order:
            findings.append(
                Finding(
                    code="SPLIT_CAUSAL_ORDER_SKIPPED",
                    module="splits",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        "require_causal_order was specified without timestamps; "
                        "causal-order check was skipped."
                    ),
                    details={"causal_split_order": list(causal_order_tuple)},
                )
            )

    # Class-structure diagnostics
    single_class_splits: list[str] = []
    class_imbalance_warnings: list[dict[str, Any]] = []

    if label_list is not None:
        for sp in ordered_splits:
            sp_labels = [label_list[i] for i in split_indices[sp]]
            is_single, imb_rec, cls_findings = _check_class_structure(
                sp, sp_labels, imbalance_ratio_threshold=imbalance_threshold
            )
            if is_single:
                single_class_splits.append(sp)
            if imb_rec is not None:
                class_imbalance_warnings.append(imb_rec)
            findings.extend(cls_findings)

    status = _resolve_module_status(findings)
    leakage_detected = any(
        f.category == "leakage" and f.severity == Severity.ERROR for f in findings
    )
    any_overlap_detected = bool(
        subject_overlaps
        or session_overlaps
        or block_overlaps
        or total_temporal_violations > 0
        or total_causal_violations > 0
    )

    summary: dict[str, Any] = {
        "leakage_detected": leakage_detected,
        "any_leakage_detected": leakage_detected,
        "any_overlap_detected": any_overlap_detected,
        "n_splits": len(ordered_splits),
        "total_subject_overlap_pairs": len(subject_overlaps),
        "total_session_overlap_pairs": len(session_overlaps),
        "total_block_overlap_pairs": len(block_overlaps),
        "total_temporal_gap_violations": int(total_temporal_violations),
        "total_causal_order_violations": int(total_causal_violations),
        "temporal_gap_violations_truncated": bool(
            total_temporal_violations > len(temporal_gap_violations)
        ),
        "n_single_class_splits": len(single_class_splits),
        "n_class_imbalance_warnings": len(class_imbalance_warnings),
    }

    return SplitAuditResult(
        status=status,
        n_samples=n_samples,
        split_counts=split_counts,
        n_folds=None,
        subject_overlaps=subject_overlaps,
        session_overlaps=session_overlaps,
        block_overlaps=block_overlaps,
        temporal_gap_violations=temporal_gap_violations,
        min_temporal_gap_observed=min_temporal_gap_observed,
        per_fold_summary=[],
        single_class_splits=single_class_splits,
        class_imbalance_warnings=class_imbalance_warnings,
        findings=findings,
        summary=summary,
    )


def _validate_fold_indices(indices: ArrayLike, *, fold_idx: int, role: str) -> np.ndarray:
    """Validate a single fold's train or val 1D integer index array."""
    raw = np.asarray(indices)
    if raw.ndim != 1:
        raise ValueError(
            f"Fold {fold_idx} {role} indices must be a 1D array, got {raw.ndim}D."
        )
    if raw.size == 0:
        raise ValueError(f"Fold {fold_idx} {role} indices must not be empty.")
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"Fold {fold_idx} {role} indices must be integer indices, got dtype {raw.dtype}."
        )
    idx_arr = raw.astype(np.int64, copy=False)
    if np.any(idx_arr < 0):
        raise ValueError(
            f"Fold {fold_idx} {role} indices contain negative index {int(np.min(idx_arr))}."
        )
    return idx_arr


def audit_cv_splits(
    folds: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    n_samples: int | None = None,
    subjects: ArrayLike | None = None,
    sessions: ArrayLike | None = None,
    blocks: ArrayLike | None = None,
    timestamps: ArrayLike | None = None,
    labels: ArrayLike | None = None,
    min_temporal_gap: float | None = None,
    temporal_group_keys: ArrayLike | None = None,
    imbalance_ratio_threshold: float = 10.0,
    require_subject_disjoint: bool = True,
    require_session_disjoint: bool = True,
    require_block_disjoint: bool = True,
) -> SplitAuditResult:
    """Audit cross-validation folds for index, group, and temporal leakage.

    Checks each ``(train_indices, val_indices)`` fold for direct index overlap,
    subject/session/block overlap, temporal-gap violations, single-class folds,
    and severe class imbalance.

    Parameters
    ----------
    folds : Sequence[tuple[ArrayLike, ArrayLike]]
        Sequence of ``k`` tuples ``(train_idx, val_idx)`` containing integer
        sample indices into ``[0, N)``.
    n_samples : int | None, optional
        Total sample count ``N``. Inferred from metadata arrays if omitted.
    subjects : ArrayLike | None, optional
        1D array of subject identifiers of shape ``(N,)``.
    sessions : ArrayLike | None, optional
        1D array of session identifiers of shape ``(N,)``.
    blocks : ArrayLike | None, optional
        1D array of block/recording identifiers of shape ``(N,)``.
    timestamps : ArrayLike | None, optional
        1D numeric array of timestamps of shape ``(N,)``.
    labels : ArrayLike | None, optional
        1D array of class labels of shape ``(N,)``.
    min_temporal_gap : float | None, optional
        Minimum required cross-split temporal separation within each recording group.
    temporal_group_keys : ArrayLike | None, optional
        Optional explicit 1D recording-group key per sample.
    imbalance_ratio_threshold : float, default=10.0
        Majority-to-minority class ratio threshold for imbalance warnings.
    require_subject_disjoint : bool, default=True
        Treat cross-split subject overlap as a leakage ``ERROR`` when ``True``.
    require_session_disjoint : bool, default=True
        Treat cross-split session overlap as a leakage ``ERROR`` when ``True``.
    require_block_disjoint : bool, default=True
        Treat cross-split block overlap as a leakage ``ERROR`` when ``True``.

    Returns
    -------
    SplitAuditResult
        Aggregated cross-validation split audit result with ``n_folds`` and
        ``per_fold_summary`` populated.
    """
    imbalance_threshold = _validate_positive_float(
        imbalance_ratio_threshold, name="imbalance_ratio_threshold"
    )
    min_gap_val = _validate_non_negative_optional_float(
        min_temporal_gap, name="min_temporal_gap"
    )

    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence):
        raise ValueError("folds must be a non-empty sequence of (train_idx, val_idx) pairs.")
    if len(folds) == 0:
        raise ValueError("folds must not be empty.")

    validated_folds: list[tuple[np.ndarray, np.ndarray]] = []
    max_seen_idx = -1
    for k, fold_item in enumerate(folds):
        if (
            isinstance(fold_item, (str, bytes))
            or not isinstance(fold_item, Sequence)
            or len(fold_item) != 2
        ):
            raise ValueError(
                f"Fold {k} must be a 2-tuple (train_idx, val_idx), got {type(fold_item).__name__}."
            )
        train_idx = _validate_fold_indices(fold_item[0], fold_idx=k, role="train")
        val_idx = _validate_fold_indices(fold_item[1], fold_idx=k, role="val")
        validated_folds.append((train_idx, val_idx))
        max_seen_idx = max(max_seen_idx, int(np.max(train_idx)), int(np.max(val_idx)))

    if n_samples is not None:
        if isinstance(n_samples, (bool, np.bool_)) or not isinstance(
            n_samples, (int, np.integer)
        ):
            raise ValueError(
                f"n_samples must be a positive integer, got {type(n_samples).__name__}."
            )
        resolved_n = int(n_samples)
        if resolved_n <= 0:
            raise ValueError(f"n_samples must be positive, got {resolved_n}.")
    else:
        resolved_n = None

    # Validate metadata arrays and determine/verify N
    subject_list = (
        None
        if subjects is None
        else _validate_1d_categorical(subjects, name="subjects", expected_len=resolved_n)
    )
    if resolved_n is None and subject_list is not None:
        resolved_n = len(subject_list)

    session_list = (
        None
        if sessions is None
        else _validate_1d_categorical(sessions, name="sessions", expected_len=resolved_n)
    )
    if resolved_n is None and session_list is not None:
        resolved_n = len(session_list)

    block_list = (
        None
        if blocks is None
        else _validate_1d_categorical(blocks, name="blocks", expected_len=resolved_n)
    )
    if resolved_n is None and block_list is not None:
        resolved_n = len(block_list)

    label_list = (
        None
        if labels is None
        else _validate_1d_categorical(labels, name="labels", expected_len=resolved_n)
    )
    if resolved_n is None and label_list is not None:
        resolved_n = len(label_list)

    temp_key_list = (
        None
        if temporal_group_keys is None
        else _validate_1d_categorical(
            temporal_group_keys, name="temporal_group_keys", expected_len=resolved_n
        )
    )
    if resolved_n is None and temp_key_list is not None:
        resolved_n = len(temp_key_list)

    ts_arr = (
        None
        if timestamps is None
        else _validate_1d_finite_float(timestamps, name="timestamps", expected_len=resolved_n)
    )
    if resolved_n is None and ts_arr is not None:
        resolved_n = int(ts_arr.shape[0])

    if resolved_n is None:
        resolved_n = max_seen_idx + 1

    # Verify all fold indices lie in [0, resolved_n)
    for k, (train_idx, val_idx) in enumerate(validated_folds):
        max_tr = int(np.max(train_idx))
        if max_tr >= resolved_n:
            raise ValueError(
                f"Fold {k} train index {max_tr} is out of bounds for n_samples={resolved_n}."
            )
        max_va = int(np.max(val_idx))
        if max_va >= resolved_n:
            raise ValueError(
                f"Fold {k} val index {max_va} is out of bounds for n_samples={resolved_n}."
            )

    subj_keys, ses_keys, blk_keys = _build_scoped_entities(
        n_samples=resolved_n,
        subjects=subject_list,
        sessions=session_list,
        blocks=block_list,
    )
    temp_groups = (
        None
        if ts_arr is None
        else _build_temporal_groups(
            n_samples=resolved_n,
            temporal_group_keys=temp_key_list,
            subjects=subject_list,
            sessions=session_list,
            blocks=block_list,
        )
    )

    findings: list[Finding] = []
    if ts_arr is None and min_gap_val is not None:
        findings.append(
            Finding(
                code="SPLIT_TEMPORAL_GAP_SKIPPED",
                module="splits",
                severity=Severity.WARNING,
                category="quality",
                message=(
                    "min_temporal_gap was specified without timestamps; "
                    "temporal-gap leakage check was skipped."
                ),
                details={"min_temporal_gap": min_gap_val},
            )
        )

    split_counts: dict[str, int] = {}
    subject_overlaps: dict[str, list[str]] = {}
    session_overlaps: dict[str, list[str]] = {}
    block_overlaps: dict[str, list[str]] = {}
    temporal_gap_violations: list[dict[str, Any]] = []
    min_temporal_gap_observed: float | None = None
    total_temporal_violations = 0
    per_fold_summary: list[dict[str, Any]] = []
    single_class_splits: list[str] = []
    class_imbalance_warnings: list[dict[str, Any]] = []
    total_index_overlap_folds = 0
    total_index_overlaps = 0

    for k, (train_idx, val_idx) in enumerate(validated_folds):
        tr_key = f"fold_{k}:train"
        va_key = f"fold_{k}:val"
        pair_key = f"fold_{k}:train__val"
        split_counts[tr_key] = int(train_idx.shape[0])
        split_counts[va_key] = int(val_idx.shape[0])

        fold_findings: list[Finding] = []

        # 1. Direct CV index overlap and intra-fold duplicate indices
        tr_list = train_idx.tolist()
        va_list = val_idx.tolist()
        n_tr_dups = len(tr_list) - len(set(tr_list))
        n_va_dups = len(va_list) - len(set(va_list))
        if n_tr_dups > 0 or n_va_dups > 0:
            fold_findings.append(
                Finding(
                    code="CV_DUPLICATE_INDICES",
                    module="splits",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"Fold {k} contains duplicate sample indices within partition(s) "
                        f"(train={n_tr_dups}, val={n_va_dups})."
                    ),
                    details={
                        "fold": k,
                        "train_duplicates": int(n_tr_dups),
                        "val_duplicates": int(n_va_dups),
                    },
                )
            )
        shared_indices = sorted(set(tr_list) & set(va_list))
        if shared_indices:
            total_index_overlap_folds += 1
            total_index_overlaps += len(shared_indices)
            fold_findings.append(
                Finding(
                    code="CV_INDEX_OVERLAP",
                    module="splits",
                    severity=Severity.ERROR,
                    category="leakage",
                    message=(
                        f"Fold {k} has {len(shared_indices)} sample index(es) shared "
                        "between train and val."
                    ),
                    details={
                        "fold": k,
                        "n_overlapping_indices": len(shared_indices),
                        "overlapping_indices": shared_indices[:_MAX_CV_INDEX_OVERLAP_EXAMPLES],
                    },
                )
            )

        # 2. Hierarchical subject/session/block overlaps
        fold_subj_overlaps: list[str] = []
        fold_ses_overlaps: list[str] = []
        fold_blk_overlaps: list[str] = []

        for entity_kind, keys, target_dict, fold_bucket, require_disjoint in (
            (
                "subject",
                subj_keys,
                subject_overlaps,
                fold_subj_overlaps,
                bool(require_subject_disjoint),
            ),
            (
                "session",
                ses_keys,
                session_overlaps,
                fold_ses_overlaps,
                bool(require_session_disjoint),
            ),
            ("block", blk_keys, block_overlaps, fold_blk_overlaps, bool(require_block_disjoint)),
        ):
            if keys is None:
                continue
            shared_entities = {keys[i] for i in tr_list} & {keys[i] for i in va_list}
            if shared_entities:
                formatted = sorted(_format_entity_key(e) for e in shared_entities)
                target_dict[pair_key] = formatted
                fold_bucket.extend(formatted)
                fold_findings.append(
                    _make_overlap_finding(
                        entity_kind=entity_kind,
                        pair_key=pair_key,
                        split_a="train",
                        split_b="val",
                        overlaps=formatted,
                        require_disjoint=require_disjoint,
                        fold=k,
                    )
                )

        # 3. Per-fold temporal-gap audit
        fold_min_gap: float | None = None
        fold_temp_violations = 0
        if ts_arr is not None and temp_groups is not None:
            combined_idx = np.concatenate([train_idx, val_idx])
            combined_ts = ts_arr[combined_idx]
            combined_splits = ["train"] * len(tr_list) + ["val"] * len(va_list)
            combined_groups = [temp_groups[i] for i in combined_idx.tolist()]
            remaining_cap = max(0, _MAX_TEMPORAL_VIOLATION_EXAMPLES - len(temporal_gap_violations))

            fold_min_gap, fold_temp_violations, fold_temp_examples = _check_temporal_gaps(
                combined_ts,
                combined_splits,
                combined_groups,
                orig_indices=combined_idx.tolist(),
                min_temporal_gap=min_gap_val,
                max_examples=remaining_cap,
                fold=k,
            )
            if fold_min_gap is not None and (
                min_temporal_gap_observed is None or fold_min_gap < min_temporal_gap_observed
            ):
                min_temporal_gap_observed = fold_min_gap
            total_temporal_violations += fold_temp_violations
            temporal_gap_violations.extend(fold_temp_examples)

            if fold_temp_violations > 0:
                fold_findings.append(
                    Finding(
                        code="SPLIT_TEMPORAL_GAP_VIOLATION",
                        module="splits",
                        severity=Severity.ERROR,
                        category="leakage",
                        message=(
                            f"Fold {k}: detected {fold_temp_violations} cross-split temporal-gap "
                            f"violation(s) below min_temporal_gap={min_gap_val} "
                            f"(min observed gap={fold_min_gap})."
                        ),
                        details={
                            "fold": k,
                            "min_temporal_gap": min_gap_val,
                            "min_temporal_gap_observed": fold_min_gap,
                            "n_violations": fold_temp_violations,
                        },
                    )
                )

        # 4. Per-fold class structure diagnostics
        fold_single_class: list[str] = []
        fold_imbalance_count = 0
        if label_list is not None:
            for part_name, idx_list in ((tr_key, tr_list), (va_key, va_list)):
                part_labels = [label_list[i] for i in idx_list]
                is_single, imb_rec, cls_findings = _check_class_structure(
                    part_name,
                    part_labels,
                    imbalance_ratio_threshold=imbalance_threshold,
                    fold=k,
                )
                if is_single:
                    single_class_splits.append(part_name)
                    fold_single_class.append(part_name)
                if imb_rec is not None:
                    class_imbalance_warnings.append(imb_rec)
                    fold_imbalance_count += 1
                fold_findings.extend(cls_findings)

        findings.extend(fold_findings)
        fold_has_leakage = any(
            f.category == "leakage" and f.severity == Severity.ERROR for f in fold_findings
        )
        per_fold_summary.append(
            {
                "fold": k,
                "n_train": int(len(tr_list)),
                "n_val": int(len(va_list)),
                "n_index_overlaps": int(len(shared_indices)),
                "subject_overlaps": fold_subj_overlaps,
                "session_overlaps": fold_ses_overlaps,
                "block_overlaps": fold_blk_overlaps,
                "n_temporal_gap_violations": int(fold_temp_violations),
                "min_temporal_gap_observed": fold_min_gap,
                "single_class_partitions": fold_single_class,
                "n_class_imbalance_warnings": int(fold_imbalance_count),
                "leakage_detected": fold_has_leakage,
            }
        )

    status = _resolve_module_status(findings)
    leakage_detected = any(
        f.category == "leakage" and f.severity == Severity.ERROR for f in findings
    )
    any_overlap_detected = bool(
        total_index_overlaps > 0
        or subject_overlaps
        or session_overlaps
        or block_overlaps
        or total_temporal_violations > 0
    )

    summary: dict[str, Any] = {
        "leakage_detected": leakage_detected,
        "any_overlap_detected": any_overlap_detected,
        "n_folds": len(validated_folds),
        "total_cv_index_overlap_folds": int(total_index_overlap_folds),
        "total_cv_index_overlaps": int(total_index_overlaps),
        "total_subject_overlap_pairs": len(subject_overlaps),
        "total_session_overlap_pairs": len(session_overlaps),
        "total_block_overlap_pairs": len(block_overlaps),
        "total_temporal_gap_violations": int(total_temporal_violations),
        "temporal_gap_violations_truncated": bool(
            total_temporal_violations > len(temporal_gap_violations)
        ),
        "n_single_class_splits": len(single_class_splits),
        "n_class_imbalance_warnings": len(class_imbalance_warnings),
    }

    return SplitAuditResult(
        status=status,
        n_samples=resolved_n,
        split_counts=split_counts,
        n_folds=len(validated_folds),
        subject_overlaps=subject_overlaps,
        session_overlaps=session_overlaps,
        block_overlaps=block_overlaps,
        temporal_gap_violations=temporal_gap_violations,
        min_temporal_gap_observed=min_temporal_gap_observed,
        per_fold_summary=per_fold_summary,
        single_class_splits=single_class_splits,
        class_imbalance_warnings=class_imbalance_warnings,
        findings=findings,
        summary=summary,
    )


__all__ = ["audit_splits", "audit_cv_splits"]
