"""Sliding-window interval overlap, guard-band, and near-duplicate auditing.

This module detects temporal autocorrelation leakage caused by overlapping or
excessively close sliding windows across dataset splits, as well as exact
content-hash duplicates and cosine/Pearson near-duplicates in epoch arrays.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from eeg_leakguard.schema import AuditStatus, Finding, OverlapAuditResult, Severity

_STANDARD_SPLIT_PRIORITY: dict[str, int] = {
    "train": 0,
    "val": 1,
    "validation": 2,
    "dev": 3,
    "test": 4,
}
_GAP_TOL: float = 1e-12


def _gap_meets_threshold(gap: float, threshold: float, t_a: float, t_b: float) -> bool:
    """Return True if ``gap`` meets ``threshold`` with relative FP tolerance.

    Applies ``tol = 1e-12 * max(threshold, |t_a|, |t_b|)`` only when ``gap > 0.0``
    so exact ties (``gap == 0.0``) remain flagged even for subnormal thresholds.
    """
    if gap >= threshold:
        return True
    if gap <= 0.0:
        return False
    tol = _GAP_TOL * max(threshold, abs(t_a), abs(t_b))
    return gap + tol >= threshold


def _split_sort_key(split_name: str) -> tuple[int, str]:
    """Return a deterministic canonical sort key for split names."""
    return (_STANDARD_SPLIT_PRIORITY.get(split_name, 5), split_name)


def _validate_non_negative_float(value: Any, *, name: str) -> float:
    """Validate a finite non-negative float (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative finite float, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


def _validate_int_bound(value: Any, *, name: str, minimum: int) -> int:
    """Validate an integer parameter >= ``minimum`` (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _validate_threshold(value: Any) -> float:
    """Validate near-duplicate similarity threshold in ``[-1.0, 1.0]``."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("threshold must be a finite float in [-1.0, 1.0], got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"threshold must be a finite float in [-1.0, 1.0], got {value!r}."
        ) from exc
    if not math.isfinite(fval) or fval < -1.0 or fval > 1.0:
        raise ValueError(f"threshold must be in [-1.0, 1.0], got {value!r}.")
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
        out: list[str] = []
        for item in np_arr.tolist():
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


def _validate_intervals(
    starts: ArrayLike,
    ends: ArrayLike,
    splits: ArrayLike,
    groups: ArrayLike | None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Validate aligned 1D window intervals, splits, and optional recording groups."""
    starts_arr = _validate_1d_finite_float(starts, name="starts")
    n_windows = int(starts_arr.shape[0])
    ends_arr = _validate_1d_finite_float(ends, name="ends", expected_len=n_windows)
    split_list = _validate_1d_categorical(splits, name="splits", expected_len=n_windows)

    invalid_mask = ends_arr <= starts_arr
    if np.any(invalid_mask):
        first_bad = int(np.flatnonzero(invalid_mask)[0])
        n_bad = int(np.count_nonzero(invalid_mask))
        raise ValueError(
            f"All windows must satisfy ends[i] > starts[i]; found {n_bad} invalid "
            f"interval(s) (first at index {first_bad}: start={starts_arr[first_bad]}, "
            f"end={ends_arr[first_bad]})."
        )

    if groups is None:
        group_list = ["__global__"] * n_windows
    else:
        group_list = _validate_1d_categorical(groups, name="groups", expected_len=n_windows)

    return starts_arr, ends_arr, split_list, group_list


def _validate_windows_array(windows: ArrayLike, *, expected_len: int) -> np.ndarray:
    """Validate ``windows`` of shape ``(N, ...)`` and flatten to contiguous ``(N, D)`` float64."""
    raw = np.asarray(windows)
    if raw.ndim < 2:
        raise ValueError(
            f"windows must have at least 2 dimensions of shape (N, ...), got {raw.ndim}D."
        )
    if raw.shape[0] == 0:
        raise ValueError("windows must not be empty.")
    if raw.shape[0] != expected_len:
        raise ValueError(
            f"windows length ({raw.shape[0]}) does not match splits length ({expected_len})."
        )
    feature_dim = int(np.prod(raw.shape[1:]))
    if feature_dim == 0:
        raise ValueError("windows trailing feature dimensions must be non-empty.")
    if raw.dtype.kind in ("b", "c", "U", "S"):
        raise ValueError(f"windows must be a real numeric array, got dtype {raw.dtype}.")
    if raw.dtype.kind == "O":
        for item in raw.flat:
            if item is None or isinstance(item, (bool, np.bool_, str, bytes)):
                raise ValueError("windows must contain only finite real numeric values.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("windows must be convertible to float64.") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("windows must contain only finite numeric values (no NaN or Inf).")
    return np.ascontiguousarray(arr).reshape(expected_len, feature_dim)


def _validate_1d_label_sequence(
    arr: ArrayLike,
    *,
    name: str,
    expected_len: int,
) -> list[Any]:
    """Validate 1D labels/predictions preserving comparable scalar values."""
    np_arr = np.asarray(arr)
    if np_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {np_arr.ndim}D.")
    if np_arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} length ({np_arr.shape[0]}) does not match expected length ({expected_len})."
        )
    if np_arr.dtype.kind == "c":
        raise ValueError(f"{name} cannot contain complex values.")
    if np_arr.dtype.kind == "f" and not np.all(np.isfinite(np_arr)):
        raise ValueError(f"{name} must not contain NaN or Inf values.")
    items = np_arr.tolist()
    if np_arr.dtype.kind == "O":
        for item in items:
            if item is None:
                raise ValueError(f"{name} must not contain None values.")
            if isinstance(item, (float, np.floating)) and not math.isfinite(float(item)):
                raise ValueError(f"{name} must not contain NaN or Inf values.")
    return items


def _resolve_module_status(findings: Sequence[Finding]) -> AuditStatus:
    """Resolve module-level AuditStatus from its findings."""
    if any(f.severity == Severity.ERROR for f in findings):
        return AuditStatus.FAIL
    if any(f.severity == Severity.WARNING for f in findings):
        return AuditStatus.WARN
    return AuditStatus.PASS


def _group_and_sort_intervals(
    starts: np.ndarray,
    ends: np.ndarray,
    groups: Sequence[str],
) -> list[tuple[str, list[int]]]:
    """Partition window indices by recording group and sort each group by ``(start, end, idx)``."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        grouped[grp].append(idx)

    ordered: list[tuple[str, list[int]]] = []
    for grp in sorted(grouped.keys()):
        indices = grouped[grp]
        indices.sort(key=lambda idx: (float(starts[idx]), float(ends[idx]), idx))
        ordered.append((grp, indices))
    return ordered


def _sweep_sorted_groups(
    grouped_sorted: Sequence[tuple[str, list[int]]],
    starts: np.ndarray,
    ends: np.ndarray,
    splits: Sequence[str],
    *,
    guard_band: float,
    max_examples: int = 0,
    collect_examples: bool = False,
    track_eval_split: str | None = None,
) -> dict[str, Any]:
    """Run exact per-group sweep-line interval overlap & guard-band audit in O(N log N + V).

    For any pair ``(a, b)`` in the same group with ``s_a <= s_b`` and ``p_a != p_b``:
    - Exact signed gap is ``d(a, b) = max(s_a, s_b) - min(e_a, e_b) = s_b - min(e_a, e_b)``.
    - ``d < 0`` is an interval overlap; ``0 <= d < guard_band`` is a guard-band violation.
    - A top-2 ``(max_end, split)`` tracker computes exact ``min_signed_gap_observed`` in O(N),
      even when zero violations occur.
    """
    n_overlaps = 0
    n_guard_violations = 0
    max_overlap_duration = 0.0
    min_signed_gap: float | None = None
    min_non_overlapping_gap: float | None = None
    overlap_pairs: list[dict[str, Any]] = []
    guard_pairs: list[dict[str, Any]] = []
    contaminated_eval: set[int] = set()

    for grp_label, indices in grouped_sorted:
        if len(indices) < 2:
            continue

        # Top-2 (max_end, split) tracker for exact O(m) min_signed_gap_observed
        best1_end = -math.inf
        best1_split: str | None = None
        best2_end = -math.inf
        best2_split: str | None = None

        # Per-split max-heaps keyed by (-e_a, idx_a). Because indices are sorted by
        # non-decreasing start s_b, IEEE-754 monotonicity of subtraction guarantees that
        # for any earlier window a (s_a <= s_b), d(a, b) < guard_band iff s_b - e_a < guard_band.
        # When s_b - top_e >= guard_band, no window in that split can violate b (or any
        # future b' >= b), so the split is pruned from active_splits until a new window arrives.
        # Complexity: O(N log N + V log N) even at exact guard-band boundaries.
        max_heaps: dict[str, list[tuple[float, int]]] = {}
        active_splits: set[str] = set()

        for idx_b in indices:
            s_b = float(starts[idx_b])
            e_b = float(ends[idx_b])
            sp_b = splits[idx_b]

            # 1. Exact minimum signed gap against all earlier cross-split windows
            if best1_split is not None and best1_split != sp_b:
                max_other_end: float | None = best1_end
            elif best2_split is not None:
                max_other_end = best2_end
            else:
                max_other_end = None

            if max_other_end is not None:
                cand_gap = s_b - min(max_other_end, e_b)
                if cand_gap == 0.0:
                    cand_gap = 0.0
                if min_signed_gap is None or cand_gap < min_signed_gap:
                    min_signed_gap = cand_gap

            # 2. Inspect only genuinely violating cross-split windows via per-split max-heaps
            expired_splits: list[str] = []
            for sp_a in list(active_splits):
                if sp_a == sp_b:
                    continue
                heap_a = max_heaps[sp_a]
                popped: list[tuple[float, int]] = []
                while heap_a:
                    neg_e_a, idx_a = heap_a[0]
                    e_a = -neg_e_a
                    if _gap_meets_threshold(s_b - e_a, guard_band, e_a, s_b):
                        if e_a <= s_b:
                            non_ov_gap = float(s_b - e_a)
                            if non_ov_gap == 0.0:
                                non_ov_gap = 0.0
                            if (
                                min_non_overlapping_gap is None
                                or non_ov_gap < min_non_overlapping_gap
                            ):
                                min_non_overlapping_gap = non_ov_gap
                        if not popped:
                            expired_splits.append(sp_a)
                        break

                    heapq.heappop(heap_a)
                    popped.append((neg_e_a, idx_a))

                    s_a = float(starts[idx_a])
                    d = max(s_a, s_b) - min(e_a, e_b)
                    if d == 0.0:
                        d = 0.0

                    if d < 0.0:
                        n_overlaps += 1
                        ov_dur = -d
                        if ov_dur > max_overlap_duration:
                            max_overlap_duration = ov_dur
                        if track_eval_split is not None:
                            if sp_a == track_eval_split:
                                contaminated_eval.add(idx_a)
                            if sp_b == track_eval_split:
                                contaminated_eval.add(idx_b)
                        if collect_examples and len(overlap_pairs) < max_examples:
                            union_dur = max(e_a, e_b) - min(s_a, s_b)
                            iou = ov_dur / union_dur if union_dur > 0.0 else 0.0
                            overlap_pairs.append(
                                {
                                    "index_a": int(idx_a),
                                    "index_b": int(idx_b),
                                    "split_a": sp_a,
                                    "split_b": sp_b,
                                    "group": grp_label,
                                    "start_a": s_a,
                                    "end_a": e_a,
                                    "start_b": s_b,
                                    "end_b": e_b,
                                    "overlap_duration": float(ov_dur),
                                    "iou": float(iou),
                                    "signed_gap": float(d),
                                }
                            )
                    elif guard_band > 0.0 and not _gap_meets_threshold(
                        d, guard_band, min(e_a, e_b), max(s_a, s_b)
                    ):
                        n_guard_violations += 1
                        if min_non_overlapping_gap is None or d < min_non_overlapping_gap:
                            min_non_overlapping_gap = float(d)
                        if track_eval_split is not None:
                            if sp_a == track_eval_split:
                                contaminated_eval.add(idx_a)
                            if sp_b == track_eval_split:
                                contaminated_eval.add(idx_b)
                        if collect_examples and len(guard_pairs) < max_examples:
                            guard_pairs.append(
                                {
                                    "index_a": int(idx_a),
                                    "index_b": int(idx_b),
                                    "split_a": sp_a,
                                    "split_b": sp_b,
                                    "group": grp_label,
                                    "start_a": s_a,
                                    "end_a": e_a,
                                    "start_b": s_b,
                                    "end_b": e_b,
                                    "gap": float(d),
                                    "guard_band": float(guard_band),
                                }
                            )

                for entry in popped:
                    heapq.heappush(heap_a, entry)

            if expired_splits:
                active_splits.difference_update(expired_splits)

            # 3. Update top-2 max_end tracker
            if best1_split is None or sp_b == best1_split:
                if best1_split is None or e_b > best1_end:
                    best1_end = e_b
                    best1_split = sp_b
            elif e_b > best1_end:
                best2_end = best1_end
                best2_split = best1_split
                best1_end = e_b
                best1_split = sp_b
            elif best2_split is None or e_b > best2_end:
                best2_end = e_b
                best2_split = sp_b

            # 4. Insert b into its split's max-heap and reactivate the split
            heap_b = max_heaps.get(sp_b)
            if heap_b is None:
                max_heaps[sp_b] = [(-e_b, idx_b)]
            else:
                heapq.heappush(heap_b, (-e_b, idx_b))
            active_splits.add(sp_b)

    return {
        "n_overlaps": n_overlaps,
        "n_guard_violations": n_guard_violations,
        "max_overlap_duration": float(max_overlap_duration),
        "min_signed_gap": min_signed_gap,
        "min_non_overlapping_gap": min_non_overlapping_gap,
        "overlap_pairs": overlap_pairs,
        "guard_pairs": guard_pairs,
        "contaminated_eval": contaminated_eval,
    }


def audit_window_overlap(
    starts: ArrayLike,
    ends: ArrayLike,
    splits: ArrayLike,
    *,
    groups: ArrayLike | None = None,
    guard_band: float = 0.0,
    max_examples: int = 50,
) -> OverlapAuditResult:
    """Detect cross-split interval overlaps and guard-band violations.

    For two windows ``A = [s_A, e_A]`` and ``B = [s_B, e_B]`` in the same
    recording group across distinct splits, the signed gap is
    ``d(A, B) = max(s_A, s_B) - min(e_A, e_B)``. An interval overlap occurs
    whenever ``d(A, B) < 0``; a guard-band violation occurs whenever
    ``0 <= d(A, B) < guard_band``.

    Parameters
    ----------
    starts : ArrayLike
        1D finite numeric array of window start times/samples of shape ``(N,)``.
    ends : ArrayLike
        1D finite numeric array of window end times/samples of shape ``(N,)``
        satisfying ``ends[i] > starts[i]`` for all ``i``.
    splits : ArrayLike
        1D array of split labels of shape ``(N,)``.
    groups : ArrayLike | None, optional
        1D array of recording/subject/session identifiers of shape ``(N,)``.
        Windows in distinct groups are treated as temporally independent; if
        ``None``, all windows belong to a single recording group.
    guard_band : float, default=0.0
        Non-negative required temporal buffer between cross-split windows within
        the same group (in the same units as ``starts`` and ``ends``).
    max_examples : int, default=50
        Maximum number of violating pair records retained in the result payload.

    Returns
    -------
    OverlapAuditResult
        Structured window-overlap and guard-band audit result.
    """
    guard_band_val = _validate_non_negative_float(guard_band, name="guard_band")
    max_ex = _validate_int_bound(max_examples, name="max_examples", minimum=0)
    starts_arr, ends_arr, split_list, group_list = _validate_intervals(
        starts, ends, splits, groups
    )
    n_windows = int(starts_arr.shape[0])
    unique_splits = sorted(set(split_list), key=_split_sort_key)

    findings: list[Finding] = []
    if len(unique_splits) < 2:
        findings.append(
            Finding(
                code="OVERLAP_SINGLE_PARTITION",
                module="overlap",
                severity=Severity.INFO,
                category="info",
                message=(
                    f"Only a single split ({unique_splits[0]!r}) is present; "
                    "no cross-split window pairs exist to audit."
                ),
                details={"splits": unique_splits, "n_windows": n_windows},
            )
        )

    grouped_sorted = _group_and_sort_intervals(starts_arr, ends_arr, group_list)
    sweep = _sweep_sorted_groups(
        grouped_sorted,
        starts_arr,
        ends_arr,
        split_list,
        guard_band=guard_band_val,
        max_examples=max_ex,
        collect_examples=True,
    )

    n_overlaps: int = sweep["n_overlaps"]
    n_guard: int = sweep["n_guard_violations"]
    max_ov_dur: float = sweep["max_overlap_duration"]
    min_signed_gap: float | None = sweep["min_signed_gap"]
    min_non_ov_gap: float | None = sweep["min_non_overlapping_gap"]
    overlap_pairs: list[dict[str, Any]] = sweep["overlap_pairs"]
    guard_pairs: list[dict[str, Any]] = sweep["guard_pairs"]

    if n_overlaps > 0:
        findings.append(
            Finding(
                code="WINDOW_INTERVAL_OVERLAP",
                module="overlap",
                severity=Severity.ERROR,
                category="leakage",
                message=(
                    f"Detected {n_overlaps} cross-split overlapping window pair(s) "
                    f"(max overlap duration={max_ov_dur})."
                ),
                details={
                    "n_overlaps": n_overlaps,
                    "max_overlap_duration": max_ov_dur,
                    "min_signed_gap_observed": min_signed_gap,
                },
            )
        )

    if n_guard > 0:
        findings.append(
            Finding(
                code="WINDOW_GUARD_BAND_VIOLATION",
                module="overlap",
                severity=Severity.ERROR,
                category="leakage",
                message=(
                    f"Detected {n_guard} non-overlapping cross-split window pair(s) "
                    f"violating guard_band={guard_band_val} "
                    f"(min observed non-overlapping gap={min_non_ov_gap})."
                ),
                details={
                    "guard_band": guard_band_val,
                    "n_violations": n_guard,
                    "min_non_overlapping_gap_observed": min_non_ov_gap,
                    "min_signed_gap_observed": min_signed_gap,
                },
            )
        )

    status = _resolve_module_status(findings)
    summary: dict[str, Any] = {
        "leakage_detected": bool(n_overlaps > 0 or n_guard > 0),
        "min_signed_gap_observed": min_signed_gap,
        "min_non_overlapping_gap_observed": min_non_ov_gap,
        "total_proximity_violations": int(n_overlaps + n_guard),
        "n_groups": len(grouped_sorted),
        "n_splits": len(unique_splits),
        "overlap_pairs_truncated": bool(n_overlaps > len(overlap_pairs)),
        "guard_band_violation_pairs_truncated": bool(n_guard > len(guard_pairs)),
    }

    return OverlapAuditResult(
        status=status,
        n_windows=n_windows,
        cross_split_interval_overlaps=n_overlaps,
        max_overlap_duration=max_ov_dur,
        overlap_pairs=overlap_pairs,
        guard_band=guard_band_val,
        guard_band_violations=n_guard,
        guard_band_violation_pairs=guard_pairs,
        findings=findings,
        summary=summary,
    )


def _compute_exact_window_hashes(
    mat: np.ndarray,
    *,
    quantization_decimals: int | None,
    block_size: int,
) -> tuple[list[str], np.ndarray, int]:
    """Compute canonical SHA-256 digests, equivalence IDs, and quantized-zero count."""
    n_windows = int(mat.shape[0])
    digests: list[str] = []
    hash_ids = np.empty(n_windows, dtype=np.int64)
    digest_to_id: dict[str, int] = {}
    n_collapsed_zero = 0

    for start in range(0, n_windows, block_size):
        stop = min(start + block_size, n_windows)
        chunk = np.array(mat[start:stop], dtype=np.float64, copy=True)
        if quantization_decimals is not None:
            was_nonzero = np.any(chunk != 0.0, axis=1)
            chunk = np.round(chunk, decimals=quantization_decimals)
            is_now_zero = np.all(chunk == 0.0, axis=1)
            n_collapsed_zero += int(np.count_nonzero(was_nonzero & is_now_zero))
        # Canonicalize IEEE-754 -0.0 to +0.0 after optional rounding
        chunk[chunk == 0.0] = 0.0
        chunk_le = np.ascontiguousarray(chunk, dtype="<f8")
        for offset in range(stop - start):
            digest = hashlib.sha256(chunk_le[offset].tobytes(order="C")).hexdigest()
            digests.append(digest)
            hid = digest_to_id.get(digest)
            if hid is None:
                hid = len(digest_to_id)
                digest_to_id[digest] = hid
            hash_ids[start + offset] = hid

    return digests, hash_ids, n_collapsed_zero


def _prepare_normalized_vectors(
    mat: np.ndarray,
    *,
    metric: Literal["cosine", "pearson"],
    block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-normalized vectors (overflow-safe at 1e300) and valid mask."""
    n_windows, feature_dim = mat.shape
    normalized = np.zeros((n_windows, feature_dim), dtype=np.float64)
    valid = np.zeros(n_windows, dtype=bool)
    tiny = float(np.finfo(np.float64).tiny)

    for start in range(0, n_windows, block_size):
        stop = min(start + block_size, n_windows)
        chunk = mat[start:stop]

        if metric == "cosine":
            max_abs = np.max(np.abs(chunk), axis=1)
            ok_mag = max_abs > 0.0
            if np.any(ok_mag):
                pre = chunk[ok_mag] / max_abs[ok_mag, None]
                norms = np.linalg.norm(pre, axis=1)
                ok_norm = norms > 0.0
                if np.any(ok_norm):
                    scaled = pre[ok_norm] / norms[ok_norm, None]
                    finite_ok = np.all(np.isfinite(scaled), axis=1)
                    ok_indices = np.flatnonzero(ok_mag)[ok_norm]
                    good_indices = ok_indices[finite_ok]
                    normalized[start + good_indices] = scaled[finite_ok]
                    valid[start + good_indices] = True
        else:
            # Pearson correlation: exclude exact constant rows and numerical zero-variance rows
            is_const = np.all(chunk == chunk[:, :1], axis=1)
            max_abs = np.max(np.abs(chunk), axis=1)
            non_zero = (~is_const) & (max_abs > 0.0)
            if np.any(non_zero):
                pre = chunk[non_zero] / max_abs[non_zero, None]
                raw_norms = np.linalg.norm(pre, axis=1)
                centered = pre - np.mean(pre, axis=1, keepdims=True)
                c_norms = np.linalg.norm(centered, axis=1)
                ok_sub = (c_norms > tiny) & (c_norms > 1e-12 * raw_norms)
                if np.any(ok_sub):
                    scaled = centered[ok_sub] / c_norms[ok_sub, None]
                    finite_ok = np.all(np.isfinite(scaled), axis=1)
                    ok_indices = np.flatnonzero(non_zero)[ok_sub]
                    good_indices = ok_indices[finite_ok]
                    normalized[start + good_indices] = scaled[finite_ok]
                    valid[start + good_indices] = True

    return normalized, valid


def audit_near_duplicates(
    windows: ArrayLike,
    splits: ArrayLike,
    *,
    metric: Literal["cosine", "pearson"] = "cosine",
    threshold: float = 0.99,
    check_exact_hash: bool = True,
    hash_quantization_decimals: int | None = None,
    max_examples: int = 50,
    block_size: int = 1024,
) -> OverlapAuditResult:
    """Detect cross-split exact-hash duplicates and cosine/Pearson near-duplicates.

    Parameters
    ----------
    windows : ArrayLike
        Numeric array of shape ``(N, ...)`` (e.g., ``(N, C, T)`` EEG epochs or
        ``(N, F)`` feature vectors). Each sample is flattened across trailing
        dimensions ``1..``.
    splits : ArrayLike
        1D array of split labels of shape ``(N,)``.
    metric : {"cosine", "pearson"}, default="cosine"
        Similarity metric used for near-duplicate detection.
    threshold : float, default=0.99
        Similarity threshold in ``[-1.0, 1.0]`` above or equal to which a
        cross-split pair is flagged as a near-duplicate.
    check_exact_hash : bool, default=True
        If ``True``, compute canonical SHA-256 hashes per window to flag exact
        cross-split duplicates separately from near-duplicates.
    hash_quantization_decimals : int | None, optional
        Optional decimal rounding applied before exact hashing. ``None`` hashes
        canonical little-endian ``float64`` bytes (normalizing ``-0.0`` to ``+0.0``).
    max_examples : int, default=50
        Maximum number of duplicate/near-duplicate pair records retained.
    block_size : int, default=1024
        Row chunk size for bounded-memory pairwise similarity computation.

    Returns
    -------
    OverlapAuditResult
        Structured exact-duplicate and near-duplicate audit result.
    """
    if metric not in ("cosine", "pearson"):
        raise ValueError(f"metric must be 'cosine' or 'pearson', got {metric!r}.")
    thresh_val = _validate_threshold(threshold)
    max_ex = _validate_int_bound(max_examples, name="max_examples", minimum=0)
    blk_size = _validate_int_bound(block_size, name="block_size", minimum=1)
    if hash_quantization_decimals is not None:
        if isinstance(hash_quantization_decimals, (bool, np.bool_)) or not isinstance(
            hash_quantization_decimals, (int, np.integer)
        ):
            raise ValueError(
                "hash_quantization_decimals must be an integer or None, "
                f"got {type(hash_quantization_decimals).__name__}."
            )
        quant_decimals: int | None = int(hash_quantization_decimals)
    else:
        quant_decimals = None

    split_list = _validate_1d_categorical(splits, name="splits")
    n_windows = len(split_list)
    mat = _validate_windows_array(windows, expected_len=n_windows)
    unique_splits = sorted(set(split_list), key=_split_sort_key)

    findings: list[Finding] = []
    if len(unique_splits) < 2:
        findings.append(
            Finding(
                code="OVERLAP_SINGLE_PARTITION",
                module="overlap",
                severity=Severity.INFO,
                category="info",
                message=(
                    f"Only a single split ({unique_splits[0]!r}) is present; "
                    "no cross-split window pairs exist to audit."
                ),
                details={"splits": unique_splits, "n_windows": n_windows},
            )
        )

    # 1. Exact content-hash cross-split duplicate check
    exact_duplicate_pairs = 0
    exact_duplicate_examples: list[dict[str, Any]] = []
    hash_ids: np.ndarray | None = None

    if check_exact_hash:
        digests, hash_ids, n_quant_collapsed = _compute_exact_window_hashes(
            mat, quantization_decimals=quant_decimals, block_size=blk_size
        )
        if quant_decimals is not None and n_windows > 0 and n_quant_collapsed >= 0.5 * n_windows:
            frac_collapsed = float(n_quant_collapsed) / float(n_windows)
            findings.append(
                Finding(
                    code="OVERLAP_QUANTIZATION_COLLAPSE",
                    module="overlap",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"hash_quantization_decimals={quant_decimals} collapsed "
                        f"{n_quant_collapsed}/{n_windows} ({frac_collapsed:.1%}) non-zero "
                        "window(s) to exact zero; for Volt-scale signals (~1e-6 V), omit "
                        "rounding or increase decimals."
                    ),
                    details={
                        "hash_quantization_decimals": quant_decimals,
                        "n_collapsed": int(n_quant_collapsed),
                        "n_windows": n_windows,
                        "collapsed_fraction": frac_collapsed,
                    },
                )
            )
        if len(unique_splits) >= 2:
            buckets: dict[str, list[int]] = defaultdict(list)
            for idx, digest in enumerate(digests):
                buckets[digest].append(idx)

            for digest in sorted(buckets.keys()):
                indices = buckets[digest]
                if len(indices) < 2:
                    continue
                by_split: dict[str, list[int]] = defaultdict(list)
                for idx in indices:
                    by_split[split_list[idx]].append(idx)
                if len(by_split) < 2:
                    continue

                total_m = len(indices)
                within_pairs = sum(len(v) * (len(v) - 1) // 2 for v in by_split.values())
                exact_duplicate_pairs += total_m * (total_m - 1) // 2 - within_pairs

                if len(exact_duplicate_examples) < max_ex:
                    ordered_bucket_splits = sorted(by_split.keys(), key=_split_sort_key)
                    for s_i in range(len(ordered_bucket_splits)):
                        sp_a = ordered_bucket_splits[s_i]
                        idx_a_list = by_split[sp_a]
                        for s_j in range(s_i + 1, len(ordered_bucket_splits)):
                            sp_b = ordered_bucket_splits[s_j]
                            idx_b_list = by_split[sp_b]
                            for idx_a in idx_a_list:
                                for idx_b in idx_b_list:
                                    exact_duplicate_examples.append(
                                        {
                                            "index_a": int(idx_a),
                                            "index_b": int(idx_b),
                                            "split_a": sp_a,
                                            "split_b": sp_b,
                                            "sha256": digest,
                                        }
                                    )
                                    if len(exact_duplicate_examples) >= max_ex:
                                        break
                                if len(exact_duplicate_examples) >= max_ex:
                                    break
                            if len(exact_duplicate_examples) >= max_ex:
                                break
                        if len(exact_duplicate_examples) >= max_ex:
                            break

    # 2. Vector normalization & degenerate window exclusion warning
    normalized, valid_mask = _prepare_normalized_vectors(
        mat, metric=metric, block_size=blk_size
    )
    excluded_indices = np.flatnonzero(~valid_mask)
    n_excluded = int(excluded_indices.shape[0])
    if n_excluded > 0:
        if metric == "cosine":
            code = "OVERLAP_ZERO_NORM_WINDOWS"
            desc = "zero-norm"
        else:
            code = "OVERLAP_ZERO_VARIANCE_WINDOWS"
            desc = "zero-variance/constant"
        findings.append(
            Finding(
                code=code,
                module="overlap",
                severity=Severity.WARNING,
                category="quality",
                message=(
                    f"Excluded {n_excluded} {desc} window(s) from {metric} near-duplicate "
                    "similarity comparison (exact hashing still applies when enabled)."
                ),
                details={
                    "metric": metric,
                    "n_excluded": n_excluded,
                    "excluded_indices": excluded_indices[:max_ex].tolist(),
                },
            )
        )

    # 3. Bounded-memory blocked pairwise cross-split similarity
    near_duplicate_pairs = 0
    near_duplicate_examples: list[dict[str, Any]] = []
    max_cross_split_similarity: float | None = None

    if len(unique_splits) >= 2:
        valid_by_split: list[tuple[str, np.ndarray]] = []
        for sp in unique_splits:
            sp_idx = np.array(
                [i for i, s in enumerate(split_list) if s == sp and valid_mask[i]],
                dtype=np.int64,
            )
            if sp_idx.size > 0:
                valid_by_split.append((sp, sp_idx))

        for a_pos in range(len(valid_by_split)):
            sp_a, idx_a = valid_by_split[a_pos]
            n_a = int(idx_a.shape[0])
            for b_pos in range(a_pos + 1, len(valid_by_split)):
                sp_b, idx_b = valid_by_split[b_pos]
                n_b = int(idx_b.shape[0])

                for i0 in range(0, n_a, blk_size):
                    i1 = min(i0 + blk_size, n_a)
                    idx_a_blk = idx_a[i0:i1]
                    va_blk = normalized[idx_a_blk]
                    ha_blk = hash_ids[idx_a_blk] if hash_ids is not None else None

                    for j0 in range(0, n_b, blk_size):
                        j1 = min(j0 + blk_size, n_b)
                        idx_b_blk = idx_b[j0:j1]
                        vb_blk = normalized[idx_b_blk]

                        sim_blk = np.clip(va_blk @ vb_blk.T, -1.0, 1.0)
                        blk_max = float(np.max(sim_blk))
                        if (
                            max_cross_split_similarity is None
                            or blk_max > max_cross_split_similarity
                        ):
                            max_cross_split_similarity = blk_max

                        match_mask = sim_blk >= thresh_val
                        if ha_blk is not None and hash_ids is not None:
                            hb_blk = hash_ids[idx_b_blk]
                            match_mask &= ha_blk[:, None] != hb_blk[None, :]

                        n_matches = int(np.count_nonzero(match_mask))
                        if n_matches > 0:
                            near_duplicate_pairs += n_matches
                            if len(near_duplicate_examples) < max_ex:
                                rows, cols = np.nonzero(match_mask)
                                remaining = max_ex - len(near_duplicate_examples)
                                for r, c in zip(rows[:remaining], cols[:remaining], strict=True):
                                    global_a = int(idx_a_blk[int(r)])
                                    global_b = int(idx_b_blk[int(c)])
                                    near_duplicate_examples.append(
                                        {
                                            "index_a": global_a,
                                            "index_b": global_b,
                                            "split_a": sp_a,
                                            "split_b": sp_b,
                                            "similarity": float(sim_blk[int(r), int(c)]),
                                            "metric": metric,
                                        }
                                    )

    if exact_duplicate_pairs > 0:
        findings.append(
            Finding(
                code="WINDOW_EXACT_DUPLICATE",
                module="overlap",
                severity=Severity.ERROR,
                category="leakage",
                message=(
                    f"Detected {exact_duplicate_pairs} exact cross-split duplicate "
                    "window pair(s) by canonical SHA-256 content hash."
                ),
                details={
                    "n_exact_duplicate_pairs": exact_duplicate_pairs,
                    "hash_quantization_decimals": quant_decimals,
                },
            )
        )

    if near_duplicate_pairs > 0:
        findings.append(
            Finding(
                code="WINDOW_NEAR_DUPLICATE",
                module="overlap",
                severity=Severity.ERROR,
                category="leakage",
                message=(
                    f"Detected {near_duplicate_pairs} cross-split near-duplicate window "
                    f"pair(s) with {metric} similarity >= {thresh_val} "
                    f"(max similarity={max_cross_split_similarity})."
                ),
                details={
                    "metric": metric,
                    "threshold": thresh_val,
                    "n_near_duplicate_pairs": near_duplicate_pairs,
                    "max_cross_split_similarity": max_cross_split_similarity,
                },
            )
        )

    status = _resolve_module_status(findings)
    summary: dict[str, Any] = {
        "leakage_detected": bool(exact_duplicate_pairs > 0 or near_duplicate_pairs > 0),
        "n_splits": len(unique_splits),
        "check_exact_hash": bool(check_exact_hash),
        "n_excluded_degenerate_windows": n_excluded,
        "exact_duplicate_examples_truncated": bool(
            exact_duplicate_pairs > len(exact_duplicate_examples)
        ),
        "near_duplicate_examples_truncated": bool(
            near_duplicate_pairs > len(near_duplicate_examples)
        ),
    }

    return OverlapAuditResult(
        status=status,
        n_windows=n_windows,
        exact_duplicate_pairs=exact_duplicate_pairs,
        exact_duplicate_examples=exact_duplicate_examples,
        near_duplicate_metric=metric,
        near_duplicate_threshold=thresh_val,
        near_duplicate_pairs=near_duplicate_pairs,
        max_cross_split_similarity=max_cross_split_similarity,
        near_duplicate_examples=near_duplicate_examples,
        findings=findings,
        summary=summary,
    )


def audit_overlap(
    splits: ArrayLike,
    *,
    starts: ArrayLike | None = None,
    ends: ArrayLike | None = None,
    groups: ArrayLike | None = None,
    guard_band: float = 0.0,
    windows: ArrayLike | None = None,
    metric: Literal["cosine", "pearson"] = "cosine",
    threshold: float = 0.99,
    check_exact_hash: bool = True,
    hash_quantization_decimals: int | None = None,
    max_examples: int = 50,
    block_size: int = 1024,
) -> OverlapAuditResult:
    """Unified entry point combining temporal window overlap and content duplicate audits.

    At least one of ``(starts, ends)`` or ``windows`` must be provided.

    Parameters
    ----------
    splits : ArrayLike
        1D array of split labels of shape ``(N,)``.
    starts, ends : ArrayLike | None, optional
        1D numeric window boundaries of shape ``(N,)``. Must be provided together.
    groups : ArrayLike | None, optional
        1D recording-group identifiers of shape ``(N,)`` for temporal checks.
    guard_band : float, default=0.0
        Non-negative temporal guard band between cross-split windows.
    windows : ArrayLike | None, optional
        Numeric epoch/feature array of shape ``(N, ...)`` for exact/near-duplicate checks.
    metric : {"cosine", "pearson"}, default="cosine"
        Similarity metric for near-duplicate checks.
    threshold : float, default=0.99
        Near-duplicate similarity threshold.
    check_exact_hash : bool, default=True
        Whether to run exact canonical SHA-256 content-hash checks.
    hash_quantization_decimals : int | None, optional
        Optional rounding decimals prior to exact hashing.
    max_examples : int, default=50
        Maximum violating pair records retained per category.
    block_size : int, default=1024
        Chunk size for bounded-memory pairwise similarity checks.

    Returns
    -------
    OverlapAuditResult
        Combined overlap and duplicate audit result.
    """
    if (starts is None) != (ends is None):
        raise ValueError("starts and ends must be provided together.")
    if starts is None and windows is None:
        raise ValueError("At least one of (starts, ends) or windows must be provided.")

    interval_res: OverlapAuditResult | None = None
    dup_res: OverlapAuditResult | None = None

    if starts is not None and ends is not None:
        interval_res = audit_window_overlap(
            starts,
            ends,
            splits,
            groups=groups,
            guard_band=guard_band,
            max_examples=max_examples,
        )

    if windows is not None:
        dup_res = audit_near_duplicates(
            windows,
            splits,
            metric=metric,
            threshold=threshold,
            check_exact_hash=check_exact_hash,
            hash_quantization_decimals=hash_quantization_decimals,
            max_examples=max_examples,
            block_size=block_size,
        )

    if interval_res is not None and dup_res is None:
        return interval_res
    if dup_res is not None and interval_res is None:
        return dup_res

    assert interval_res is not None and dup_res is not None
    combined_findings: list[Finding] = list(interval_res.findings)
    seen_single_partition = any(f.code == "OVERLAP_SINGLE_PARTITION" for f in combined_findings)
    for finding in dup_res.findings:
        if finding.code == "OVERLAP_SINGLE_PARTITION" and seen_single_partition:
            continue
        combined_findings.append(finding)

    merged_summary: dict[str, Any] = {}
    merged_summary.update(interval_res.summary)
    merged_summary.update(dup_res.summary)
    merged_summary["leakage_detected"] = bool(
        interval_res.summary.get("leakage_detected", False)
        or dup_res.summary.get("leakage_detected", False)
    )

    return OverlapAuditResult(
        status=_resolve_module_status(combined_findings),
        n_windows=interval_res.n_windows,
        cross_split_interval_overlaps=interval_res.cross_split_interval_overlaps,
        max_overlap_duration=interval_res.max_overlap_duration,
        overlap_pairs=interval_res.overlap_pairs,
        guard_band=interval_res.guard_band,
        guard_band_violations=interval_res.guard_band_violations,
        guard_band_violation_pairs=interval_res.guard_band_violation_pairs,
        exact_duplicate_pairs=dup_res.exact_duplicate_pairs,
        exact_duplicate_examples=dup_res.exact_duplicate_examples,
        near_duplicate_metric=dup_res.near_duplicate_metric,
        near_duplicate_threshold=dup_res.near_duplicate_threshold,
        near_duplicate_pairs=dup_res.near_duplicate_pairs,
        max_cross_split_similarity=dup_res.max_cross_split_similarity,
        near_duplicate_examples=dup_res.near_duplicate_examples,
        guard_band_curve=None,
        findings=combined_findings,
        summary=merged_summary,
    )


def audit_guard_band_curve(
    starts: ArrayLike,
    ends: ArrayLike,
    splits: ArrayLike,
    guard_bands: Sequence[float],
    *,
    groups: ArrayLike | None = None,
    eval_split: str = "test",
    y_true: ArrayLike | None = None,
    y_pred: ArrayLike | None = None,
) -> list[dict[str, Any]]:
    """Evaluate window contamination and optional performance across candidate guard bands.

    Parameters
    ----------
    starts, ends : ArrayLike
        1D numeric window start and end boundaries of shape ``(N,)``.
    splits : ArrayLike
        1D array of split labels of shape ``(N,)``.
    guard_bands : Sequence[float]
        Non-negative candidate guard-band durations to sweep.
    groups : ArrayLike | None, optional
        1D recording-group identifiers of shape ``(N,)``.
    eval_split : str, default="test"
        Split label whose affected window fraction (and optional surviving-window
        accuracy) is tracked across guard bands.
    y_true : ArrayLike | None, optional
        Optional 1D ground-truth labels of shape ``(N,)`` (used with ``y_pred``).
    y_pred : ArrayLike | None, optional
        Optional 1D predicted class labels of shape ``(N,)`` to compute accuracy
        on uncontaminated ``eval_split`` windows at each guard band.

    Returns
    -------
    list[dict[str, Any]]
        Ordered list of curve points, one per candidate guard band, with keys
        ``guard_band``, ``n_violating_pairs``, ``n_affected_eval_windows``,
        ``fraction_affected_eval_windows``, ``n_surviving_eval_windows``, and
        ``surviving_accuracy``.
    """
    starts_arr, ends_arr, split_list, group_list = _validate_intervals(
        starts, ends, splits, groups
    )
    n_windows = int(starts_arr.shape[0])

    if isinstance(guard_bands, (str, bytes)):
        raise ValueError("guard_bands must be a non-empty sequence of non-negative finite floats.")
    gb_seq = list(guard_bands)
    if len(gb_seq) == 0:
        raise ValueError("guard_bands must not be empty.")
    validated_guard_bands = [
        _validate_non_negative_float(gb, name=f"guard_bands[{i}]")
        for i, gb in enumerate(gb_seq)
    ]

    if (y_true is None) != (y_pred is None):
        raise ValueError("y_true and y_pred must be provided together.")
    if y_true is not None and y_pred is not None:
        y_true_list = _validate_1d_label_sequence(
            y_true, name="y_true", expected_len=n_windows
        )
        y_pred_list = _validate_1d_label_sequence(
            y_pred, name="y_pred", expected_len=n_windows
        )
        correct_flags: list[bool] | None = [
            bool(yt == yp) for yt, yp in zip(y_true_list, y_pred_list, strict=True)
        ]
    else:
        correct_flags = None

    eval_split_str = str(eval_split)
    eval_indices = [i for i, sp in enumerate(split_list) if sp == eval_split_str]
    n_eval = len(eval_indices)

    grouped_sorted = _group_and_sort_intervals(starts_arr, ends_arr, group_list)

    curve: list[dict[str, Any]] = []
    for delta in validated_guard_bands:
        sweep = _sweep_sorted_groups(
            grouped_sorted,
            starts_arr,
            ends_arr,
            split_list,
            guard_band=delta,
            collect_examples=False,
            track_eval_split=eval_split_str,
        )
        n_violating_pairs = int(sweep["n_overlaps"] + sweep["n_guard_violations"])
        contaminated: set[int] = sweep["contaminated_eval"]
        n_affected = len(contaminated)
        n_surviving = n_eval - n_affected
        frac_affected: float | None = (
            float(n_affected) / float(n_eval) if n_eval > 0 else None
        )

        surviving_accuracy: float | None
        if correct_flags is not None and n_surviving > 0:
            n_correct = sum(
                1 for idx in eval_indices if idx not in contaminated and correct_flags[idx]
            )
            surviving_accuracy = float(n_correct) / float(n_surviving)
        else:
            surviving_accuracy = None

        curve.append(
            {
                "guard_band": float(delta),
                "n_violating_pairs": n_violating_pairs,
                "n_affected_eval_windows": int(n_affected),
                "fraction_affected_eval_windows": frac_affected,
                "n_surviving_eval_windows": int(n_surviving),
                "surviving_accuracy": surviving_accuracy,
            }
        )

    return curve


__all__ = [
    "audit_overlap",
    "audit_window_overlap",
    "audit_near_duplicates",
    "audit_guard_band_curve",
]
