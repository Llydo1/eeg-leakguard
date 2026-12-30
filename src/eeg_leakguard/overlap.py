"""Sliding-window interval overlap, guard-band, and near-duplicate auditing.

This module detects temporal autocorrelation leakage caused by overlapping or
excessively close sliding windows across dataset splits, as well as exact
content-hash duplicates and cosine/Pearson near-duplicates in epoch arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from numpy.typing import ArrayLike

from eeg_leakguard.schema import OverlapAuditResult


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
    raise NotImplementedError("audit_window_overlap will be implemented in Stage 1.")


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
    raise NotImplementedError("audit_near_duplicates will be implemented in Stage 1.")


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
    raise NotImplementedError("audit_overlap will be implemented in Stage 1.")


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
    raise NotImplementedError("audit_guard_band_curve will be implemented in Stage 1.")


__all__ = [
    "audit_overlap",
    "audit_window_overlap",
    "audit_near_duplicates",
    "audit_guard_band_curve",
]
