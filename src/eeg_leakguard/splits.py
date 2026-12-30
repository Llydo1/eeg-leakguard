"""Split integrity auditing for subject/session/block and temporal-gap leakage.

This module detects cross-split group contamination (subjects, sessions,
recording blocks) and temporal-proximity violations across train/val/test
partitions and cross-validation folds.
"""

from __future__ import annotations

from collections.abc import Sequence

from numpy.typing import ArrayLike

from eeg_leakguard.schema import SplitAuditResult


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

    Returns
    -------
    SplitAuditResult
        Structured split integrity audit result.
    """
    raise NotImplementedError("audit_splits will be implemented in Stage 1.")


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
    raise NotImplementedError("audit_cv_splits will be implemented in Stage 1.")


__all__ = ["audit_splits", "audit_cv_splits"]
