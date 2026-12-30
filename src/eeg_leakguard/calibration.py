"""Subject-aware calibration auditing and validation-only temperature scaling.

This module computes pooled ECE alongside subject-macro ECE (surfacing
dominant-subject masking under unequal epoch counts), multi-class Brier score,
negative log-likelihood, reliability-bin summaries, and strictly validation-fit
temperature scaling.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from eeg_leakguard.schema import CalibrationAuditResult


def compute_ece(
    y_true: ArrayLike,
    probs: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability-bin summaries.

    Parameters
    ----------
    y_true : ArrayLike
        1D integer class labels of shape ``(N,)`` in ``{0, ..., C - 1}``.
    probs : ArrayLike
        Predicted class probabilities of shape ``(N, C)`` (rows summing to 1),
        or shape ``(N,)`` for binary positive-class probabilities (internally
        promoted to ``[1 - p, p]``).
    n_bins : int, default=15
        Number of confidence bins (must be ``>= 1``).
    strategy : {"uniform", "quantile"}, default="uniform"
        Binning strategy: equal-width bins over ``[0, 1]`` (``"uniform"``) or
        equal-mass empirical quantile bins (``"quantile"``).

    Returns
    -------
    ece : float
        Weighted average ``sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|`` in ``[0, 1]``.
    reliability_bins : list[dict[str, Any]]
        Per-bin statistics with keys ``bin_index``, ``lower``, ``upper``,
        ``count``, ``avg_confidence``, ``avg_accuracy``, and ``gap``.
    """
    raise NotImplementedError("compute_ece will be implemented in Stage 1.")


def compute_subject_ece(
    y_true: ArrayLike,
    probs: ArrayLike,
    subjects: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: Literal["uniform", "quantile"] = "uniform",
    min_samples_per_subject: int = 1,
) -> dict[str, Any]:
    """Compute subject-macro ECE and per-subject calibration breakdown.

    Parameters
    ----------
    y_true : ArrayLike
        1D integer class labels of shape ``(N,)``.
    probs : ArrayLike
        Predicted probabilities of shape ``(N, C)`` or ``(N,)``.
    subjects : ArrayLike
        1D subject identifiers of shape ``(N,)``.
    n_bins : int, default=15
        Number of confidence bins per subject.
    strategy : {"uniform", "quantile"}, default="uniform"
        Confidence binning strategy.
    min_samples_per_subject : int, default=1
        Minimum sample count required for a subject to be included in
        ``subject_macro_ece``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``subject_macro_ece``, ``subject_ece_std``
        (population std, ``ddof=0``), ``subject_ece_min``, ``subject_ece_max``,
        ``n_subjects_evaluated``, ``excluded_subjects``, and ``per_subject_ece``.
    """
    raise NotImplementedError("compute_subject_ece will be implemented in Stage 1.")


class TemperatureScaler:
    """Validation-only scalar temperature scaling (Guo et al., 2017).

    Fits a single positive scalar ``T > 0`` minimizing negative log-likelihood on
    validation logits, then applies ``softmax(logits / T)`` to held-out test
    logits without altering top-1 class predictions.

    Parameters
    ----------
    init_temperature : float, default=1.0
        Initial temperature value (must be strictly positive).
    min_temperature : float, default=1e-3
        Lower optimization bound for ``T``.
    max_temperature : float, default=100.0
        Upper optimization bound for ``T``.
    """

    def __init__(
        self,
        *,
        init_temperature: float = 1.0,
        min_temperature: float = 1e-3,
        max_temperature: float = 100.0,
    ) -> None:
        if init_temperature <= 0.0:
            raise ValueError("init_temperature must be strictly positive.")
        if min_temperature <= 0.0 or min_temperature >= max_temperature:
            raise ValueError("Require 0 < min_temperature < max_temperature.")
        self.init_temperature = float(init_temperature)
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)
        self.temperature_: float = float(init_temperature)
        self.val_nll_before_: float | None = None
        self.val_nll_after_: float | None = None
        self.converged_: bool = False
        self.is_fitted_: bool = False

    def fit(self, logits_val: ArrayLike, y_val: ArrayLike) -> TemperatureScaler:
        """Fit scalar temperature strictly on validation logits and labels.

        Parameters
        ----------
        logits_val : ArrayLike
            Validation logits of shape ``(N_val, C)`` or ``(N_val,)`` (binary).
        y_val : ArrayLike
            Validation integer class labels of shape ``(N_val,)``.

        Returns
        -------
        TemperatureScaler
            Fitted scaler instance guaranteeing ``val_nll_after_ <= val_nll_before_``.
        """
        raise NotImplementedError("TemperatureScaler.fit will be implemented in Stage 1.")

    def transform(self, logits: ArrayLike) -> np.ndarray:
        """Apply frozen fitted temperature to logits and return calibrated probabilities.

        Parameters
        ----------
        logits : ArrayLike
            Logits of shape ``(N, C)`` or ``(N,)`` (binary).

        Returns
        -------
        np.ndarray
            Calibrated probability matrix of shape ``(N, C)`` with dtype ``float64``.
        """
        raise NotImplementedError("TemperatureScaler.transform will be implemented in Stage 1.")

    def predict_proba(self, logits: ArrayLike) -> np.ndarray:
        """Alias for :meth:`transform` returning calibrated probabilities."""
        return self.transform(logits)


def audit_calibration(
    y_true: ArrayLike,
    *,
    probs: ArrayLike | None = None,
    logits: ArrayLike | None = None,
    subjects: ArrayLike | None = None,
    val_logits: ArrayLike | None = None,
    val_y_true: ArrayLike | None = None,
    n_bins: int = 15,
    binning_strategy: Literal["uniform", "quantile"] = "uniform",
    min_samples_per_subject: int = 1,
    max_ece: float | None = None,
    max_pooled_macro_gap: float = 0.05,
    fail_on_pooled_macro_gap: bool = False,
) -> CalibrationAuditResult:
    """Audit pooled and subject-macro calibration with optional validation-only scaling.

    Parameters
    ----------
    y_true : ArrayLike
        Held-out test ground-truth integer labels of shape ``(N,)``.
    probs : ArrayLike | None, optional
        Held-out test predicted probabilities of shape ``(N, C)`` or ``(N,)``.
        Exactly one of ``probs`` or ``logits`` must be provided (if both are
        provided, ``probs`` is used for pre-scaling metrics and ``logits`` for
        temperature scaling evaluation).
    logits : ArrayLike | None, optional
        Held-out test raw logits of shape ``(N, C)`` or ``(N,)``. Required if
        ``val_logits`` is provided for held-out temperature scaling evaluation.
    subjects : ArrayLike | None, optional
        Held-out test subject identifiers of shape ``(N,)``. Enables
        ``subject_macro_ece``, per-subject breakdown, and pooled-vs-macro gap checks.
    val_logits : ArrayLike | None, optional
        Validation logits for strictly validation-only temperature scaling.
    val_y_true : ArrayLike | None, optional
        Validation ground-truth integer labels (required when ``val_logits`` is set).
    n_bins : int, default=15
        Number of confidence bins for ECE and reliability diagrams.
    binning_strategy : {"uniform", "quantile"}, default="uniform"
        Confidence binning strategy.
    min_samples_per_subject : int, default=1
        Minimum epochs required per subject to include in macro average.
    max_ece : float | None, optional
        Optional quality threshold; emits a ``quality`` ``ERROR`` finding if
        ``pooled_ece > max_ece`` or ``subject_macro_ece > max_ece``.
    max_pooled_macro_gap : float, default=0.05
        Divergence threshold on ``|subject_macro_ece - pooled_ece|``.
    fail_on_pooled_macro_gap : bool, default=False
        If ``True``, exceeding ``max_pooled_macro_gap`` emits ``ERROR`` instead
        of ``WARNING``.

    Returns
    -------
    CalibrationAuditResult
        Structured calibration audit result.
    """
    raise NotImplementedError("audit_calibration will be implemented in Stage 1.")


__all__ = [
    "audit_calibration",
    "compute_ece",
    "compute_subject_ece",
    "TemperatureScaler",
]
