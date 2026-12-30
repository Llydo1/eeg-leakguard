"""Subject-aware calibration auditing and validation-only temperature scaling.

This module computes pooled ECE alongside subject-macro ECE (surfacing
dominant-subject masking under unequal epoch counts), multi-class Brier score,
negative log-likelihood, reliability-bin summaries, and strictly validation-fit
temperature scaling.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from eeg_leakguard.schema import (
    AuditStatus,
    CalibrationAuditResult,
    Finding,
    Severity,
    TemperatureScalingResult,
)

_PROB_BOUND_TOL: float = 1e-6
_PROB_SUM_TOL: float = 1e-3
_NLL_PROB_EPS: float = 1e-15


def _validate_positive_int(value: Any, *, name: str, minimum: int = 1) -> int:
    """Validate that ``value`` is a non-boolean integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _validate_finite_float(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate that ``value`` is a finite non-boolean float within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {fval}.")
    if minimum is not None and fval < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {fval}.")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {fval}.")
    return fval


def _validate_y_true(
    y_true: ArrayLike,
    *,
    n_classes: int | None = None,
    name: str = "y_true",
) -> np.ndarray:
    """Validate 1D integer class labels in ``{0, ..., n_classes - 1}``."""
    arr = np.asarray(y_true)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if arr.dtype.kind == "b":
        raise ValueError(f"{name} must contain integer class labels, not booleans.")
    if arr.dtype.kind in ("i", "u"):
        y = arr.astype(np.int64, copy=False)
    elif arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values.")
        if not np.all(np.floor(arr) == arr):
            raise ValueError(f"{name} must contain integer class labels, got non-integer floats.")
        y = arr.astype(np.int64)
    else:
        raise ValueError(f"{name} must contain integer class labels, got dtype {arr.dtype}.")

    if np.any(y < 0):
        raise ValueError(f"{name} must contain non-negative class indices.")
    if n_classes is not None and np.any(y >= n_classes):
        raise ValueError(
            f"{name} contains class index >= {n_classes}; expected labels in [0, {n_classes - 1}]."
        )
    return y


def _validate_and_promote_probs(probs: ArrayLike, *, name: str = "probs") -> np.ndarray:
    """Validate predicted probabilities and promote 1D binary inputs to ``(N, 2)``."""
    arr = np.asarray(probs)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}.")
    arr_f = arr.astype(np.float64, copy=False)
    if arr_f.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or Inf values.")

    if arr_f.ndim == 1:
        if np.any(arr_f < -_PROB_BOUND_TOL) or np.any(arr_f > 1.0 + _PROB_BOUND_TOL):
            raise ValueError(
                f"1D {name} values must lie in [0, 1] (within tolerance {_PROB_BOUND_TOL})."
            )
        p_pos = np.clip(arr_f, 0.0, 1.0)
        return np.column_stack((1.0 - p_pos, p_pos))

    if arr_f.ndim == 2:
        if arr_f.shape[1] < 2:
            raise ValueError(
                f"2D {name} must have at least 2 class columns, got shape {arr_f.shape}. "
                "Pass a 1D array of shape (N,) for binary positive-class probabilities."
            )
        if np.any(arr_f < -_PROB_BOUND_TOL) or np.any(arr_f > 1.0 + _PROB_BOUND_TOL):
            raise ValueError(
                f"{name} entries must lie in [0, 1] (within tolerance {_PROB_BOUND_TOL})."
            )
        row_sums = np.sum(arr_f, axis=1)
        if np.any(np.abs(row_sums - 1.0) > _PROB_SUM_TOL):
            max_dev = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"{name} rows must sum to 1.0 within {_PROB_SUM_TOL}; "
                f"observed max deviation {max_dev:.6g}."
            )
        out = np.clip(arr_f, 0.0, 1.0)
        clipped_sums = np.sum(out, axis=1)
        needs_renorm = clipped_sums != 1.0
        if np.any(needs_renorm):
            out = out.copy()
            out[needs_renorm] /= clipped_sums[needs_renorm, None]
            out = np.clip(out, 0.0, 1.0)
        return out

    raise ValueError(f"{name} must be a 1D or 2D array, got shape {arr_f.shape}.")


def _validate_and_promote_logits(logits: ArrayLike, *, name: str = "logits") -> np.ndarray:
    """Validate raw logits and promote 1D binary logits ``z`` to ``[0.0, z]``."""
    arr = np.asarray(logits)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}.")
    arr_f = arr.astype(np.float64, copy=False)
    if arr_f.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or Inf values.")

    if arr_f.ndim == 1:
        return np.column_stack((np.zeros_like(arr_f), arr_f))

    if arr_f.ndim == 2:
        if arr_f.shape[1] < 2:
            raise ValueError(
                f"2D {name} must have at least 2 class columns, got shape {arr_f.shape}. "
                "Pass a 1D array of shape (N,) for binary logits."
            )
        return arr_f

    raise ValueError(f"{name} must be a 1D or 2D array, got shape {arr_f.shape}.")


def _validate_subjects(subjects: ArrayLike, *, n_samples: int) -> list[str]:
    """Validate 1D subject identifiers and convert deterministically to strings."""
    arr = np.asarray(subjects)
    if arr.ndim != 1:
        raise ValueError(f"subjects must be a 1D array, got shape {arr.shape}.")
    if arr.size != n_samples:
        raise ValueError(
            f"subjects length ({arr.size}) does not match sample count ({n_samples})."
        )
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError("subjects contains NaN or Inf values.")

    out: list[str] = []
    for item in arr.tolist():
        if item is None:
            raise ValueError("subjects must not contain None values.")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("subjects contains NaN or Inf values.")
        out.append(str(item))
    return out


def _softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax ``softmax(logits / temperature)``."""
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = (logits - row_max) / temperature
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
    return np.clip(probs, 0.0, 1.0)


def _log_softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise log-softmax ``log_softmax(logits / temperature)``."""
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = (logits - row_max) / temperature
    lse = logsumexp(shifted, axis=1, keepdims=True)
    return shifted - lse


def _compute_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multi-class Brier score (Brier, 1950): ``mean_i sum_c (p_ic - 1[y_i = c])^2``."""
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _compute_nll_from_probs(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean NLL ``-mean_i log(clip(p_{i, y_i}, 1e-15, 1.0))``."""
    p_true = probs[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(p_true, _NLL_PROB_EPS, 1.0))))


def _compute_nll_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
) -> float:
    """Compute exact cross-entropy NLL directly from logits via log-softmax."""
    log_probs = _log_softmax(logits, temperature=temperature)
    return float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))


def compute_ece(
    y_true: ArrayLike,
    probs: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE; Naeini et al., 2015; Guo et al., 2017).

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
    n_bins_int = _validate_positive_int(n_bins, name="n_bins", minimum=1)
    if strategy not in ("uniform", "quantile"):
        raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}.")

    probs_2d = _validate_and_promote_probs(probs, name="probs")
    y = _validate_y_true(y_true, n_classes=probs_2d.shape[1], name="y_true")
    if y.shape[0] != probs_2d.shape[0]:
        raise ValueError(
            f"y_true length ({y.shape[0]}) does not match probs row count ({probs_2d.shape[0]})."
        )

    n_samples = y.shape[0]
    pred_labels = np.argmax(probs_2d, axis=1)
    confidences = np.max(probs_2d, axis=1)
    accuracies = (pred_labels == y).astype(np.float64)

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins_int + 1)
    else:
        raw_edges = np.quantile(confidences, np.linspace(0.0, 1.0, n_bins_int + 1))
        raw_edges[0] = float(np.min(confidences))
        raw_edges[-1] = float(np.max(confidences))
        edges = np.unique(raw_edges)

    reliability_bins: list[dict[str, Any]] = []
    ece = 0.0

    if edges.size == 1:
        edge_val = float(edges[0])
        avg_conf = float(np.mean(confidences))
        avg_acc = float(np.mean(accuracies))
        gap = float(abs(avg_acc - avg_conf))
        ece = gap
        reliability_bins.append(
            {
                "bin_index": 0,
                "lower": edge_val,
                "upper": edge_val,
                "count": int(n_samples),
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "gap": gap,
            }
        )
        return float(ece), reliability_bins

    n_effective_bins = edges.size - 1
    for m in range(n_effective_bins):
        lower = float(edges[m])
        upper = float(edges[m + 1])
        if m == 0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences > lower) & (confidences <= upper)

        count = int(np.sum(mask))
        if count == 0:
            reliability_bins.append(
                {
                    "bin_index": m,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "avg_confidence": None,
                    "avg_accuracy": None,
                    "gap": 0.0,
                }
            )
        else:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = float(abs(avg_acc - avg_conf))
            ece += (count / n_samples) * gap
            reliability_bins.append(
                {
                    "bin_index": m,
                    "lower": lower,
                    "upper": upper,
                    "count": count,
                    "avg_confidence": avg_conf,
                    "avg_accuracy": avg_acc,
                    "gap": gap,
                }
            )

    return float(np.clip(ece, 0.0, 1.0)), reliability_bins


def compute_subject_ece(
    y_true: ArrayLike,
    probs: ArrayLike,
    subjects: ArrayLike,
    *,
    logits: ArrayLike | None = None,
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
    logits : ArrayLike | None, optional
        Optional raw logits of shape ``(N, C)`` or ``(N,)``. When provided,
        per-subject NLL is computed directly via exact log-softmax matching
        :class:`TemperatureScaler`.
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
        ``subject_macro_brier``, ``subject_macro_nll``,
        ``n_subjects_evaluated``, ``excluded_subjects``, and ``per_subject_ece``.
    """
    n_bins_int = _validate_positive_int(n_bins, name="n_bins", minimum=1)
    min_samples_int = _validate_positive_int(
        min_samples_per_subject, name="min_samples_per_subject", minimum=1
    )
    if strategy not in ("uniform", "quantile"):
        raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}.")

    probs_2d = _validate_and_promote_probs(probs, name="probs")
    logits_2d: np.ndarray | None = None
    if logits is not None:
        logits_2d = _validate_and_promote_logits(logits, name="logits")
        if logits_2d.shape != probs_2d.shape:
            raise ValueError(
                f"logits shape {logits_2d.shape} does not match probs shape {probs_2d.shape}."
            )
    y = _validate_y_true(y_true, n_classes=probs_2d.shape[1], name="y_true")
    if y.shape[0] != probs_2d.shape[0]:
        raise ValueError(
            f"y_true length ({y.shape[0]}) does not match probs row count ({probs_2d.shape[0]})."
        )
    subj_list = _validate_subjects(subjects, n_samples=y.shape[0])

    indices_by_subject: dict[str, list[int]] = {}
    for idx, subj in enumerate(subj_list):
        indices_by_subject.setdefault(subj, []).append(idx)

    per_subject_ece: dict[str, dict[str, Any]] = {}
    excluded_subjects: list[str] = []

    for subj in sorted(indices_by_subject):
        idxs = np.asarray(indices_by_subject[subj], dtype=np.int64)
        n_s = int(idxs.size)
        if n_s < min_samples_int:
            excluded_subjects.append(subj)
            continue

        y_s = y[idxs]
        p_s = probs_2d[idxs]
        ece_s, _ = compute_ece(y_s, p_s, n_bins=n_bins_int, strategy=strategy)
        brier_s = _compute_brier_score(y_s, p_s)
        nll_s = (
            _compute_nll_from_logits(y_s, logits_2d[idxs], temperature=1.0)
            if logits_2d is not None
            else _compute_nll_from_probs(y_s, p_s)
        )
        preds_s = np.argmax(p_s, axis=1)
        acc_s = float(np.mean(preds_s == y_s))
        conf_s = float(np.mean(np.max(p_s, axis=1)))
        n_classes_present = int(np.unique(y_s).size)

        per_subject_ece[subj] = {
            "ece": float(ece_s),
            "brier_score": float(brier_s),
            "nll": float(nll_s),
            "n_samples": n_s,
            "n_classes_present": n_classes_present,
            "accuracy": acc_s,
            "avg_confidence": conf_s,
        }

    if not per_subject_ece:
        return {
            "subject_macro_ece": None,
            "subject_ece_std": None,
            "subject_ece_min": None,
            "subject_ece_max": None,
            "subject_macro_brier": None,
            "subject_macro_nll": None,
            "n_subjects_evaluated": 0,
            "excluded_subjects": excluded_subjects,
            "per_subject_ece": per_subject_ece,
        }

    ece_values = np.asarray([entry["ece"] for entry in per_subject_ece.values()], dtype=np.float64)
    brier_values = np.asarray(
        [entry["brier_score"] for entry in per_subject_ece.values()], dtype=np.float64
    )
    nll_values = np.asarray([entry["nll"] for entry in per_subject_ece.values()], dtype=np.float64)
    return {
        "subject_macro_ece": float(np.mean(ece_values)),
        "subject_ece_std": float(np.std(ece_values, ddof=0)),
        "subject_ece_min": float(np.min(ece_values)),
        "subject_ece_max": float(np.max(ece_values)),
        "subject_macro_brier": float(np.mean(brier_values)),
        "subject_macro_nll": float(np.mean(nll_values)),
        "n_subjects_evaluated": len(per_subject_ece),
        "excluded_subjects": excluded_subjects,
        "per_subject_ece": per_subject_ece,
    }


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
        init_t = _validate_finite_float(
            init_temperature, name="init_temperature", strictly_positive=True
        )
        min_t = _validate_finite_float(
            min_temperature, name="min_temperature", strictly_positive=True
        )
        max_t = _validate_finite_float(
            max_temperature, name="max_temperature", strictly_positive=True
        )
        if min_t >= max_t:
            raise ValueError("Require 0 < min_temperature < max_temperature.")
        self.init_temperature = init_t
        self.min_temperature = min_t
        self.max_temperature = max_t
        self.temperature_: float = init_t
        self.val_nll_before_: float | None = None
        self.val_nll_after_: float | None = None
        self.converged_: bool = False
        self.n_classes_: int | None = None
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
        z_val = _validate_and_promote_logits(logits_val, name="logits_val")
        y = _validate_y_true(y_val, n_classes=z_val.shape[1], name="y_val")
        if y.shape[0] != z_val.shape[0]:
            raise ValueError(
                f"y_val length ({y.shape[0]}) does not match logits_val rows ({z_val.shape[0]})."
            )

        nll_at_one = _compute_nll_from_logits(y, z_val, temperature=1.0)
        log_min = math.log(self.min_temperature)
        log_max = math.log(self.max_temperature)

        def _objective(log_temp: float) -> float:
            temp = math.exp(float(log_temp))
            return _compute_nll_from_logits(y, z_val, temperature=temp)

        result = minimize_scalar(
            _objective,
            bounds=(log_min, log_max),
            method="bounded",
            options={"xatol": 1e-10, "maxiter": 500},
        )

        # Evaluate interior solution plus exact boundary endpoints and T=1.0 (if feasible)
        # so boundary optima on separable/adversarial sets and flat landscapes stay exact.
        candidates: list[float] = [
            float(np.clip(math.exp(float(result.x)), self.min_temperature, self.max_temperature)),
            self.min_temperature,
            self.max_temperature,
        ]
        if self.min_temperature <= self.init_temperature <= self.max_temperature:
            candidates.append(self.init_temperature)

        one_feasible = self.min_temperature <= 1.0 <= self.max_temperature
        if one_feasible:
            best_temp = 1.0
            best_nll = nll_at_one
        else:
            best_temp = candidates[0]
            best_nll = _compute_nll_from_logits(y, z_val, temperature=best_temp)

        for cand in candidates:
            cand_nll = _compute_nll_from_logits(y, z_val, temperature=cand)
            if math.isfinite(cand_nll) and cand_nll < best_nll - 1e-15:
                best_temp = cand
                best_nll = cand_nll

        # Explicit safeguard guaranteeing val_nll_after <= val_nll_before when T=1.0 is feasible.
        if best_nll > nll_at_one and one_feasible:
            best_temp = 1.0
            best_nll = nll_at_one

        self.temperature_ = float(best_temp)
        self.val_nll_before_ = float(nll_at_one)
        self.val_nll_after_ = float(best_nll)
        self.converged_ = bool(getattr(result, "success", True))
        self.n_classes_ = int(z_val.shape[1])
        self.is_fitted_ = True
        return self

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
        if not self.is_fitted_:
            raise RuntimeError("TemperatureScaler must be fitted before calling transform().")
        z = _validate_and_promote_logits(logits, name="logits")
        if self.n_classes_ is not None and z.shape[1] != self.n_classes_:
            raise ValueError(
                f"Expected logits with {self.n_classes_} classes (matching validation fit), "
                f"got {z.shape[1]}."
            )
        return _softmax(z, temperature=self.temperature_)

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
    val_subjects: ArrayLike | None = None,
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
    val_subjects : ArrayLike | None, optional
        Optional validation subject identifiers used to verify zero subject
        overlap between validation (temperature scaling fit) and held-out test sets.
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
    n_bins_int = _validate_positive_int(n_bins, name="n_bins", minimum=1)
    min_samples_int = _validate_positive_int(
        min_samples_per_subject, name="min_samples_per_subject", minimum=1
    )
    if binning_strategy not in ("uniform", "quantile"):
        raise ValueError(
            f"binning_strategy must be 'uniform' or 'quantile', got {binning_strategy!r}."
        )
    max_ece_val = (
        None
        if max_ece is None
        else _validate_finite_float(max_ece, name="max_ece", minimum=0.0, maximum=1.0)
    )
    max_gap_val = _validate_finite_float(
        max_pooled_macro_gap, name="max_pooled_macro_gap", minimum=0.0
    )

    if probs is None and logits is None:
        raise ValueError("At least one of 'probs' or 'logits' must be provided.")
    if (val_logits is None) != (val_y_true is None):
        raise ValueError(
            "Both 'val_logits' and 'val_y_true' must be provided together for temperature scaling."
        )
    if val_logits is not None and logits is None:
        raise ValueError(
            "Held-out test 'logits' must be provided when 'val_logits' is supplied."
        )
    if val_subjects is not None and val_logits is None:
        raise ValueError(
            "'val_subjects' cannot be provided without 'val_logits' and 'val_y_true'."
        )

    findings: list[Finding] = []
    logits_2d: np.ndarray | None = (
        None if logits is None else _validate_and_promote_logits(logits, name="logits")
    )
    use_logits_nll = logits_2d is not None
    if probs is not None:
        probs_2d = _validate_and_promote_probs(probs, name="probs")
        if logits_2d is not None:
            if probs_2d.shape != logits_2d.shape:
                raise ValueError(
                    f"probs shape {probs_2d.shape} does not match logits shape {logits_2d.shape}."
                )
            max_prob_diff = float(
                np.max(np.abs(probs_2d - _softmax(logits_2d, temperature=1.0)))
            )
            if max_prob_diff > 1e-2:
                use_logits_nll = False
                findings.append(
                    Finding(
                        code="CALIBRATION_PROBS_LOGITS_MISMATCH",
                        module="calibration",
                        severity=Severity.WARNING,
                        category="quality",
                        message=(
                            f"Supplied 'probs' and softmax('logits') differ by up to "
                            f"{max_prob_diff:.4f} (> 0.01); pre-scaling metrics use 'probs' "
                            "while temperature scaling uses 'logits'."
                        ),
                        details={
                            "max_abs_diff": max_prob_diff,
                            "threshold": 1e-2,
                        },
                    )
                )
    else:
        assert logits_2d is not None
        probs_2d = _softmax(logits_2d, temperature=1.0)

    n_samples, n_classes = probs_2d.shape
    y = _validate_y_true(y_true, n_classes=n_classes, name="y_true")
    if y.shape[0] != n_samples:
        raise ValueError(
            f"y_true length ({y.shape[0]}) does not match prediction row count ({n_samples})."
        )

    pooled_ece, reliability_bins = compute_ece(
        y, probs_2d, n_bins=n_bins_int, strategy=binning_strategy
    )
    brier_score = _compute_brier_score(y, probs_2d)
    if use_logits_nll:
        assert logits_2d is not None
        nll = _compute_nll_from_logits(y, logits_2d, temperature=1.0)
    else:
        nll = _compute_nll_from_probs(y, probs_2d)
    n_subjects: int | None = None
    subject_macro_ece: float | None = None
    subject_ece_std: float | None = None
    subject_ece_min: float | None = None
    subject_ece_max: float | None = None
    subject_macro_brier: float | None = None
    subject_macro_nll: float | None = None
    pooled_vs_macro_gap: float | None = None
    per_subject_ece: dict[str, dict[str, Any]] = {}
    excluded_subjects: list[str] = []
    single_class_subjects: list[str] = []
    n_subjects_evaluated: int | None = None
    test_subj_list: list[str] | None = None

    if subjects is not None:
        test_subj_list = _validate_subjects(subjects, n_samples=n_samples)
        subj_res = compute_subject_ece(
            y,
            probs_2d,
            test_subj_list,
            logits=logits_2d if use_logits_nll else None,
            n_bins=n_bins_int,
            strategy=binning_strategy,
            min_samples_per_subject=min_samples_int,
        )
        subject_macro_ece = subj_res["subject_macro_ece"]
        subject_ece_std = subj_res["subject_ece_std"]
        subject_ece_min = subj_res["subject_ece_min"]
        subject_ece_max = subj_res["subject_ece_max"]
        subject_macro_brier = subj_res["subject_macro_brier"]
        subject_macro_nll = subj_res["subject_macro_nll"]
        per_subject_ece = subj_res["per_subject_ece"]
        excluded_subjects = subj_res["excluded_subjects"]
        n_subjects_evaluated = int(subj_res["n_subjects_evaluated"])
        n_subjects = n_subjects_evaluated + len(excluded_subjects)

        if excluded_subjects:
            findings.append(
                Finding(
                    code="CALIBRATION_SUBJECTS_EXCLUDED",
                    module="calibration",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"{len(excluded_subjects)} subject(s) excluded from subject-macro ECE "
                        f"for having fewer than {min_samples_int} sample(s)."
                    ),
                    details={
                        "min_samples_per_subject": min_samples_int,
                        "excluded_subjects": excluded_subjects,
                        "n_subjects_evaluated": n_subjects_evaluated,
                    },
                )
            )

        single_class_subjects = [
            subj
            for subj, stats in per_subject_ece.items()
            if int(stats["n_classes_present"]) < 2
        ]
        if single_class_subjects:
            findings.append(
                Finding(
                    code="CALIBRATION_SINGLE_CLASS_SUBJECT",
                    module="calibration",
                    severity=Severity.INFO,
                    category="info",
                    message=(
                        f"{len(single_class_subjects)} evaluated subject(s) contain only a "
                        "single ground-truth class."
                    ),
                    details={"subjects": single_class_subjects},
                )
            )

        if subject_macro_ece is not None:
            pooled_vs_macro_gap = float(abs(subject_macro_ece - pooled_ece))
            if pooled_vs_macro_gap > max_gap_val:
                findings.append(
                    Finding(
                        code="CALIBRATION_POOLED_MACRO_DIVERGENCE",
                        module="calibration",
                        severity=Severity.ERROR if fail_on_pooled_macro_gap else Severity.WARNING,
                        category="quality",
                        message=(
                            f"Pooled ECE ({pooled_ece:.4f}) diverges from subject-macro ECE "
                            f"({subject_macro_ece:.4f}) by {pooled_vs_macro_gap:.4f} "
                            f"(threshold: {max_gap_val:.4f})."
                        ),
                        details={
                            "pooled_ece": pooled_ece,
                            "subject_macro_ece": subject_macro_ece,
                            "pooled_vs_macro_gap": pooled_vs_macro_gap,
                            "max_pooled_macro_gap": max_gap_val,
                        },
                    )
                )

            recommended_min = 3 * n_bins_int
            small_subjects = [
                subj
                for subj, stats in per_subject_ece.items()
                if int(stats["n_samples"]) < recommended_min
            ]
            if small_subjects:
                gap_exceeded = pooled_vs_macro_gap > max_gap_val
                min_obs = min(int(per_subject_ece[s]["n_samples"]) for s in small_subjects)
                findings.append(
                    Finding(
                        code="CALIBRATION_SMALL_SAMPLE_BIAS",
                        module="calibration",
                        severity=Severity.WARNING if gap_exceeded else Severity.INFO,
                        category="quality" if gap_exceeded else "info",
                        message=(
                            f"{len(small_subjects)} evaluated subject(s) have fewer than "
                            f"3 * n_bins ({recommended_min}) samples (min={min_obs}); "
                            f"plug-in {n_bins_int}-bin ECE suffers finite-sample upward bias. "
                            "Inspect subject_macro_brier / subject_macro_nll or raise "
                            "min_samples_per_subject."
                        ),
                        details={
                            "n_bins": n_bins_int,
                            "recommended_min_samples": recommended_min,
                            "min_samples_observed": min_obs,
                            "min_samples_per_subject": min_samples_int,
                            "small_subjects": small_subjects,
                            "subject_macro_brier": subject_macro_brier,
                            "subject_macro_nll": subject_macro_nll,
                        },
                    )
                )

    if int(np.unique(y).size) < 2:
        findings.append(
            Finding(
                code="CALIBRATION_SINGLE_CLASS_DATASET",
                module="calibration",
                severity=Severity.INFO,
                category="info",
                message="Test labels contain only a single ground-truth class.",
                details={"n_classes_present": int(np.unique(y).size)},
            )
        )

    if max_ece_val is not None:
        exceeded: dict[str, float] = {}
        if pooled_ece > max_ece_val:
            exceeded["pooled_ece"] = pooled_ece
        if subject_macro_ece is not None and subject_macro_ece > max_ece_val:
            exceeded["subject_macro_ece"] = subject_macro_ece
        if exceeded:
            metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in exceeded.items())
            findings.append(
                Finding(
                    code="CALIBRATION_ECE_THRESHOLD_EXCEEDED",
                    module="calibration",
                    severity=Severity.ERROR,
                    category="quality",
                    message=f"Calibration ECE exceeded max_ece={max_ece_val:.4f} ({metrics_str}).",
                    details={
                        "max_ece": max_ece_val,
                        "pooled_ece": pooled_ece,
                        "subject_macro_ece": subject_macro_ece,
                        "exceeded": exceeded,
                    },
                )
            )

    temperature_scaling: TemperatureScalingResult | None = None
    val_subj_list: list[str] | None = None
    if val_logits is not None and val_y_true is not None:
        assert logits_2d is not None
        val_logits_2d = _validate_and_promote_logits(val_logits, name="val_logits")
        if val_logits_2d.shape[1] != n_classes:
            raise ValueError(
                f"val_logits class count ({val_logits_2d.shape[1]}) does not match "
                f"test logits class count ({n_classes})."
            )
        val_y = _validate_y_true(val_y_true, n_classes=n_classes, name="val_y_true")
        if val_y.shape[0] != val_logits_2d.shape[0]:
            raise ValueError(
                f"val_y_true length ({val_y.shape[0]}) does not match "
                f"val_logits rows ({val_logits_2d.shape[0]})."
            )
        if val_subjects is not None:
            val_subj_list = _validate_subjects(val_subjects, n_samples=val_y.shape[0])

        scaler = TemperatureScaler().fit(val_logits_2d, val_y)
        test_probs_before = _softmax(logits_2d, temperature=1.0)
        test_probs_after = scaler.transform(logits_2d)

        test_ece_before, _ = compute_ece(
            y, test_probs_before, n_bins=n_bins_int, strategy=binning_strategy
        )
        test_ece_after, _ = compute_ece(
            y, test_probs_after, n_bins=n_bins_int, strategy=binning_strategy
        )
        test_nll_before = _compute_nll_from_logits(y, logits_2d, temperature=1.0)
        test_nll_after = _compute_nll_from_logits(y, logits_2d, temperature=scaler.temperature_)
        test_brier_before = _compute_brier_score(y, test_probs_before)
        test_brier_after = _compute_brier_score(y, test_probs_after)

        test_subj_before: float | None = None
        test_subj_after: float | None = None
        if test_subj_list is not None:
            test_subj_before = compute_subject_ece(
                y,
                test_probs_before,
                test_subj_list,
                logits=logits_2d,
                n_bins=n_bins_int,
                strategy=binning_strategy,
                min_samples_per_subject=min_samples_int,
            )["subject_macro_ece"]
            test_subj_after = compute_subject_ece(
                y,
                test_probs_after,
                test_subj_list,
                n_bins=n_bins_int,
                strategy=binning_strategy,
                min_samples_per_subject=min_samples_int,
            )["subject_macro_ece"]

        temperature_scaling = TemperatureScalingResult(
            fit_split="val",
            temperature=scaler.temperature_,
            val_nll_before=scaler.val_nll_before_,
            val_nll_after=scaler.val_nll_after_,
            test_ece_before=test_ece_before,
            test_ece_after=test_ece_after,
            test_subject_macro_ece_before=test_subj_before,
            test_subject_macro_ece_after=test_subj_after,
            test_nll_before=test_nll_before,
            test_nll_after=test_nll_after,
            test_brier_before=test_brier_before,
            test_brier_after=test_brier_after,
            converged=scaler.converged_,
        )

    if test_subj_list is not None and val_subj_list is not None:
        overlapping = sorted(set(test_subj_list) & set(val_subj_list))
        if overlapping:
            findings.append(
                Finding(
                    code="CALIBRATION_VAL_TEST_SUBJECT_LEAKAGE",
                    module="calibration",
                    severity=Severity.ERROR,
                    category="leakage",
                    message=(
                        f"{len(overlapping)} subject(s) overlap between validation "
                        f"(temperature scaling fit) and held-out test sets: {overlapping}."
                    ),
                    details={
                        "overlapping_subjects": overlapping,
                        "n_overlapping": len(overlapping),
                    },
                )
            )

    if any(f.severity == Severity.ERROR for f in findings):
        status = AuditStatus.FAIL
    elif any(f.severity == Severity.WARNING for f in findings):
        status = AuditStatus.WARN
    else:
        status = AuditStatus.PASS

    preds = np.argmax(probs_2d, axis=1)
    summary: dict[str, Any] = {
        "accuracy": float(np.mean(preds == y)),
        "avg_confidence": float(np.mean(np.max(probs_2d, axis=1))),
        "gap_flagged": bool(
            pooled_vs_macro_gap is not None and pooled_vs_macro_gap > max_gap_val
        ),
        "ece_threshold_exceeded": any(
            f.code == "CALIBRATION_ECE_THRESHOLD_EXCEEDED" for f in findings
        ),
        "n_subjects_evaluated": n_subjects_evaluated,
        "subject_macro_brier": subject_macro_brier,
        "subject_macro_nll": subject_macro_nll,
        "excluded_subjects": excluded_subjects,
        "single_class_subjects": single_class_subjects,
        "temperature_scaled": temperature_scaling is not None,
    }

    return CalibrationAuditResult(
        status=status,
        n_samples=n_samples,
        n_classes=n_classes,
        n_subjects=n_subjects,
        pooled_ece=pooled_ece,
        subject_macro_ece=subject_macro_ece,
        subject_ece_std=subject_ece_std,
        subject_ece_min=subject_ece_min,
        subject_ece_max=subject_ece_max,
        pooled_vs_macro_gap=pooled_vs_macro_gap,
        brier_score=brier_score,
        nll=nll,
        n_bins=n_bins_int,
        binning_strategy=binning_strategy,
        reliability_bins=reliability_bins,
        per_subject_ece=per_subject_ece,
        temperature_scaling=temperature_scaling,
        findings=findings,
        summary=summary,
    )


__all__ = [
    "audit_calibration",
    "compute_ece",
    "compute_subject_ece",
    "TemperatureScaler",
]
