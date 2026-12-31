"""Shared internal validation, numeric stability, and status helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from eeg_leakguard.schema import AuditStatus, Finding, Severity

STANDARD_SPLIT_PRIORITY: dict[str, int] = {
    "train": 0,
    "val": 1,
    "validation": 2,
    "dev": 3,
    "test": 4,
}

PROB_BOUND_TOL: float = 1e-6
PROB_SUM_TOL: float = 1e-3
_GAP_REL_TOL: float = 1e-12


def split_sort_key(split_name: str) -> tuple[int, str]:
    """Return a deterministic canonical sort key for split names."""
    return (STANDARD_SPLIT_PRIORITY.get(split_name, 5), split_name)


def gap_meets_threshold(gap: float, threshold: float, t_a: float, t_b: float) -> bool:
    """Return True if ``gap`` meets ``threshold`` within floating-point rounding.

    Uses ``tol = max(1e-12 * abs(threshold), 4 * ulp(max(abs(threshold), |t_a|, |t_b|)))``
    only when ``gap > 0.0`` so exact ties (``gap == 0.0``) remain flagged even for
    subnormal thresholds. At Unix epoch scale (~1.7e9 s), ``4 * ulp`` is ~0.95 us,
    absorbing subtraction rounding without masking millisecond-scale violations.
    """
    if gap >= threshold:
        return True
    if gap <= 0.0:
        return False
    max_t = max(abs(threshold), abs(t_a), abs(t_b))
    tol = max(_GAP_REL_TOL * abs(threshold), 4.0 * float(np.spacing(max_t)))
    return gap + tol >= threshold


def resolve_module_status(findings: Sequence[Finding]) -> AuditStatus:
    """Resolve module-level :class:`AuditStatus` from its findings."""
    if any(f.severity == Severity.ERROR for f in findings):
        return AuditStatus.FAIL
    if any(f.severity == Severity.WARNING for f in findings):
        return AuditStatus.WARN
    return AuditStatus.PASS


def validate_positive_int(value: Any, *, name: str, minimum: int = 1) -> int:
    """Validate that ``value`` is a non-boolean integer >= ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def validate_finite_float(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate that ``value`` is a finite non-boolean float within optional bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        if minimum == 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {fval}.")
    if minimum is not None and fval < minimum:
        if minimum == 0.0:
            raise ValueError(f"{name} must be non-negative (>= 0.0), got {fval}.")
        raise ValueError(f"{name} must be >= {minimum}, got {fval}.")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {fval}.")
    return 0.0 if fval == 0.0 else fval


def validate_optional_non_negative_float(value: Any, *, name: str) -> float | None:
    """Validate an optional finite non-negative float (rejecting booleans)."""
    if value is None:
        return None
    return validate_finite_float(value, name=name, minimum=0.0)


def validate_1d_categorical(
    arr: ArrayLike,
    *,
    name: str,
    expected_len: int | None = None,
) -> list[str]:
    """Validate a 1D categorical identifier array and normalize elements to strings.

    Rejects complex dtypes, ``None`` elements, and non-finite floats (including
    ``np.float32("nan")`` and ``np.floating`` inside object arrays).
    """
    np_arr = np.asarray(arr)
    if np_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {np_arr.ndim}D.")
    if expected_len is not None and np_arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} length ({np_arr.shape[0]}) does not match expected length ({expected_len})."
        )
    if np_arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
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


def validate_1d_finite_float(
    arr: ArrayLike,
    *,
    name: str,
    expected_len: int | None = None,
) -> np.ndarray:
    """Validate a 1D non-empty finite real numeric array and return ``float64``."""
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {raw.ndim}D.")
    if expected_len is not None and raw.shape[0] != expected_len:
        raise ValueError(
            f"{name} length ({raw.shape[0]}) does not match expected length ({expected_len})."
        )
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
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


def validate_int_labels(
    labels: ArrayLike,
    *,
    name: str,
    expected_len: int | None = None,
    n_classes: int | None = None,
    allow_negative: bool = False,
) -> np.ndarray:
    """Validate 1D integer class labels (rejecting booleans and non-integer floats)."""
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(
            f"{name} length ({arr.size}) does not match expected length ({expected_len})."
        )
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

    if not allow_negative and np.any(y < 0):
        raise ValueError(f"{name} must contain non-negative class indices.")
    if n_classes is not None and np.any(y >= n_classes):
        raise ValueError(
            f"{name} contains class index >= {n_classes}; expected labels in [0, {n_classes - 1}]."
        )
    return y


def validate_and_promote_probs(probs: ArrayLike, *, name: str = "probs") -> np.ndarray:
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
        if np.any(arr_f < -PROB_BOUND_TOL) or np.any(arr_f > 1.0 + PROB_BOUND_TOL):
            raise ValueError(
                f"1D {name} values must lie in [0, 1] (within tolerance {PROB_BOUND_TOL})."
            )
        p_pos = np.clip(arr_f, 0.0, 1.0)
        return np.column_stack((1.0 - p_pos, p_pos))

    if arr_f.ndim == 2:
        if arr_f.shape[1] < 2:
            raise ValueError(
                f"2D {name} must have at least 2 class columns, got shape {arr_f.shape}. "
                "Pass a 1D array of shape (N,) for binary positive-class probabilities."
            )
        if np.any(arr_f < -PROB_BOUND_TOL) or np.any(arr_f > 1.0 + PROB_BOUND_TOL):
            raise ValueError(
                f"{name} entries must lie in [0, 1] (within tolerance {PROB_BOUND_TOL})."
            )
        row_sums = np.sum(arr_f, axis=1)
        if np.any(np.abs(row_sums - 1.0) > PROB_SUM_TOL):
            max_dev = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"{name} rows must sum to 1.0 within {PROB_SUM_TOL}; "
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


def validate_and_promote_logits(logits: ArrayLike, *, name: str = "logits") -> np.ndarray:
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


def softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax ``softmax(logits / temperature)``."""
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = (logits - row_max) / temperature
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
    return np.clip(probs, 0.0, 1.0)


def log_softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise log-softmax ``log_softmax(logits / temperature)``."""
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = (logits - row_max) / temperature
    lse = logsumexp(shifted, axis=1, keepdims=True)
    return shifted - lse
