"""Optional lightweight framework adapters (scikit-learn, MNE-Python, PyTorch).

All optional third-party libraries are imported strictly lazily *inside* their
respective adapter functions so core ``eeg-leakguard`` imports remain limited
to ``numpy``, ``scipy``, and the Python standard library.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _infer_sample_count(X: Any) -> int | None:
    """Best-effort inference of the first-axis sample count ``N`` for ``X``."""
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    if hasattr(X, "__len__"):
        try:
            return int(len(X))
        except TypeError:
            return None
    return None


def _validate_fold_indices(
    raw_indices: Any,
    *,
    fold_index: int,
    part_name: str,
    n_samples: int | None,
) -> np.ndarray:
    """Validate and normalize one fold index array to contiguous 1D ``int64``."""
    arr = np.asarray(raw_indices)
    if arr.ndim != 1:
        raise ValueError(
            f"Fold {fold_index} {part_name} indices must be 1D, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError(f"Fold {fold_index} {part_name} index array must not be empty.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Fold {fold_index} {part_name} indices must be integers, got dtype {arr.dtype}."
        )
    idx = np.ascontiguousarray(arr, dtype=np.int64)
    if np.any(idx < 0):
        raise ValueError(f"Fold {fold_index} {part_name} indices must be non-negative.")
    if n_samples is not None and np.any(idx >= n_samples):
        raise ValueError(
            f"Fold {fold_index} {part_name} indices contain out-of-bounds values "
            f"for n_samples={n_samples}."
        )
    return idx


def from_sklearn_cv(
    splitter: Any,
    X: ArrayLike,
    y: ArrayLike | None = None,
    groups: ArrayLike | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize ``(train_idx, val_idx)`` fold tuples from a scikit-learn CV splitter.

    Parameters
    ----------
    splitter : Any
        A scikit-learn-compatible cross-validation splitter implementing
        ``.split(X, y=y, groups=groups)`` (e.g., ``GroupKFold``,
        ``StratifiedGroupKFold``, ``LeaveOneGroupOut``).
    X : ArrayLike
        Input data array or sequence of length ``N``.
    y : ArrayLike | None, optional
        Optional target labels of length ``N``.
    groups : ArrayLike | None, optional
        Optional group labels (e.g., subject IDs) of length ``N``.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of ``(train_indices, val_indices)`` integer ``int64`` index arrays
        ready to pass into :func:`eeg_leakguard.audit_cv_splits`.

    Raises
    ------
    TypeError
        If ``splitter`` does not expose a callable ``.split`` method.
    ValueError
        If ``splitter.split(...)`` yields zero folds, malformed fold pairs,
        empty folds, non-1D arrays, non-integer indices, or out-of-bounds indices.
    """
    split_fn = getattr(splitter, "split", None)
    if splitter is None or not callable(split_fn):
        raise TypeError(
            "splitter must implement a callable .split(X, y=..., groups=...) method "
            "(e.g., scikit-learn GroupKFold or StratifiedGroupKFold). "
            "Install scikit-learn via: pip install eeg-leakguard[sklearn]"
        )

    n_samples = _infer_sample_count(X)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx, pair in enumerate(split_fn(X, y=y, groups=groups)):
        try:
            train_raw, val_raw = pair
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Fold {fold_idx} yielded by splitter.split() must unpack into "
                "(train_idx, val_idx)."
            ) from exc

        train_idx = _validate_fold_indices(
            train_raw,
            fold_index=fold_idx,
            part_name="train",
            n_samples=n_samples,
        )
        val_idx = _validate_fold_indices(
            val_raw,
            fold_index=fold_idx,
            part_name="val",
            n_samples=n_samples,
        )
        folds.append((train_idx, val_idx))

    if not folds:
        raise ValueError("CV splitter yielded zero folds.")

    return folds


def _extract_metadata_column(metadata: Any, col_name: str, *, n_epochs: int) -> np.ndarray | None:
    """Extract an optional 1D column from a DataFrame-like or mapping metadata table."""
    has_col = False
    columns = getattr(metadata, "columns", None)
    if columns is not None:
        has_col = col_name in columns
    elif isinstance(metadata, Mapping):
        has_col = col_name in metadata
    else:
        try:
            has_col = col_name in metadata
        except TypeError:
            has_col = False

    if not has_col:
        return None

    col = metadata[col_name]
    raw = col.to_numpy() if callable(getattr(col, "to_numpy", None)) else col
    arr = np.asarray(raw)
    if arr.ndim != 1 or arr.shape[0] != n_epochs:
        raise ValueError(
            f"epochs.metadata column {col_name!r} must be 1D with length {n_epochs}, "
            f"got shape {arr.shape}."
        )
    return arr


def from_mne_epochs(
    epochs: Any,
    *,
    subject_col: str = "subject",
    session_col: str = "session",
    block_col: str = "block",
    split_col: str = "split",
    extract_data: bool = False,
) -> dict[str, Any]:
    """Extract window intervals, event labels, and metadata arrays from ``mne.Epochs``.

    Parameters
    ----------
    epochs : Any
        An ``mne.BaseEpochs`` (e.g., ``mne.Epochs``) instance. ``mne`` is
        imported lazily inside this function.
    subject_col : str, default="subject"
        Column name in ``epochs.metadata`` for subject identifiers (if present).
    session_col : str, default="session"
        Column name in ``epochs.metadata`` for session identifiers (if present).
    block_col : str, default="block"
        Column name in ``epochs.metadata`` for block/run identifiers (if present).
    split_col : str, default="split"
        Column name in ``epochs.metadata`` for split labels (if present).
    extract_data : bool, default=False
        If ``True``, also include the dense epoch array under key ``"windows"``
        via ``epochs.get_data()``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``"starts"`` (sec), ``"ends"`` (sec),
        ``"timestamps"`` (event onset sec), ``"labels"`` (event codes),
        ``"sfreq"``, optional metadata arrays (``"subjects"``, ``"sessions"``,
        ``"blocks"``, ``"splits"``), and optionally ``"windows"``.

    Raises
    ------
    ImportError
        If optional dependency ``mne`` is not installed.
    TypeError
        If ``epochs`` is not an ``mne.BaseEpochs`` instance.
    ValueError
        If sampling rate, event array, epoch boundaries, metadata lengths, or
        extracted epoch data are invalid or non-finite.
    """
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "from_mne_epochs requires the optional 'mne' dependency. "
            "Install it with: pip install eeg-leakguard[mne]"
        ) from exc

    base_epochs_cls = getattr(mne, "BaseEpochs", None)
    if base_epochs_cls is None or not isinstance(epochs, base_epochs_cls):
        raise TypeError(
            f"Expected an mne.BaseEpochs instance, got {type(epochs).__name__!r}."
        )

    info = getattr(epochs, "info", None)
    if not isinstance(info, Mapping) or "sfreq" not in info:
        raise ValueError("epochs.info must contain a positive finite 'sfreq' entry.")
    sfreq = float(info["sfreq"])
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"epochs.info['sfreq'] must be a positive finite float, got {sfreq!r}.")

    tmin = float(epochs.tmin)
    tmax = float(epochs.tmax)
    if not (np.isfinite(tmin) and np.isfinite(tmax)):
        raise ValueError(f"epochs.tmin ({tmin!r}) and epochs.tmax ({tmax!r}) must be finite.")
    if tmax <= tmin:
        raise ValueError(
            f"epochs.tmax ({tmax}) must be strictly greater than epochs.tmin ({tmin})."
        )

    events = np.asarray(epochs.events)
    if events.ndim != 2 or events.shape[1] < 3:
        raise ValueError(
            f"epochs.events must be a 2D array with at least 3 columns, got shape {events.shape}."
        )
    if events.shape[0] == 0:
        raise ValueError("epochs.events must not be empty.")

    n_epochs = int(events.shape[0])
    event_samples = np.asarray(events[:, 0], dtype=np.float64)
    if not np.all(np.isfinite(event_samples)):
        raise ValueError("epochs.events sample indices must be finite.")

    raw_labels = events[:, 2]
    if raw_labels.dtype == np.bool_ or not np.issubdtype(raw_labels.dtype, np.integer):
        raise ValueError(
            f"epochs.events[:, 2] must contain integer event codes, got {raw_labels.dtype}."
        )

    onset = event_samples / sfreq
    timestamps = np.ascontiguousarray(onset, dtype=np.float64)
    starts = np.ascontiguousarray(onset + tmin, dtype=np.float64)
    ends = np.ascontiguousarray(onset + tmax, dtype=np.float64)
    labels = np.ascontiguousarray(raw_labels, dtype=np.int64)

    if not (np.all(np.isfinite(starts)) and np.all(np.isfinite(ends))):
        raise ValueError("Computed epoch start/end intervals contain non-finite values.")

    result: dict[str, Any] = {
        "starts": starts,
        "ends": ends,
        "timestamps": timestamps,
        "labels": labels,
        "sfreq": sfreq,
    }

    metadata = getattr(epochs, "metadata", None)
    if metadata is not None:
        col_map = (
            ("subjects", subject_col),
            ("sessions", session_col),
            ("blocks", block_col),
            ("splits", split_col),
        )
        for out_key, col_name in col_map:
            extracted = _extract_metadata_column(metadata, col_name, n_epochs=n_epochs)
            if extracted is not None:
                result[out_key] = extracted

    if extract_data:
        raw_windows = epochs.get_data()
        windows = np.ascontiguousarray(raw_windows, dtype=np.float64)
        if windows.ndim < 2 or windows.shape[0] != n_epochs:
            raise ValueError(
                f"epochs.get_data() returned shape {windows.shape}, expected first axis "
                f"length {n_epochs} and ndim >= 2."
            )
        if not np.all(np.isfinite(windows)):
            raise ValueError("epochs.get_data() contains non-finite values (NaN or Inf).")
        result["windows"] = windows

    return result


def _convert_maybe_torch(value: Any, *, cast_bfloat16: bool = False) -> np.ndarray:
    """Convert a ``torch.Tensor`` (if torch is loaded) or array-like to a NumPy array."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        tensor_cls = getattr(torch_mod, "Tensor", None)
        if tensor_cls is not None and isinstance(value, tensor_cls):
            detached = value.detach().cpu()
            bfloat16_dtype = getattr(torch_mod, "bfloat16", None)
            if cast_bfloat16 and bfloat16_dtype is not None and detached.dtype == bfloat16_dtype:
                detached = detached.float()
            return np.asarray(detached.numpy())

    if (
        not isinstance(value, np.ndarray)
        and callable(getattr(value, "detach", None))
        and callable(getattr(value, "cpu", None))
        and callable(getattr(value, "numpy", None))
    ):
        return np.asarray(value.detach().cpu().numpy())

    return np.asarray(value)


def from_torch_logits(
    logits: Any,
    y_true: Any | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Detach and convert PyTorch logit (and optional label) tensors to NumPy arrays.

    ``torch`` is handled lazily without importing it unless already loaded;
    tensors on GPU or requiring gradients are safely detached and moved to CPU.
    Plain NumPy arrays and Python sequences are also accepted cleanly without
    requiring ``torch`` to be installed.

    Parameters
    ----------
    logits : Any
        A ``torch.Tensor`` or array-like of model logits of shape ``(N, C)`` or
        ``(N,)``.
    y_true : Any | None, optional
        Optional ``torch.Tensor`` or array-like of integer class labels of shape
        ``(N,)``.

    Returns
    -------
    np.ndarray | tuple[np.ndarray, np.ndarray]
        Contiguous ``float64`` NumPy array of logits, or ``(logits_np, y_np)``
        (with ``y_np`` as contiguous ``int64``) when ``y_true`` is provided.

    Raises
    ------
    ValueError
        If ``logits`` is empty, not 1D/2D, non-numeric, or contains ``NaN``/``Inf``;
        or if ``y_true`` is not 1D integer labels matching ``logits.shape[0]``.
    """
    raw_logits = _convert_maybe_torch(logits, cast_bfloat16=True)
    if raw_logits.dtype == np.bool_ or not (
        np.issubdtype(raw_logits.dtype, np.floating)
        or np.issubdtype(raw_logits.dtype, np.integer)
    ):
        raise ValueError(
            f"logits must be a numeric floating/integer array or tensor, "
            f"got dtype {raw_logits.dtype}."
        )
    if raw_logits.ndim not in (1, 2):
        raise ValueError(
            f"logits must be 1D (N,) or 2D (N, C), got shape {raw_logits.shape}."
        )
    if raw_logits.shape[0] == 0 or (raw_logits.ndim == 2 and raw_logits.shape[1] == 0):
        raise ValueError(f"logits must not be empty, got shape {raw_logits.shape}.")

    logits_np = np.ascontiguousarray(raw_logits, dtype=np.float64)
    if not np.all(np.isfinite(logits_np)):
        raise ValueError("logits must contain only finite values (no NaN or Inf).")

    if y_true is None:
        return logits_np

    raw_y = _convert_maybe_torch(y_true, cast_bfloat16=False)
    if raw_y.ndim != 1:
        raise ValueError(f"y_true must be a 1D array of shape (N,), got shape {raw_y.shape}.")
    if raw_y.dtype == np.bool_ or not np.issubdtype(raw_y.dtype, np.integer):
        raise ValueError(
            f"y_true must contain integer class labels, got dtype {raw_y.dtype}."
        )
    if raw_y.shape[0] != logits_np.shape[0]:
        raise ValueError(
            f"Length mismatch between logits ({logits_np.shape[0]}) and y_true ({raw_y.shape[0]})."
        )

    y_np = np.ascontiguousarray(raw_y, dtype=np.int64)
    return logits_np, y_np


__all__ = [
    "from_sklearn_cv",
    "from_mne_epochs",
    "from_torch_logits",
]
