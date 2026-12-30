"""Optional lightweight framework adapters (scikit-learn, MNE-Python, PyTorch).

All optional third-party libraries are imported strictly lazily *inside* their
respective adapter functions so core ``eeg-leakguard`` imports remain limited
to ``numpy``, ``scipy``, and the Python standard library.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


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
    """
    raise NotImplementedError("from_sklearn_cv will be implemented in Stage 1.")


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
    """
    raise NotImplementedError("from_mne_epochs will be implemented in Stage 1.")


def from_torch_logits(
    logits: Any,
    y_true: Any | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Detach and convert PyTorch logit (and optional label) tensors to NumPy arrays.

    ``torch`` is imported lazily inside this function; tensors on GPU or
    requiring gradients are safely detached and moved to CPU.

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
        (with ``y_np`` as ``int64``) when ``y_true`` is provided.
    """
    raise NotImplementedError("from_torch_logits will be implemented in Stage 1.")


__all__ = [
    "from_sklearn_cv",
    "from_mne_epochs",
    "from_torch_logits",
]
