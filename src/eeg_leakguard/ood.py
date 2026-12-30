"""Train-only Out-of-Distribution (OOD) detection auditing.

All scorers in this module adhere to two strict invariants:
1. ``score_direction = "higher_is_ood"``: larger scalar scores indicate greater
   OOD likelihood.
2. ``fit_split = "train"``: all distributional parameters (means, regularized
   precision matrices, kNN reference banks) are fit strictly on ID training data.

Metric evaluation uses exact tie-aware Mann-Whitney AUROC, exact step-function
AUPRC (OOD positive), and ``fpr_ood_at_95_tpr_id`` for ``FPR@95TPR``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from eeg_leakguard.schema import OODAuditResult


def compute_ood_metrics(
    id_scores: ArrayLike,
    ood_scores: ArrayLike,
    *,
    tpr_level: float = 0.95,
) -> dict[str, Any]:
    """Compute exact OOD detection metrics under ``higher_is_ood`` convention.

    Parameters
    ----------
    id_scores : ArrayLike
        1D finite numeric OOD scores on in-distribution test samples.
    ood_scores : ArrayLike
        1D finite numeric OOD scores on out-of-distribution test samples.
    tpr_level : float, default=0.95
        Target in-distribution True Positive Rate (fraction of ID test samples
        accepted with ``score <= threshold``) used to define ``FPR@95TPR``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``auroc``, ``auprc``, ``fpr_at_95_tpr``,
        ``threshold_at_95_tpr``, ``id_score_stats``, and ``ood_score_stats``.
    """
    raise NotImplementedError("compute_ood_metrics will be implemented in Stage 1.")


class MSPScorer:
    """Maximum Softmax Probability OOD scorer (``1 - max_c p_c``, higher is OOD).

    Parameters
    ----------
    input_type : {"logits", "probs"}, default="logits"
        Whether inputs passed to :meth:`score` are raw logits or normalized
        class probabilities.
    temperature : float, default=1.0
        Positive temperature applied when ``input_type="logits"``.
    """

    def __init__(
        self,
        *,
        input_type: Literal["logits", "probs"] = "logits",
        temperature: float = 1.0,
    ) -> None:
        if input_type not in ("logits", "probs"):
            raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}.")
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive.")
        self.input_type = input_type
        self.temperature = float(temperature)
        self.n_train_: int = 0
        self.feature_dim_: int | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        X_train: ArrayLike | None = None,
        y_train: ArrayLike | None = None,
    ) -> MSPScorer:
        """Validate optional ID training reference metadata (MSP is parameter-free)."""
        raise NotImplementedError("MSPScorer.fit will be implemented in Stage 1.")

    def score(self, X: ArrayLike) -> np.ndarray:
        """Compute ``1 - max_c softmax(X / T)_c`` (or ``1 - max_c X_c`` for probs).

        Parameters
        ----------
        X : ArrayLike
            2D array of shape ``(N, C)`` (or 1D binary logits/probs of shape ``(N,)``).

        Returns
        -------
        np.ndarray
            1D ``float64`` array of shape ``(N,)`` in ``[0, 1]`` (``higher_is_ood``).
        """
        raise NotImplementedError("MSPScorer.score will be implemented in Stage 1.")


class MahalanobisScorer:
    """Regularized Mahalanobis OOD scorer safe for singular and ``p > n`` regimes.

    Supports analytical Ledoit-Wolf shrinkage toward a scaled identity target
    ``mu_tr * I_p`` (Ledoit & Wolf, 2004) and fixed diagonal ridge regularization
    ``S + eps * I_p``. Fits strictly on ID training representations.

    Parameters
    ----------
    covariance_method : {"ledoit_wolf", "ridge"}, default="ledoit_wolf"
        Covariance regularization estimator.
    shrinkage : float | None, optional
        Optional manual shrinkage intensity in ``[0, 1]`` overriding the
        analytical Ledoit-Wolf estimate when ``covariance_method="ledoit_wolf"``.
    ridge_eps : float, default=1e-4
        Positive diagonal regularization added for ``covariance_method="ridge"``
        and as numerical jitter fallback for degenerate zero-variance features.
    class_conditional : bool, default=True
        If ``True`` and ``y_train`` is provided to :meth:`fit`, estimate per-class
        means with a tied regularized covariance matrix and score samples by
        minimum Mahalanobis distance across classes. Otherwise use pooled mean.
    """

    def __init__(
        self,
        *,
        covariance_method: Literal["ledoit_wolf", "ridge"] = "ledoit_wolf",
        shrinkage: float | None = None,
        ridge_eps: float = 1e-4,
        class_conditional: bool = True,
    ) -> None:
        if covariance_method not in ("ledoit_wolf", "ridge"):
            raise ValueError(
                f"covariance_method must be 'ledoit_wolf' or 'ridge', got {covariance_method!r}."
            )
        if shrinkage is not None and not (0.0 <= shrinkage <= 1.0):
            raise ValueError("shrinkage must lie in [0.0, 1.0].")
        if ridge_eps <= 0.0:
            raise ValueError("ridge_eps must be strictly positive.")
        self.covariance_method = covariance_method
        self.shrinkage = shrinkage
        self.ridge_eps = float(ridge_eps)
        self.class_conditional = bool(class_conditional)
        self.shrinkage_alpha_: float | None = None
        self.feature_dim_: int | None = None
        self.n_train_: int = 0
        self.is_fitted_: bool = False

    def fit(
        self,
        X_train: ArrayLike,
        y_train: ArrayLike | None = None,
    ) -> MahalanobisScorer:
        """Fit class/pooled means and regularized precision strictly on ID train data.

        Parameters
        ----------
        X_train : ArrayLike
            2D array of ID training features/embeddings of shape ``(n_train, p)``.
        y_train : ArrayLike | None, optional
            Optional 1D integer class labels of shape ``(n_train,)``.

        Returns
        -------
        MahalanobisScorer
            Fitted scorer instance.
        """
        raise NotImplementedError("MahalanobisScorer.fit will be implemented in Stage 1.")

    def score(self, X: ArrayLike) -> np.ndarray:
        """Compute minimum Mahalanobis distance to fitted ID mean(s).

        Parameters
        ----------
        X : ArrayLike
            2D array of shape ``(N, p)``.

        Returns
        -------
        np.ndarray
            1D non-negative ``float64`` array of shape ``(N,)`` (``higher_is_ood``).
        """
        raise NotImplementedError("MahalanobisScorer.score will be implemented in Stage 1.")


class KNNScorer:
    """Non-parametric k-th nearest-neighbor distance OOD scorer.

    Computes the distance from each test embedding to its ``k``-th nearest
    neighbor in the ID training reference bank (``higher_is_ood``).

    Parameters
    ----------
    k : int, default=10
        Neighbor rank (``>= 1``). Clamped to ``n_train`` with a warning if
        ``k > n_train``.
    metric : {"l2", "cosine"}, default="l2"
        Distance metric (Euclidean ``"l2"`` or cosine distance ``1 - cos_sim``).
    normalize : bool, default=True
        L2-normalize embeddings per row prior to distance computation (always
        enforced when ``metric="cosine"``).
    """

    def __init__(
        self,
        *,
        k: int = 10,
        metric: Literal["l2", "cosine"] = "l2",
        normalize: bool = True,
    ) -> None:
        if k < 1:
            raise ValueError("k must be an integer >= 1.")
        if metric not in ("l2", "cosine"):
            raise ValueError(f"metric must be 'l2' or 'cosine', got {metric!r}.")
        self.k = int(k)
        self.metric = metric
        self.normalize = bool(normalize)
        self.k_effective_: int | None = None
        self.feature_dim_: int | None = None
        self.n_train_: int = 0
        self.is_fitted_: bool = False

    def fit(
        self,
        X_train: ArrayLike,
        y_train: ArrayLike | None = None,
    ) -> KNNScorer:
        """Store ID training reference embeddings strictly from ``X_train``."""
        raise NotImplementedError("KNNScorer.fit will be implemented in Stage 1.")

    def score(self, X: ArrayLike) -> np.ndarray:
        """Compute distance to the ``k``-th nearest ID training embedding.

        Parameters
        ----------
        X : ArrayLike
            2D array of shape ``(N, p)``.

        Returns
        -------
        np.ndarray
            1D non-negative ``float64`` array of shape ``(N,)`` (``higher_is_ood``).
        """
        raise NotImplementedError("KNNScorer.score will be implemented in Stage 1.")


def audit_ood(
    *,
    method: Literal["msp", "mahalanobis", "knn"] = "mahalanobis",
    X_id_test: ArrayLike,
    X_ood_test: ArrayLike,
    X_train: ArrayLike | None = None,
    y_train: ArrayLike | None = None,
    msp_input_type: Literal["logits", "probs"] = "logits",
    msp_temperature: float = 1.0,
    covariance_method: Literal["ledoit_wolf", "ridge"] = "ledoit_wolf",
    shrinkage: float | None = None,
    ridge_eps: float = 1e-4,
    class_conditional: bool = True,
    k: int = 10,
    knn_metric: Literal["l2", "cosine"] = "l2",
    knn_normalize: bool = True,
    min_auroc: float | None = None,
    max_fpr95: float | None = None,
) -> OODAuditResult:
    """Fit an OOD detector strictly on ID training data and audit ID vs OOD test splits.

    Parameters
    ----------
    method : {"msp", "mahalanobis", "knn"}, default="mahalanobis"
        OOD scoring algorithm.
    X_id_test : ArrayLike
        In-distribution test logits/probs (``msp``) or feature embeddings
        (``mahalanobis``, ``knn``).
    X_ood_test : ArrayLike
        Out-of-distribution test logits/probs or feature embeddings with matching
        feature dimension.
    X_train : ArrayLike | None, optional
        In-distribution training embeddings (required for ``mahalanobis`` and
        ``knn``; optional for ``msp``).
    y_train : ArrayLike | None, optional
        Optional ID training class labels (used by class-conditional Mahalanobis).
    msp_input_type : {"logits", "probs"}, default="logits"
        Input representation when ``method="msp"``.
    msp_temperature : float, default=1.0
        Softmax temperature when ``method="msp"`` and ``msp_input_type="logits"``.
    covariance_method : {"ledoit_wolf", "ridge"}, default="ledoit_wolf"
        Covariance estimator when ``method="mahalanobis"``.
    shrinkage : float | None, optional
        Optional manual Ledoit-Wolf shrinkage override in ``[0, 1]``.
    ridge_eps : float, default=1e-4
        Ridge diagonal loading / numerical jitter floor for Mahalanobis.
    class_conditional : bool, default=True
        Use per-class means with shared covariance when ``y_train`` is provided.
    k : int, default=10
        Neighbor rank when ``method="knn"``.
    knn_metric : {"l2", "cosine"}, default="l2"
        Distance metric when ``method="knn"``.
    knn_normalize : bool, default=True
        L2-normalize rows prior to kNN distance calculation.
    min_auroc : float | None, optional
        Optional quality threshold; emits ``quality`` ``ERROR`` if ``auroc < min_auroc``.
    max_fpr95 : float | None, optional
        Optional quality threshold; emits ``quality`` ``ERROR`` if
        ``fpr_at_95_tpr > max_fpr95``.

    Returns
    -------
    OODAuditResult
        Structured OOD detection audit result.
    """
    raise NotImplementedError("audit_ood will be implemented in Stage 1.")


__all__ = [
    "audit_ood",
    "compute_ood_metrics",
    "MSPScorer",
    "MahalanobisScorer",
    "KNNScorer",
]
