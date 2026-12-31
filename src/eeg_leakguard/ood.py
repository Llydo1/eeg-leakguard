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

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from eeg_leakguard._validation import (
    resolve_module_status as _resolve_module_status,
)
from eeg_leakguard._validation import (
    softmax as _softmax,
)
from eeg_leakguard._validation import (
    validate_1d_categorical as _validate_1d_categorical,
)
from eeg_leakguard._validation import (
    validate_and_promote_logits as _validate_and_promote_logits,
)
from eeg_leakguard._validation import (
    validate_and_promote_probs as _validate_and_promote_probs,
)
from eeg_leakguard._validation import (
    validate_finite_float as _validate_finite_float,
)
from eeg_leakguard._validation import (
    validate_int_labels as _validate_int_labels,
)
from eeg_leakguard.schema import Finding, OODAuditResult, Severity

_ZERO_VAR_TRACE_EPS: float = 1e-12
_LW_DELTA_EPS: float = 1e-15
_KNN_TARGET_CHUNK_ELEMENTS: int = 2_000_000
_MAX_EXACT_MATCH_ELEMENTS: int = 2_000_000
_SCALE_DISPARITY_THRESHOLD: float = 1e3
_FLOAT64_EPS: float = float(np.finfo(np.float64).eps)
_GEMM_ERR_FACTOR: float = 64.0
_GEMM_SAFE_MAG_RATIO: float = 1e100
_GEMM_REFINE_REL_SQ_TOL: float = 1e-10


def _safe_row_norms(diff: np.ndarray) -> np.ndarray:
    """Compute row-wise Euclidean norms without overflow/underflow at extreme scales."""
    max_abs = np.max(np.abs(diff), axis=1)
    safe_max = np.where(max_abs > 0.0, max_abs, 1.0)
    scaled = diff / safe_max[:, None]
    return np.where(max_abs > 0.0, max_abs * np.linalg.norm(scaled, axis=1), 0.0)


def _prepare_gemm_ref(
    X_ref: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None]:
    """Center and scale ``X_ref`` for cancellation-resistant GEMM L2 distances.

    Returns ``(mu, scale, ref_scaled, ref_norm_sq)``. ``ref_scaled`` is ``None``
    when centering overflows float64 (caller should fall back to ``cdist``);
    ``scale == 0.0`` with non-``None`` ``ref_scaled`` indicates all reference
    rows are identical to ``mu``.
    """
    mu = np.mean(X_ref, axis=0)
    if not np.all(np.isfinite(mu)):
        return mu, 0.0, None, None
    ref_c = X_ref - mu
    if not np.all(np.isfinite(ref_c)):
        return mu, 0.0, None, None
    scale = float(np.max(np.abs(ref_c)))
    if scale == 0.0:
        return mu, 0.0, np.empty((0, 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    ref_c /= scale
    ref_norm_sq = np.sum(ref_c * ref_c, axis=1)
    return mu, scale, ref_c, ref_norm_sq


def _count_exact_1nn_matches(
    X_train: ArrayLike,
    X_id_test: ArrayLike,
    *,
    tol: float = 1e-12,
) -> tuple[int, float] | None:
    """Count ID test rows matching a training row at 1-NN distance <= ``tol``.

    Uses chunked mean-centered, scale-normalized BLAS GEMM with exact
    ``np.linalg.norm`` verification on candidate pairs so exact-match distance
    is exact to machine precision even at Volt-scale (``1e-6``) or large-offset
    (``1e+6``) inputs.

    Returns ``None`` when ``n_train * n_id_test`` exceeds ``2_000_000`` to keep
    runtime and memory bounded on very large datasets.
    """
    X_tr = _validate_features_2d(X_train, name="X_train")
    X_id = _validate_features_2d(X_id_test, name="X_id_test")
    n_train = int(X_tr.shape[0])
    n_id = int(X_id.shape[0])
    if n_train * n_id > _MAX_EXACT_MATCH_ELEMENTS:
        return None
    if X_tr.shape[1] != X_id.shape[1]:
        return None

    # Scale tolerance by feature variation (peak-to-peak range) rather than max|X|
    # so large DC offsets (e.g. 1e16 + signal) do not inflate exact-match tolerance.
    raw_ptp = float(np.max(np.ptp(X_tr, axis=0)))
    ptp_scale = raw_ptp if (math.isfinite(raw_ptp) and raw_ptp > 0.0) else 1.0
    eff_tol = tol * ptp_scale
    if not math.isfinite(eff_tol):
        eff_tol = 0.0

    mu, tr_scale, tr_s, tr_norm_sq = _prepare_gemm_ref(X_tr)
    if tr_s is not None and tr_scale == 0.0:
        dists = np.linalg.norm(X_id - mu, axis=1)
        n_matches = int(np.sum(dists <= eff_tol))
        return n_matches, float(n_matches) / float(n_id)

    n_features = int(X_tr.shape[1])
    eff_tol_s = (eff_tol / tr_scale) if (tr_s is not None and tr_scale > 0.0) else math.inf
    eff_tol_sq_s = eff_tol_s * eff_tol_s if math.isfinite(eff_tol_s) else math.inf
    use_gemm = tr_s is not None and tr_norm_sq is not None and math.isfinite(eff_tol_sq_s)
    max_tr_norm_sq = float(np.max(tr_norm_sq)) if use_gemm else 0.0
    err_coeff = _GEMM_ERR_FACTOR * float(n_features) * _FLOAT64_EPS

    chunk_size = max(1, min(n_id, max(64, _KNN_TARGET_CHUNK_ELEMENTS // n_train)))
    n_matches = 0
    for start in range(0, n_id, chunk_size):
        stop = min(start + chunk_size, n_id)
        block = X_id[start:stop]
        if use_gemm:
            assert tr_s is not None and tr_norm_sq is not None
            b_c = block - mu
            if (
                np.all(np.isfinite(b_c))
                and float(np.max(np.abs(b_c))) <= tr_scale * _GEMM_SAFE_MAG_RATIO
            ):
                b_c /= tr_scale
                b_norm_sq = np.sum(b_c * b_c, axis=1)
                sq_dists = b_c @ tr_s.T
                sq_dists *= -2.0
                sq_dists += tr_norm_sq
                min_cols = np.argmin(sq_dists, axis=1)
                exact_min = _safe_row_norms(block - X_tr[min_cols])
                matched = exact_min <= eff_tol

                # Verify any other candidate within the GEMM rounding-error bound
                # in case floating-point noise swapped argmin away from an exact match.
                row_idx = np.arange(block.shape[0])
                row_min = sq_dists[row_idx, min_cols]
                err_row = err_coeff * (b_norm_sq + max_tr_norm_sq)
                row_upper = eff_tol_sq_s - b_norm_sq + err_row
                suspect_rows = np.flatnonzero((~matched) & (row_min <= row_upper))
                for r in suspect_rows:
                    cols = np.flatnonzero(sq_dists[r] <= row_upper[r])
                    if cols.size > 0 and np.any(
                        _safe_row_norms(block[r] - X_tr[cols]) <= eff_tol
                    ):
                        matched[r] = True

                n_matches += int(np.sum(matched))
                continue

        dists = cdist(block, X_tr, metric="euclidean")
        min_dists = np.min(dists, axis=1)
        n_matches += int(np.sum(min_dists <= eff_tol))

    return n_matches, float(n_matches) / float(n_id)


def _validate_1d_scores(scores: ArrayLike, *, name: str) -> np.ndarray:
    """Validate a 1D non-empty finite numeric score vector."""
    arr = np.asarray(scores)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}.")
    arr_f = arr.astype(np.float64, copy=False)
    if arr_f.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr_f.shape}.")
    if arr_f.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr_f


def _validate_features_2d(X: ArrayLike, *, name: str) -> np.ndarray:
    """Validate a 2D non-empty finite numeric feature matrix of shape ``(N, p)``."""
    arr = np.asarray(X)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric array, got dtype {arr.dtype}.")
    arr_f = arr.astype(np.float64, copy=False)
    if arr_f.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (N, p), got shape {arr_f.shape}.")
    if arr_f.shape[0] == 0 or arr_f.shape[1] == 0:
        raise ValueError(
            f"{name} must be non-empty with shape (N >= 1, p >= 1), got {arr_f.shape}."
        )
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr_f


def _validate_train_labels(y_train: ArrayLike, *, n_samples: int) -> np.ndarray:
    """Validate optional 1D integer training labels of length ``n_samples``."""
    return _validate_int_labels(
        y_train, name="y_train", expected_len=n_samples, allow_negative=True
    )


def _validate_msp_input(
    X: ArrayLike,
    *,
    input_type: Literal["logits", "probs"],
    name: str = "X",
) -> np.ndarray:
    """Validate MSP logits or probabilities and promote 1D binary inputs to ``(N, 2)``."""
    if input_type == "logits":
        return _validate_and_promote_logits(X, name=name)
    return _validate_and_promote_probs(X, name=name)


def _score_summary_stats(scores: np.ndarray) -> dict[str, float]:
    """Compute descriptive summary statistics for a 1D finite score vector."""
    return {
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=0)),
        "median": float(np.median(scores)),
        "q95": float(np.quantile(scores, 0.95)),
    }


def _safe_col_mean(X: np.ndarray) -> np.ndarray:
    """Compute column means without float64 overflow near ``1e308``."""
    col_max = np.max(np.abs(X), axis=0)
    safe_max = np.where(col_max > 0.0, col_max, 1.0)
    return np.mean(X / safe_max[None, :], axis=0) * safe_max


def _maybe_normalize_rows(X: np.ndarray, *, do_normalize: bool) -> tuple[np.ndarray, int]:
    """Optionally L2-normalize rows overflow-safely while keeping zero-norm rows at zero."""
    if not do_normalize:
        return X.copy(), 0
    max_abs = np.max(np.abs(X), axis=1, keepdims=True)
    zero_mask = max_abs[:, 0] == 0.0
    n_zero = int(np.sum(zero_mask))
    safe_max = np.where(max_abs > 0.0, max_abs, 1.0)
    scaled = X / safe_max
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = scaled / safe_norms
    return normalized, n_zero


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
    tpr = _validate_finite_float(
        tpr_level, name="tpr_level", maximum=1.0, strictly_positive=True
    )
    s_id = _validate_1d_scores(id_scores, name="id_scores")
    s_ood = _validate_1d_scores(ood_scores, name="ood_scores")

    n_id = int(s_id.size)
    n_ood = int(s_ood.size)

    # Exact tie-aware Mann-Whitney U AUROC (OOD positive, higher_is_ood)
    all_scores = np.concatenate((s_id, s_ood))
    ranks = rankdata(all_scores, method="average")
    ood_rank_sum = float(np.sum(ranks[n_id:]))
    u_stat = ood_rank_sum - (n_ood * (n_ood + 1)) / 2.0
    auroc = float(np.clip(u_stat / (n_id * n_ood), 0.0, 1.0))

    # Exact step-function Average Precision (AUPRC) over unique descending thresholds
    all_labels = np.concatenate(
        (np.zeros(n_id, dtype=np.int64), np.ones(n_ood, dtype=np.int64))
    )
    order = np.argsort(-all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    sorted_labels = all_labels[order]

    cum_tp = np.cumsum(sorted_labels, dtype=np.float64)
    cum_total = np.arange(1, sorted_labels.size + 1, dtype=np.float64)
    distinct_mask = np.empty(sorted_scores.size, dtype=bool)
    distinct_mask[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    distinct_mask[-1] = True

    tp = cum_tp[distinct_mask]
    total = cum_total[distinct_mask]
    rec = tp / float(n_ood)
    prec = tp / total
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    auprc = float(np.clip(np.sum((rec - rec_prev) * prec), 0.0, 1.0))

    # Exact FPR@95TPR under fpr_ood_at_95_tpr_id (non-strict <= tau_95 tie policy)
    sorted_id = np.sort(s_id)
    k_95 = min(max(int(math.ceil(tpr * n_id)), 1), n_id)
    tau_95 = float(sorted_id[k_95 - 1])
    fpr_at_95_tpr = float(np.mean(s_ood <= tau_95))
    effective_tpr = float(k_95) / float(n_id)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_95_tpr": fpr_at_95_tpr,
        "threshold_at_95_tpr": tau_95,
        "effective_tpr_at_threshold": effective_tpr,
        "id_score_stats": _score_summary_stats(s_id),
        "ood_score_stats": _score_summary_stats(s_ood),
    }


class MSPScorer:
    """Maximum Softmax Probability OOD scorer (Hendrycks & Gimpel, 2017).

    Scores samples as ``1 - max_c p_c`` under the ``higher_is_ood`` convention.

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
        temp = _validate_finite_float(temperature, name="temperature", strictly_positive=True)
        self.input_type = input_type
        self.temperature = temp
        self.n_train_: int = 0
        self.feature_dim_: int | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        X_train: ArrayLike | None = None,
        y_train: ArrayLike | None = None,
    ) -> MSPScorer:
        """Validate optional ID training reference metadata (MSP is parameter-free)."""
        if X_train is not None:
            X_2d = _validate_msp_input(X_train, input_type=self.input_type, name="X_train")
            if y_train is not None:
                _validate_train_labels(y_train, n_samples=X_2d.shape[0])
            self.n_train_ = int(X_2d.shape[0])
            self.feature_dim_ = int(X_2d.shape[1])
        else:
            self.n_train_ = 0
            self.feature_dim_ = None
        self.is_fitted_ = True
        return self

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
        X_2d = _validate_msp_input(X, input_type=self.input_type, name="X")
        if self.feature_dim_ is not None and X_2d.shape[1] != self.feature_dim_:
            raise ValueError(
                f"Expected input with {self.feature_dim_} classes (matching fit), "
                f"got {X_2d.shape[1]}."
            )
        probs = (
            _softmax(X_2d, temperature=self.temperature)
            if self.input_type == "logits"
            else X_2d
        )
        return np.clip(1.0 - np.max(probs, axis=1), 0.0, 1.0).astype(np.float64)


class MahalanobisScorer:
    """Regularized Mahalanobis OOD scorer (Lee et al., 2018; Ledoit & Wolf, 2004).

    Safe for singular and ``p > n`` regimes. Supports analytical Ledoit-Wolf
    shrinkage toward a scaled identity target ``mu_tr * I_p`` (Ledoit & Wolf,
    2004) and fixed diagonal ridge regularization ``S + eps * I_p`` for
    class-conditional or pooled Mahalanobis distance scoring (Lee et al., 2018).
    Fits strictly on ID training representations.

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
    standardize : bool, default=False
        If ``True``, apply train-only per-feature z-score standardization prior
        to covariance estimation (recommended for heterogeneous-unit features such
        as Volt-scale amplitudes mixed with log-bandpower).
    """

    def __init__(
        self,
        *,
        covariance_method: Literal["ledoit_wolf", "ridge"] = "ledoit_wolf",
        shrinkage: float | None = None,
        ridge_eps: float = 1e-4,
        class_conditional: bool = True,
        standardize: bool = False,
    ) -> None:
        if covariance_method not in ("ledoit_wolf", "ridge"):
            raise ValueError(
                f"covariance_method must be 'ledoit_wolf' or 'ridge', got {covariance_method!r}."
            )
        shrink_val = (
            None
            if shrinkage is None
            else _validate_finite_float(
                shrinkage, name="shrinkage", minimum=0.0, maximum=1.0
            )
        )
        eps_val = _validate_finite_float(ridge_eps, name="ridge_eps", strictly_positive=True)
        self.covariance_method = covariance_method
        self.shrinkage = shrink_val
        self.ridge_eps = eps_val
        self.class_conditional = bool(class_conditional)
        self.standardize = bool(standardize)

        self.shrinkage_alpha_: float | None = None
        self.feature_dim_: int | None = None
        self.n_train_: int = 0
        self.is_fitted_: bool = False
        self.classes_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None
        self.jitter_applied_: bool = False
        self.eigh_fallback_used_: bool = False
        self.warnings_: list[dict[str, Any]] = []
        self._cho_factor: tuple[np.ndarray, bool] | None = None
        self._eigh_vecs: np.ndarray | None = None
        self._eigh_inv_vals: np.ndarray | None = None
        self._scale: float = 1.0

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
        X_raw = _validate_features_2d(X_train, name="X_train")
        n_train, p = X_raw.shape

        warnings_list: list[dict[str, Any]] = []
        jitter_applied = False
        eigh_fallback_used = False

        y = _validate_train_labels(y_train, n_samples=n_train) if y_train is not None else None

        # Detect heterogeneous feature scales (compute overflow-safely by per-column max abs)
        raw_col_max = np.max(np.abs(X_raw), axis=0)
        safe_col_max = np.where(raw_col_max > 0.0, raw_col_max, 1.0)
        scaled_for_std = X_raw / safe_col_max[None, :]
        unit_std = np.std(scaled_for_std, axis=0, ddof=0)
        nonzero_std_mask = unit_std > 1e-15
        raw_std = unit_std * safe_col_max

        feature_mean: np.ndarray | None = None
        feature_std: np.ndarray | None = None
        if self.standardize:
            feature_mean = _safe_col_mean(X_raw)
            feature_std = np.where(nonzero_std_mask, raw_std, 1.0)
            X = (X_raw - feature_mean[None, :]) / feature_std[None, :]
        else:
            X = X_raw
            if p >= 2 and int(np.count_nonzero(nonzero_std_mask)) >= 2:
                nz_stds = raw_std[nonzero_std_mask]
                max_std = float(np.max(nz_stds))
                min_std = float(np.min(nz_stds))
                if min_std > 0.0:
                    ratio = max_std / min_std
                    if ratio > _SCALE_DISPARITY_THRESHOLD:
                        warnings_list.append(
                            {
                                "code": "OOD_FEATURE_SCALE_DISPARITY",
                                "message": (
                                    f"Training feature standard deviations span a ratio of "
                                    f"{ratio:.2e} (max={max_std:.3e}, min_nonzero={min_std:.3e}); "
                                    "unstandardized Mahalanobis shrinkage can suppress small-unit "
                                    "features. Consider MahalanobisScorer(standardize=True)."
                                ),
                                "details": {
                                    "max_feature_std": max_std,
                                    "min_nonzero_feature_std": min_std,
                                    "scale_ratio": ratio,
                                    "threshold": _SCALE_DISPARITY_THRESHOLD,
                                },
                            }
                        )

        if self.class_conditional and y is not None:
            classes = np.unique(y)
            means = np.empty((classes.size, p), dtype=np.float64)
            residuals = np.empty_like(X, dtype=np.float64)
            for idx, cls_val in enumerate(classes):
                mask = y == cls_val
                mu_c = _safe_col_mean(X[mask])
                means[idx] = mu_c
                residuals[mask] = X[mask] - mu_c
        else:
            classes = None
            mu = _safe_col_mean(X)
            means = mu[None, :]
            residuals = X - mu

        scale = 1.0
        solve_jitter = self.ridge_eps
        x_max_abs = float(np.max(np.abs(X)))
        res_max_abs = float(np.max(np.abs(residuals)))

        if self.covariance_method == "ledoit_wolf":
            # Scale-invariant analytical Ledoit-Wolf shrinkage on dimensionless R / scale.
            # Prevents underflow on Volt-scale EEG (~1e-6 V) and overflow on huge scales (~1e100).
            is_zero_var = res_max_abs == 0.0 or (
                x_max_abs > 0.0 and res_max_abs <= 1e-15 * x_max_abs
            )
            if is_zero_var:
                shrinkage_alpha: float | None = (
                    float(self.shrinkage) if self.shrinkage is not None else 1.0
                )
                scale = 1.0
                solve_jitter = self.ridge_eps
                sigma_scaled = np.eye(p, dtype=np.float64) * self.ridge_eps
                jitter_applied = True
                warnings_list.append(
                    {
                        "code": "OOD_MAHALANOBIS_JITTER_APPLIED",
                        "message": (
                            f"Training covariance trace/dim (0.000e+00) <= "
                            f"{_ZERO_VAR_TRACE_EPS:.1e} (near-zero-variance features); "
                            f"added ridge_eps={self.ridge_eps:.3e} diagonal jitter."
                        ),
                        "details": {
                            "reason": "zero_variance_features",
                            "mu_tr": 0.0,
                            "ridge_eps": self.ridge_eps,
                        },
                    }
                )
            else:
                scale = res_max_abs
                r_scaled = residuals / scale
                s_scaled = (r_scaled.T @ r_scaled) / float(n_train)
                s_scaled = 0.5 * (s_scaled + s_scaled.T)
                mu_tr_scaled = float(np.trace(s_scaled)) / float(p)
                s_frob_sq_scaled = float(np.sum(s_scaled * s_scaled))
                diff_scaled = s_scaled.copy()
                diff_scaled.flat[:: p + 1] -= mu_tr_scaled
                delta_sq_scaled = float(np.sum(diff_scaled * diff_scaled))

                if self.shrinkage is not None:
                    alpha = float(self.shrinkage)
                else:
                    # Analytical Ledoit-Wolf shrinkage toward mu_tr * I_p:
                    # beta^2 = (1 / n^2) sum_i ||R_i R_i^T - S||_F^2
                    #        = (1 / n^2) sum_i ||R_i||_2^4 - (1 / n) ||S||_F^2
                    row_norm_sq_scaled = np.sum(r_scaled * r_scaled, axis=1)
                    beta_sq_scaled = max(
                        0.0,
                        float(np.sum(row_norm_sq_scaled * row_norm_sq_scaled))
                        / float(n_train * n_train)
                        - s_frob_sq_scaled / float(n_train),
                    )
                    if delta_sq_scaled <= _LW_DELTA_EPS:
                        alpha = 1.0
                    else:
                        alpha = float(
                            np.clip(
                                min(beta_sq_scaled, delta_sq_scaled) / delta_sq_scaled,
                                0.0,
                                1.0,
                            )
                        )

                shrinkage_alpha = alpha
                sigma_scaled = (1.0 - alpha) * s_scaled
                sigma_scaled.flat[:: p + 1] += alpha * mu_tr_scaled
                sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)
                solve_jitter = self.ridge_eps
        else:
            shrinkage_alpha = None
            # Scale residuals before R^T R when magnitudes are very small or very large
            # to avoid underflow on Volt-scale EEG (~1e-6 V) and float64 overflow at ~1e155.
            if res_max_abs == 0.0:
                scale = 1.0
                mu_tr = 0.0
                solve_jitter = self.ridge_eps
                sigma_scaled = np.eye(p, dtype=np.float64) * self.ridge_eps
            elif res_max_abs > 1e8:
                scale = res_max_abs
                r_scaled = residuals / scale
                s_scaled = (r_scaled.T @ r_scaled) / float(n_train)
                s_scaled = 0.5 * (s_scaled + s_scaled.T)
                mu_tr_scaled = float(np.trace(s_scaled)) / float(p)
                scale_sq = scale * scale
                if math.isfinite(scale_sq) and scale_sq > 0.0:
                    mu_tr = mu_tr_scaled * scale_sq
                    scaled_eps = self.ridge_eps / scale_sq
                else:
                    mu_tr = math.inf if mu_tr_scaled > 0.0 else 0.0
                    scaled_eps = 0.0
                solve_jitter = scaled_eps if scaled_eps > 0.0 else _ZERO_VAR_TRACE_EPS
                sigma_scaled = s_scaled.copy()
                if scaled_eps > 0.0:
                    sigma_scaled.flat[:: p + 1] += scaled_eps
                sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)
            else:
                S = (residuals.T @ residuals) / float(n_train)
                S = 0.5 * (S + S.T)
                mu_tr = float(np.trace(S)) / float(p)
                scale_sq = res_max_abs * res_max_abs
                use_scaled_ridge = (
                    0.0 < mu_tr < 1e-8
                    and math.isfinite(scale_sq)
                    and scale_sq > 0.0
                    and math.isfinite(self.ridge_eps / scale_sq)
                )
                if use_scaled_ridge:
                    scale = res_max_abs
                    r_scaled = residuals / scale
                    s_scaled = (r_scaled.T @ r_scaled) / float(n_train)
                    s_scaled = 0.5 * (s_scaled + s_scaled.T)
                    solve_jitter = self.ridge_eps / scale_sq
                    sigma_scaled = s_scaled.copy()
                    sigma_scaled.flat[:: p + 1] += solve_jitter
                    sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)
                else:
                    scale = 1.0
                    solve_jitter = self.ridge_eps
                    sigma_scaled = S.copy()
                    sigma_scaled.flat[:: p + 1] += self.ridge_eps
                    sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)

            if mu_tr <= _ZERO_VAR_TRACE_EPS:
                warnings_list.append(
                    {
                        "code": "OOD_MAHALANOBIS_ZERO_VARIANCE",
                        "message": (
                            f"Training covariance trace/dim ({mu_tr:.3e}) <= "
                            f"{_ZERO_VAR_TRACE_EPS:.1e} (near-zero-variance features); "
                            f"relying on ridge_eps={self.ridge_eps:.3e} diagonal loading."
                        ),
                        "details": {
                            "reason": "zero_variance_features",
                            "mu_tr": mu_tr,
                            "ridge_eps": self.ridge_eps,
                        },
                    }
                )
            if math.isfinite(mu_tr) and mu_tr > 0.0 and self.ridge_eps > 10.0 * mu_tr:
                warnings_list.append(
                    {
                        "code": "OOD_RIDGE_SCALE_MISMATCH",
                        "message": (
                            f"ridge_eps ({self.ridge_eps:.3e}) exceeds 10 * mean feature variance "
                            f"({mu_tr:.3e}); Mahalanobis distances may be severely attenuated "
                            "(consider covariance_method='ledoit_wolf' or smaller ridge_eps)."
                        ),
                        "details": {
                            "mu_tr": mu_tr,
                            "ridge_eps": self.ridge_eps,
                            "ratio": float(self.ridge_eps / mu_tr),
                        },
                    }
                )

        # Cholesky factorization with diagonal jitter and eigh eigenvalue-floor fallback
        cho_fac: tuple[np.ndarray, bool] | None = None
        eigh_vecs: np.ndarray | None = None
        eigh_inv_vals: np.ndarray | None = None

        try:
            cho_fac = cho_factor(sigma_scaled, lower=True, check_finite=False)
        except LinAlgError:
            if not jitter_applied:
                sigma_scaled = sigma_scaled.copy()
                sigma_scaled.flat[:: p + 1] += solve_jitter
                sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)
                jitter_applied = True
                warnings_list.append(
                    {
                        "code": "OOD_MAHALANOBIS_JITTER_APPLIED",
                        "message": (
                            "Regularized covariance matrix was numerically non-SPD; "
                            f"added ridge_eps={self.ridge_eps:.3e} diagonal jitter."
                        ),
                        "details": {
                            "reason": "non_spd_covariance",
                            "ridge_eps": self.ridge_eps,
                            "scale": scale,
                        },
                    }
                )
            try:
                cho_fac = cho_factor(sigma_scaled, lower=True, check_finite=False)
            except LinAlgError:
                eigvals, eigvecs = np.linalg.eigh(sigma_scaled)
                min_eig = float(np.min(eigvals))
                eig_floor = max(solve_jitter, 1e-30)
                eigvals_floored = np.maximum(eigvals, eig_floor)
                eigh_vecs = eigvecs
                eigh_inv_vals = 1.0 / eigvals_floored
                sigma_scaled = (eigvecs * eigvals_floored) @ eigvecs.T
                sigma_scaled = 0.5 * (sigma_scaled + sigma_scaled.T)
                eigh_fallback_used = True
                warnings_list.append(
                    {
                        "code": "OOD_MAHALANOBIS_EIGH_FALLBACK",
                        "message": (
                            "Cholesky factorization failed even after jitter; used symmetric "
                            f"eigendecomposition with eigenvalue floor {eig_floor:.3e}."
                        ),
                        "details": {
                            "min_eigenvalue_before_floor": min_eig,
                            "eig_floor": eig_floor,
                            "ridge_eps": self.ridge_eps,
                            "scale": scale,
                        },
                    }
                )

        cov_out: np.ndarray | None
        if scale == 1.0:
            cov_out = sigma_scaled if np.all(np.isfinite(sigma_scaled)) else None
        else:
            scale_sq_out = scale * scale
            if math.isfinite(scale_sq_out):
                cand_cov = scale_sq_out * sigma_scaled
                cov_out = cand_cov if np.all(np.isfinite(cand_cov)) else None
            else:
                cov_out = None
        if cov_out is None:
            warnings_list.append(
                {
                    "code": "OOD_MAHALANOBIS_COV_OVERFLOW",
                    "message": (
                        f"Unscaled covariance overflowed float64 at feature scale "
                        f"{scale:.3e}; stored covariance_=None to avoid NaN/Inf. "
                        "score() remains exact using scaled precision solves."
                    ),
                    "details": {"scale": float(scale)},
                }
            )

        self.classes_ = classes
        self.means_ = means
        self.covariance_ = cov_out
        self.feature_mean_ = feature_mean
        self.feature_std_ = feature_std
        self.shrinkage_alpha_ = shrinkage_alpha
        self.feature_dim_ = int(p)
        self.n_train_ = int(n_train)
        self.jitter_applied_ = jitter_applied
        self.eigh_fallback_used_ = eigh_fallback_used
        self.warnings_ = warnings_list
        self._cho_factor = cho_fac
        self._eigh_vecs = eigh_vecs
        self._eigh_inv_vals = eigh_inv_vals
        self._scale = scale
        self.is_fitted_ = True
        return self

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
        if not self.is_fitted_ or self.means_ is None or self.feature_dim_ is None:
            raise RuntimeError("MahalanobisScorer must be fitted before calling score().")
        X_arr = _validate_features_2d(X, name="X")
        if X_arr.shape[1] != self.feature_dim_:
            raise ValueError(
                f"Expected X with {self.feature_dim_} features (matching fit), "
                f"got {X_arr.shape[1]}."
            )
        if self.standardize and self.feature_mean_ is not None and self.feature_std_ is not None:
            X_arr = (X_arr - self.feature_mean_[None, :]) / self.feature_std_[None, :]

        min_sq_dists = np.full(X_arr.shape[0], np.inf, dtype=np.float64)
        for mu_c in self.means_:
            if self._scale > 1e8:
                diff_scaled = (X_arr / self._scale) - (mu_c / self._scale)
            else:
                diff_scaled = (X_arr - mu_c) / self._scale
            if self._cho_factor is not None:
                solved = cho_solve(self._cho_factor, diff_scaled.T, check_finite=False)
                sq_dists = np.maximum(0.0, np.sum(diff_scaled.T * solved, axis=0))
            else:
                assert self._eigh_vecs is not None and self._eigh_inv_vals is not None
                proj = diff_scaled @ self._eigh_vecs
                sq_dists = np.maximum(
                    0.0, np.sum((proj * proj) * self._eigh_inv_vals[None, :], axis=1)
                )
            min_sq_dists = np.minimum(min_sq_dists, sq_dists)

        return np.sqrt(min_sq_dists).astype(np.float64)


class KNNScorer:
    """Non-parametric k-th nearest-neighbor distance OOD scorer (Sun et al., 2022).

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
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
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
        self.reference_bank_: np.ndarray | None = None
        self.k_clamped_: bool = False
        self.train_zero_norm_count_: int = 0
        self.warnings_: list[dict[str, Any]] = []

    def fit(
        self,
        X_train: ArrayLike,
        y_train: ArrayLike | None = None,
    ) -> KNNScorer:
        """Store ID training reference embeddings strictly from ``X_train``."""
        X = _validate_features_2d(X_train, name="X_train")
        n_train, p = X.shape
        if y_train is not None:
            _validate_train_labels(y_train, n_samples=n_train)

        do_normalize = self.normalize or (self.metric == "cosine")
        ref_bank, n_zero_train = _maybe_normalize_rows(X, do_normalize=do_normalize)

        warnings_list: list[dict[str, Any]] = []
        k_eff = min(self.k, n_train)
        k_clamped = self.k > n_train
        if k_clamped:
            warnings_list.append(
                {
                    "code": "OOD_KNN_K_CLAMPED",
                    "message": (
                        f"Requested k={self.k} exceeds n_train={n_train}; "
                        f"clamped k_effective to {k_eff}."
                    ),
                    "details": {
                        "requested_k": self.k,
                        "k_effective": k_eff,
                        "n_train": n_train,
                    },
                }
            )
        if n_zero_train > 0:
            warnings_list.append(
                {
                    "code": "OOD_KNN_ZERO_NORM_VECTORS",
                    "message": (
                        f"Encountered {n_zero_train} zero-norm vector(s) in X_train during "
                        "row normalization; retained as zero vectors without division by zero."
                    ),
                    "details": {"split": "train", "zero_norm_count": n_zero_train},
                }
            )

        self.reference_bank_ = ref_bank
        self.k_effective_ = int(k_eff)
        self.feature_dim_ = int(p)
        self.n_train_ = int(n_train)
        self.k_clamped_ = k_clamped
        self.train_zero_norm_count_ = n_zero_train
        self.warnings_ = warnings_list
        self.is_fitted_ = True
        return self

    def _score_with_diagnostics(self, X: ArrayLike) -> tuple[np.ndarray, int]:
        """Compute kNN distances and return ``(scores, n_zero_norm_rows)`` without mutation."""
        if (
            not self.is_fitted_
            or self.reference_bank_ is None
            or self.k_effective_ is None
            or self.feature_dim_ is None
        ):
            raise RuntimeError("KNNScorer must be fitted before calling score().")

        X_arr = _validate_features_2d(X, name="X")
        if X_arr.shape[1] != self.feature_dim_:
            raise ValueError(
                f"Expected X with {self.feature_dim_} features (matching fit), "
                f"got {X_arr.shape[1]}."
            )

        do_normalize = self.normalize or (self.metric == "cosine")
        if do_normalize:
            queries, n_zero_query = _maybe_normalize_rows(X_arr, do_normalize=True)
        else:
            queries, n_zero_query = X_arr, 0

        ref = self.reference_bank_
        n_query = queries.shape[0]
        n_features = self.feature_dim_
        k_eff = self.k_effective_
        k_idx = k_eff - 1
        k_largest_idx = self.n_train_ - k_eff
        chunk_size = max(1, min(n_query, max(64, _KNN_TARGET_CHUNK_ELEMENTS // self.n_train_)))
        scores = np.empty(n_query, dtype=np.float64)

        if self.metric == "cosine":
            for start in range(0, n_query, chunk_size):
                end = min(start + chunk_size, n_query)
                dots = queries[start:end] @ ref.T
                dots.partition(kth=k_largest_idx, axis=1)
                scores[start:end] = np.clip(1.0 - dots[:, k_largest_idx], 0.0, 2.0)
            return scores, n_zero_query

        # Unit-norm fast path: when all train and query rows have unit norm (no zero-norm rows)
        # and are not tightly clustered around a single direction, ||u - v||^2 = 2 - 2 u.v is
        # strictly decreasing in u.v, avoiding full-matrix scaling/offset passes.
        if do_normalize and self.train_zero_norm_count_ == 0 and n_zero_query == 0:
            ref_mean = np.mean(ref, axis=0)
            if float(np.sum(ref_mean * ref_mean)) < 0.5:
                unit_err = _GEMM_ERR_FACTOR * float(n_features) * _FLOAT64_EPS * 2.0
                for start in range(0, n_query, chunk_size):
                    end = min(start + chunk_size, n_query)
                    block = queries[start:end]
                    dots = block @ ref.T
                    dots.partition(kth=k_largest_idx, axis=1)
                    kth_dot = dots[:, k_largest_idx]
                    kth_sq = np.maximum(0.0, 2.0 - 2.0 * kth_dot)
                    scores[start:end] = np.sqrt(kth_sq)

                    suspect_rows = np.flatnonzero(
                        unit_err > _GEMM_REFINE_REL_SQ_TOL * np.maximum(kth_sq, 1e-300)
                    )
                    for r in suspect_rows:
                        row_dots = block[r] @ ref.T
                        cols = np.flatnonzero(row_dots >= kth_dot[r] - 2.0 * unit_err)
                        if cols.size >= k_eff:
                            exact_d = _safe_row_norms(block[r] - ref[cols])
                        else:
                            exact_d = cdist(block[r : r + 1], ref, metric="euclidean")[0]
                        exact_d.partition(kth=k_idx)
                        scores[start + r] = exact_d[k_idx]
                return scores, n_zero_query

        # General Euclidean path: mean-center and scale-normalize ref before BLAS GEMM,
        # then verify any candidate rows in the floating-point cancellation regime using
        # exact unshifted Euclidean norms on candidate columns.
        mu, tr_scale, tr_s, tr_norm_sq = _prepare_gemm_ref(ref)
        if tr_s is not None and tr_scale == 0.0:
            dists = np.linalg.norm(queries - mu, axis=1)
            scores[:] = np.maximum(0.0, dists)
            return scores, n_zero_query

        use_gemm = tr_s is not None and tr_norm_sq is not None
        max_tr_norm_sq = float(np.max(tr_norm_sq)) if use_gemm else 0.0
        err_coeff = _GEMM_ERR_FACTOR * float(n_features) * _FLOAT64_EPS

        for start in range(0, n_query, chunk_size):
            end = min(start + chunk_size, n_query)
            block = queries[start:end]
            if use_gemm:
                assert tr_s is not None and tr_norm_sq is not None
                b_c = block - mu
                if (
                    np.all(np.isfinite(b_c))
                    and float(np.max(np.abs(b_c))) <= tr_scale * _GEMM_SAFE_MAG_RATIO
                ):
                    b_c /= tr_scale
                    b_norm_sq = np.sum(b_c * b_c, axis=1)
                    sq_dists = b_c @ tr_s.T
                    sq_dists *= -2.0
                    sq_dists += tr_norm_sq
                    sq_dists.partition(kth=k_idx, axis=1)
                    kth_sq_part = sq_dists[:, k_idx]
                    kth_sq_s = np.maximum(0.0, b_norm_sq + kth_sq_part)
                    scores[start:end] = tr_scale * np.sqrt(kth_sq_s)

                    err_row = err_coeff * (b_norm_sq + max_tr_norm_sq)
                    suspect_rows = np.flatnonzero(
                        err_row > _GEMM_REFINE_REL_SQ_TOL * np.maximum(kth_sq_s, 1e-300)
                    )
                    for r in suspect_rows:
                        row_diff_sq = tr_norm_sq - 2.0 * (b_c[r] @ tr_s.T)
                        cols = np.flatnonzero(row_diff_sq <= kth_sq_part[r] + 2.0 * err_row[r])
                        if cols.size >= k_eff:
                            exact_d = _safe_row_norms(block[r] - ref[cols])
                        else:
                            exact_d = cdist(block[r : r + 1], ref, metric="euclidean")[0]
                        exact_d.partition(kth=k_idx)
                        scores[start + r] = exact_d[k_idx]
                    continue

            dists = cdist(block, ref, metric="euclidean")
            dists.partition(kth=k_idx, axis=1)
            scores[start:end] = np.maximum(0.0, dists[:, k_idx])

        return scores, n_zero_query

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
        scores, n_zero_query = self._score_with_diagnostics(X)
        if n_zero_query > 0:
            self.warnings_.append(
                {
                    "code": "OOD_KNN_ZERO_NORM_VECTORS",
                    "message": (
                        f"Encountered {n_zero_query} zero-norm vector(s) in query X during "
                        "row normalization; retained as zero vectors without division by zero."
                    ),
                    "details": {"split": "query", "zero_norm_count": n_zero_query},
                }
            )
        return scores


def audit_ood(
    *,
    method: Literal["msp", "mahalanobis", "knn"] = "mahalanobis",
    X_id_test: ArrayLike,
    X_ood_test: ArrayLike,
    X_train: ArrayLike | None = None,
    y_train: ArrayLike | None = None,
    id_train_groups: ArrayLike | None = None,
    msp_input_type: Literal["logits", "probs"] = "logits",
    msp_temperature: float = 1.0,
    covariance_method: Literal["ledoit_wolf", "ridge"] = "ledoit_wolf",
    shrinkage: float | None = None,
    ridge_eps: float = 1e-4,
    class_conditional: bool = True,
    standardize: bool = False,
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
    id_train_groups : ArrayLike | None, optional
        Optional independent group/subject identifiers for ``X_train``. When
        ``n_unique_groups < feature_dim < n_train``, emits
        ``OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N`` (``WARNING``).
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
    standardize : bool, default=False
        Apply train-only per-feature z-score standardization inside
        :class:`MahalanobisScorer` or prior to :class:`KNNScorer`.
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
    if method not in ("msp", "mahalanobis", "knn"):
        raise ValueError(
            f"method must be one of 'msp', 'mahalanobis', 'knn', got {method!r}."
        )
    min_auroc_val = (
        None
        if min_auroc is None
        else _validate_finite_float(min_auroc, name="min_auroc", minimum=0.0, maximum=1.0)
    )
    max_fpr95_val = (
        None
        if max_fpr95 is None
        else _validate_finite_float(max_fpr95, name="max_fpr95", minimum=0.0, maximum=1.0)
    )

    findings: list[Finding] = []
    cov_method_out: str | None = None
    shrinkage_alpha_out: float | None = None
    feature_dim_out: int | None = None
    n_train_out: int = 0
    method_summary: dict[str, Any] = {}

    if method == "msp":
        msp_scorer = MSPScorer(input_type=msp_input_type, temperature=msp_temperature)
        msp_scorer.fit(X_train, y_train)
        id_2d = _validate_msp_input(X_id_test, input_type=msp_input_type, name="X_id_test")
        ood_2d = _validate_msp_input(X_ood_test, input_type=msp_input_type, name="X_ood_test")
        if id_2d.shape[1] != ood_2d.shape[1]:
            raise ValueError(
                f"X_id_test class count ({id_2d.shape[1]}) does not match "
                f"X_ood_test class count ({ood_2d.shape[1]})."
            )
        id_scores = msp_scorer.score(id_2d)
        ood_scores = msp_scorer.score(ood_2d)
        feature_dim_out = int(id_2d.shape[1])
        n_train_out = msp_scorer.n_train_
        method_summary = {
            "msp_input_type": msp_input_type,
            "msp_temperature": msp_scorer.temperature,
        }

    elif method == "mahalanobis":
        if X_train is None:
            raise ValueError("X_train is required for method='mahalanobis'.")
        maha_scorer = MahalanobisScorer(
            covariance_method=covariance_method,
            shrinkage=shrinkage,
            ridge_eps=ridge_eps,
            class_conditional=class_conditional,
            standardize=standardize,
        )
        maha_scorer.fit(X_train, y_train)
        id_scores = maha_scorer.score(X_id_test)
        ood_scores = maha_scorer.score(X_ood_test)
        for warn in maha_scorer.warnings_:
            findings.append(
                Finding(
                    code=str(warn["code"]),
                    module="ood",
                    severity=Severity.WARNING,
                    category="quality",
                    message=str(warn["message"]),
                    details=dict(warn["details"]),
                )
            )
        cov_method_out = covariance_method
        shrinkage_alpha_out = maha_scorer.shrinkage_alpha_
        feature_dim_out = maha_scorer.feature_dim_
        n_train_out = maha_scorer.n_train_
        method_summary = {
            "class_conditional": bool(class_conditional and y_train is not None),
            "standardize": bool(standardize),
            "n_classes_fit": int(maha_scorer.means_.shape[0])
            if maha_scorer.means_ is not None
            else 0,
            "jitter_applied": maha_scorer.jitter_applied_,
            "eigh_fallback_used": maha_scorer.eigh_fallback_used_,
        }

    else:
        if X_train is None:
            raise ValueError("X_train is required for method='knn'.")
        if standardize:
            X_tr_arr = _validate_features_2d(X_train, name="X_train")
            X_id_arr = _validate_features_2d(X_id_test, name="X_id_test")
            X_ood_arr = _validate_features_2d(X_ood_test, name="X_ood_test")
            if X_id_arr.shape[1] != X_tr_arr.shape[1]:
                raise ValueError(
                    f"Expected X_id_test with {X_tr_arr.shape[1]} features (matching fit), "
                    f"got {X_id_arr.shape[1]}."
                )
            if X_ood_arr.shape[1] != X_tr_arr.shape[1]:
                raise ValueError(
                    f"Expected X_ood_test with {X_tr_arr.shape[1]} features (matching fit), "
                    f"got {X_ood_arr.shape[1]}."
                )
            tr_max = np.max(np.abs(X_tr_arr), axis=0)
            safe_max = np.where(tr_max > 0.0, tr_max, 1.0)
            tr_scaled = X_tr_arr / safe_max[None, :]
            mu = np.mean(tr_scaled, axis=0) * safe_max
            std = np.std(tr_scaled, axis=0, ddof=0) * safe_max
            sd = np.where(std > _ZERO_VAR_TRACE_EPS, std, 1.0)
            X_tr_knn: ArrayLike = (X_tr_arr - mu[None, :]) / sd[None, :]
            X_id_knn: ArrayLike = (X_id_arr - mu[None, :]) / sd[None, :]
            X_ood_knn: ArrayLike = (X_ood_arr - mu[None, :]) / sd[None, :]
        else:
            X_tr_knn = X_train
            X_id_knn = X_id_test
            X_ood_knn = X_ood_test
        knn_scorer = KNNScorer(k=k, metric=knn_metric, normalize=knn_normalize)
        knn_scorer.fit(X_tr_knn, y_train)
        id_scores, n_zero_id = knn_scorer._score_with_diagnostics(X_id_knn)
        ood_scores, n_zero_ood = knn_scorer._score_with_diagnostics(X_ood_knn)

        if knn_scorer.k_clamped_:
            findings.append(
                Finding(
                    code="OOD_KNN_K_CLAMPED",
                    module="ood",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"Requested k={knn_scorer.k} exceeds n_train={knn_scorer.n_train_}; "
                        f"clamped k_effective to {knn_scorer.k_effective_}."
                    ),
                    details={
                        "requested_k": knn_scorer.k,
                        "k_effective": knn_scorer.k_effective_,
                        "n_train": knn_scorer.n_train_,
                    },
                )
            )

        total_zero_norm = knn_scorer.train_zero_norm_count_ + n_zero_id + n_zero_ood
        if total_zero_norm > 0:
            findings.append(
                Finding(
                    code="OOD_KNN_ZERO_NORM_VECTORS",
                    module="ood",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"Encountered {total_zero_norm} zero-norm vector(s) during kNN "
                        "normalization; retained as zero vectors without division by zero."
                    ),
                    details={
                        "train": knn_scorer.train_zero_norm_count_,
                        "id_test": n_zero_id,
                        "ood_test": n_zero_ood,
                    },
                )
            )

        feature_dim_out = knn_scorer.feature_dim_
        n_train_out = knn_scorer.n_train_
        method_summary = {
            "knn_metric": knn_metric,
            "knn_normalize": bool(knn_normalize or knn_metric == "cosine"),
            "standardize": bool(standardize),
            "k_requested": knn_scorer.k,
            "k_effective": knn_scorer.k_effective_,
            "k_clamped": knn_scorer.k_clamped_,
        }

    if id_train_groups is not None and X_train is None:
        raise ValueError("'id_train_groups' requires 'X_train'.")

    # Check pseudoreplication (many repeated epochs from few unique subjects vs p)
    if id_train_groups is not None and X_train is not None:
        groups_list = _validate_1d_categorical(
            id_train_groups, name="id_train_groups", expected_len=n_train_out
        )
        n_unique_groups = len(set(groups_list))
        method_summary["n_unique_train_groups"] = n_unique_groups
        if feature_dim_out is not None and n_unique_groups < feature_dim_out < n_train_out:
            findings.append(
                Finding(
                    code="OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N",
                    module="ood",
                    severity=Severity.WARNING,
                    category="quality",
                    message=(
                        f"Training set has {n_train_out} samples (> p={feature_dim_out}) "
                        f"from only {n_unique_groups} unique group(s) (< p={feature_dim_out}); "
                        "within-group pseudoreplication can artificially shrink Ledoit-Wolf "
                        "regularization despite low effective sample size."
                    ),
                    details={
                        "n_train": n_train_out,
                        "n_unique_groups": n_unique_groups,
                        "feature_dim": feature_dim_out,
                    },
                )
            )

    # Check exact 1-NN train-test duplication across BOTH mahalanobis and knn
    # (bounded to n_train * n_id_test <= 2_000_000 so large audits stay fast).
    if method in ("mahalanobis", "knn") and X_train is not None:
        exact_res = _count_exact_1nn_matches(X_train, X_id_test, tol=1e-12)
        if exact_res is None:
            pair_count = n_train_out * int(id_scores.size)
            if pair_count > _MAX_EXACT_MATCH_ELEMENTS:
                findings.append(
                    Finding(
                        code="OOD_EXACT_MATCH_SKIPPED",
                        module="ood",
                        severity=Severity.INFO,
                        category="info",
                        message=(
                            f"Skipped 1-NN train-test exact-match check because "
                            f"n_train * n_id_test ({pair_count}) exceeds limit "
                            f"({_MAX_EXACT_MATCH_ELEMENTS})."
                        ),
                        details={
                            "n_train": n_train_out,
                            "n_id_test": int(id_scores.size),
                            "pair_count": pair_count,
                            "max_pair_count": _MAX_EXACT_MATCH_ELEMENTS,
                        },
                    )
                )
        else:
            n_exact_id_matches, exact_match_frac = exact_res
            if exact_match_frac >= 0.5:
                findings.append(
                    Finding(
                        code="OOD_TRAIN_TEST_EXACT_MATCH",
                        module="ood",
                        severity=Severity.WARNING,
                        category="quality",
                        message=(
                            f"{n_exact_id_matches}/{id_scores.size} ({exact_match_frac:.1%}) "
                            "ID test embeddings have 1-NN distance <= 1e-12 (relative to ptp) to "
                            "X_train, indicating possible train-test duplication or leakage."
                        ),
                        details={
                            "n_exact_matches": n_exact_id_matches,
                            "n_id_test": int(id_scores.size),
                            "exact_match_fraction": exact_match_frac,
                            "check": "1nn_euclidean",
                        },
                    )
                )

    metrics = compute_ood_metrics(id_scores, ood_scores, tpr_level=0.95)
    auroc = float(metrics["auroc"])
    auprc = float(metrics["auprc"])
    fpr95 = float(metrics["fpr_at_95_tpr"])
    tau95 = float(metrics["threshold_at_95_tpr"])
    effective_tpr = float(metrics["effective_tpr_at_threshold"])

    n_id_test = int(id_scores.size)
    k_target = min(max(int(math.ceil(0.95 * n_id_test)), 1), n_id_test)
    if k_target == n_id_test:
        findings.append(
            Finding(
                code="OOD_SMALL_ID_TPR_DEGENERATE",
                module="ood",
                severity=Severity.INFO,
                category="info",
                message=(
                    f"n_id_test={n_id_test} yields ceil(0.95 * {n_id_test}) = {k_target} "
                    "== n_id_test; fpr_at_95_tpr effectively equals FPR@100%TPR at "
                    "tau = max(id_scores)."
                ),
                details={
                    "n_id_test": n_id_test,
                    "requested_tpr": 0.95,
                    "k_target": k_target,
                    "effective_tpr_at_threshold": effective_tpr,
                },
            )
        )

    auroc_passed = True
    if min_auroc_val is not None and auroc < min_auroc_val:
        auroc_passed = False
        findings.append(
            Finding(
                code="OOD_AUROC_BELOW_THRESHOLD",
                module="ood",
                severity=Severity.ERROR,
                category="quality",
                message=(
                    f"OOD AUROC ({auroc:.4f}) is below minimum threshold "
                    f"min_auroc={min_auroc_val:.4f}."
                ),
                details={"auroc": auroc, "min_auroc": min_auroc_val},
            )
        )

    fpr95_passed = True
    if max_fpr95_val is not None and fpr95 > max_fpr95_val:
        fpr95_passed = False
        findings.append(
            Finding(
                code="OOD_FPR95_ABOVE_THRESHOLD",
                module="ood",
                severity=Severity.ERROR,
                category="quality",
                message=(
                    f"OOD FPR@95TPR ({fpr95:.4f}) exceeds maximum threshold "
                    f"max_fpr95={max_fpr95_val:.4f}."
                ),
                details={"fpr_at_95_tpr": fpr95, "max_fpr95": max_fpr95_val},
            )
        )

    status = _resolve_module_status(findings)

    summary: dict[str, Any] = {
        **method_summary,
        "effective_tpr_at_threshold": effective_tpr,
        "auroc_passed": auroc_passed,
        "fpr95_passed": fpr95_passed,
    }

    return OODAuditResult(
        status=status,
        method=method,
        score_direction="higher_is_ood",
        fpr95_definition="fpr_ood_at_95_tpr_id",
        fit_split="train",
        covariance_method=cov_method_out,
        shrinkage_alpha=shrinkage_alpha_out,
        feature_dim=feature_dim_out,
        n_train=n_train_out,
        n_id_test=int(id_scores.size),
        n_ood_test=int(ood_scores.size),
        auroc=auroc,
        auprc=auprc,
        fpr_at_95_tpr=fpr95,
        threshold_at_95_tpr=tau95,
        id_score_stats=metrics["id_score_stats"],
        ood_score_stats=metrics["ood_score_stats"],
        findings=findings,
        summary=summary,
    )


__all__ = [
    "audit_ood",
    "compute_ood_metrics",
    "MSPScorer",
    "MahalanobisScorer",
    "KNNScorer",
]
