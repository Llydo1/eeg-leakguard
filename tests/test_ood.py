"""Analytical, high-dimensional regime, and invariance tests for eeg_leakguard.ood."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from eeg_leakguard.calibration import audit_calibration
from eeg_leakguard.ood import (
    KNNScorer,
    MahalanobisScorer,
    MSPScorer,
    audit_ood,
    compute_ood_metrics,
)
from eeg_leakguard.schema import (
    AuditReport,
    AuditStatus,
    ExitCode,
    Severity,
)

# ---------------------------------------------------------------------------
# 1. Exact analytical OOD metrics (AUROC, AUPRC, FPR@95TPR, score stats)
# ---------------------------------------------------------------------------


def test_compute_ood_metrics_perfect_reversed_and_constant_scores() -> None:
    """Verify exact analytical AUROC, AUPRC, and FPR@95TPR on canonical score regimes."""
    # Perfect separation under higher_is_ood
    s_id = np.linspace(0.0, 1.0, 20)
    s_ood = np.linspace(5.0, 6.0, 20)
    m_perf = compute_ood_metrics(s_id, s_ood, tpr_level=0.95)
    assert m_perf["auroc"] == pytest.approx(1.0, abs=1e-12)
    assert m_perf["auprc"] == pytest.approx(1.0, abs=1e-12)
    assert m_perf["fpr_at_95_tpr"] == pytest.approx(0.0, abs=1e-12)
    # ceil(0.95 * 20) = 19 -> sorted_id[18]
    assert m_perf["threshold_at_95_tpr"] == pytest.approx(float(s_id[18]), abs=1e-12)
    for key in ("min", "max", "mean", "std", "median", "q95"):
        assert key in m_perf["id_score_stats"]
        assert key in m_perf["ood_score_stats"]
        assert math.isfinite(m_perf["id_score_stats"][key])
        assert math.isfinite(m_perf["ood_score_stats"][key])

    # Reversed separation
    m_rev = compute_ood_metrics(s_ood, s_id, tpr_level=0.95)
    assert m_rev["auroc"] == pytest.approx(0.0, abs=1e-12)
    assert m_rev["fpr_at_95_tpr"] == pytest.approx(1.0, abs=1e-12)

    # Identical / constant scores -> conservative AUROC=0.5, FPR@95TPR=1.0, AUPRC=base_rate
    const_id = np.full(10, 3.14)
    const_ood = np.full(15, 3.14)
    m_const = compute_ood_metrics(const_id, const_ood)
    assert m_const["auroc"] == pytest.approx(0.5, abs=1e-12)
    assert m_const["fpr_at_95_tpr"] == pytest.approx(1.0, abs=1e-12)
    assert m_const["auprc"] == pytest.approx(15.0 / 25.0, abs=1e-12)
    assert m_const["threshold_at_95_tpr"] == pytest.approx(3.14, abs=1e-12)


def test_compute_ood_metrics_partial_ties_exact_mann_whitney_and_auprc() -> None:
    """Verify exact tie-aware Mann-Whitney AUROC and step-function AUPRC by hand."""
    # ID=[1, 2], OOD=[2, 3]:
    # Pairs: (1,2)=1, (1,3)=1, (2,2)=0.5, (2,3)=1 => AUROC = 3.5 / 4 = 0.875
    # Unique descending thresholds:
    #   t=3: TP=1, FP=0 => Rec=0.5, Prec=1.0
    #   t=2: TP=2, FP=1 => Rec=1.0, Prec=2/3
    #   t=1: TP=2, FP=2 => Rec=1.0, Prec=0.5
    # AUPRC = 0.5*1.0 + 0.5*(2/3) = 5/6
    m = compute_ood_metrics([1.0, 2.0], [2.0, 3.0], tpr_level=0.95)
    assert m["auroc"] == pytest.approx(0.875, abs=1e-12)
    assert m["auprc"] == pytest.approx(5.0 / 6.0, abs=1e-12)
    # ceil(0.95 * 2) = 2 => tau_95 = 2.0; OOD <= 2.0 has 1 of 2 (non-strict <=) => 0.5
    assert m["threshold_at_95_tpr"] == pytest.approx(2.0, abs=1e-12)
    assert m["fpr_at_95_tpr"] == pytest.approx(0.5, abs=1e-12)

    # Tie at top: ID=[5], OOD=[5, 1] -> AUPRC = 0.5*0.5 + 0.5*(2/3) = 7/12
    m2 = compute_ood_metrics([5.0], [5.0, 1.0], tpr_level=0.95)
    assert m2["auroc"] == pytest.approx(0.25, abs=1e-12)
    assert m2["auprc"] == pytest.approx(7.0 / 12.0, abs=1e-12)
    assert m2["fpr_at_95_tpr"] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. MSPScorer tests
# ---------------------------------------------------------------------------


def test_msp_scorer_logits_probs_and_binary_1d() -> None:
    """Verify MSP scorer for logits (with temperature), probs, and 1D binary promotion."""
    # Confident ID logits vs uncertain OOD logits
    id_logits = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]] * 10)
    ood_logits = np.array([[0.1, 0.0, -0.1], [0.0, 0.05, -0.05], [-0.1, 0.1, 0.0]] * 10)

    res = audit_ood(method="msp", X_id_test=id_logits, X_ood_test=ood_logits)
    assert res.status == AuditStatus.PASS
    assert res.method == "msp"
    assert res.score_direction == "higher_is_ood"
    assert res.fpr95_definition == "fpr_ood_at_95_tpr_id"
    assert res.fit_split == "train"
    assert res.auroc == pytest.approx(1.0, abs=1e-12)
    assert res.fpr_at_95_tpr == pytest.approx(0.0, abs=1e-12)
    assert res.feature_dim == 3

    # Temperature scaling changes MSP score monotonically for softmax logits
    s1 = MSPScorer(input_type="logits", temperature=1.0).score(np.array([[2.0, 0.0]]))
    s2 = MSPScorer(input_type="logits", temperature=2.0).score(np.array([[2.0, 0.0]]))
    assert s1[0] == pytest.approx(1.0 - 1.0 / (1.0 + math.exp(-2.0)), abs=1e-12)
    assert s2[0] == pytest.approx(1.0 - 1.0 / (1.0 + math.exp(-1.0)), abs=1e-12)
    assert s2[0] > s1[0]

    # Probabilities + 1D binary promotion
    msp_prob = MSPScorer(input_type="probs").fit(np.array([0.9, 0.1]))
    scores_1d = msp_prob.score(np.array([0.9, 0.5, 0.05]))
    assert np.allclose(scores_1d, [0.1, 0.5, 0.05], atol=1e-12)

    # Large logit numerical stability (no overflow/NaN)
    extreme = MSPScorer(input_type="logits").score(np.array([[1e5, 0.0], [0.0, 0.0]]))
    assert np.all(np.isfinite(extreme))
    assert extreme[0] == pytest.approx(0.0, abs=1e-12)
    assert extreme[1] == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. MahalanobisScorer analytical, p > n, zero-variance, and invariance tests
# ---------------------------------------------------------------------------


def test_mahalanobis_well_separated_gaussians_and_analytical_lw() -> None:
    """Well-separated Gaussians achieve AUROC=1.0, FPR@95TPR=0.0; LW alpha matches brute force."""
    rng = np.random.default_rng(101)
    n_per_class, p = 80, 6

    X_tr_0 = rng.normal(loc=-4.0, scale=0.6, size=(n_per_class, p))
    X_tr_1 = rng.normal(loc=+4.0, scale=0.6, size=(n_per_class, p))
    X_train = np.vstack((X_tr_0, X_tr_1))
    y_train = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)

    X_id = np.vstack(
        (
            rng.normal(loc=-4.0, scale=0.6, size=(30, p)),
            rng.normal(loc=+4.0, scale=0.6, size=(30, p)),
        )
    )
    X_ood = rng.normal(loc=15.0, scale=0.6, size=(60, p))

    # Verify analytical Ledoit-Wolf shrinkage against brute-force outer-product formula
    scorer = MahalanobisScorer(covariance_method="ledoit_wolf", class_conditional=True).fit(
        X_train, y_train
    )
    R = np.vstack((X_tr_0 - X_tr_0.mean(axis=0), X_tr_1 - X_tr_1.mean(axis=0)))
    n = R.shape[0]
    S = (R.T @ R) / n
    mu_tr = np.trace(S) / p
    beta_sq_brute = sum(np.sum((np.outer(r, r) - S) ** 2) for r in R) / (n * n)
    delta_sq_brute = float(np.sum((S - mu_tr * np.eye(p)) ** 2))
    alpha_expected = float(np.clip(min(beta_sq_brute, delta_sq_brute) / delta_sq_brute, 0.0, 1.0))
    sigma_expected = (1.0 - alpha_expected) * S + alpha_expected * mu_tr * np.eye(p)

    assert scorer.shrinkage_alpha_ == pytest.approx(alpha_expected, abs=1e-12)
    assert np.allclose(scorer.covariance_, sigma_expected, atol=1e-12)

    # Full audit_ood check
    res = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        y_train=y_train,
        X_id_test=X_id,
        X_ood_test=X_ood,
        covariance_method="ledoit_wolf",
        class_conditional=True,
    )
    assert res.status == AuditStatus.PASS
    assert res.auroc == pytest.approx(1.0, abs=1e-12)
    assert res.auprc == pytest.approx(1.0, abs=1e-12)
    assert res.fpr_at_95_tpr == pytest.approx(0.0, abs=1e-12)
    assert res.shrinkage_alpha == pytest.approx(alpha_expected, abs=1e-12)
    assert res.covariance_method == "ledoit_wolf"
    assert res.n_train == 160
    assert res.feature_dim == p


def test_mahalanobis_p_greater_than_n_singular_covariance_regime() -> None:
    """High-dimensional p > n (n=15, p=64) singular covariance yields finite accurate scores."""
    rng = np.random.default_rng(2026)
    n_train, p = 15, 64
    X_train = rng.normal(loc=0.0, scale=1.0, size=(n_train, p))
    y_train = np.array([0] * 7 + [1] * 8, dtype=np.int64)
    X_id_test = rng.normal(loc=0.0, scale=1.0, size=(40, p))
    X_ood_test = rng.normal(loc=3.0, scale=1.0, size=(40, p))

    # Ledoit-Wolf shrinkage handles rank-deficient S cleanly without NaN or LinAlgError
    res_lw = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        y_train=y_train,
        X_id_test=X_id_test,
        X_ood_test=X_ood_test,
        covariance_method="ledoit_wolf",
    )
    assert res_lw.shrinkage_alpha is not None
    assert 0.0 < res_lw.shrinkage_alpha <= 1.0
    assert res_lw.auroc is not None and res_lw.auroc == pytest.approx(1.0, abs=1e-12)
    assert res_lw.fpr_at_95_tpr is not None
    assert res_lw.fpr_at_95_tpr == pytest.approx(0.0, abs=1e-12)
    assert res_lw.status == AuditStatus.PASS

    # Ridge mode in p > n regime also succeeds cleanly
    res_ridge = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        y_train=y_train,
        X_id_test=X_id_test,
        X_ood_test=X_ood_test,
        covariance_method="ridge",
        ridge_eps=1e-2,
    )
    assert res_ridge.shrinkage_alpha is None
    assert res_ridge.auroc == pytest.approx(1.0, abs=1e-12)
    assert res_ridge.fpr_at_95_tpr == pytest.approx(0.0, abs=1e-12)


def test_mahalanobis_zero_variance_and_symmetric_singular_jitter() -> None:
    """Zero-variance features and singular alpha=0 covariances add jitter and emit WARNING."""
    # Case 1: All-constant training features -> trace(S)/p == 0 <= 1e-12
    X_const = np.ones((20, 8), dtype=np.float64)
    X_id = np.ones((10, 8), dtype=np.float64)
    X_ood = np.full((10, 8), 3.0, dtype=np.float64)

    scorer = MahalanobisScorer(covariance_method="ledoit_wolf", ridge_eps=1e-2).fit(X_const)
    assert scorer.jitter_applied_ is True
    id_scores = scorer.score(X_id)
    ood_scores = scorer.score(X_ood)
    assert np.all(np.isfinite(id_scores))
    assert np.all(np.isfinite(ood_scores))
    assert np.allclose(id_scores, 0.0, atol=1e-12)
    # Distance from [1]*8 to [3]*8 under Sigma = 1e-2 * I_8 is sqrt(8 * 4 / 1e-2) = sqrt(3200)
    assert np.allclose(ood_scores, math.sqrt(8.0 * 4.0 / 1e-2), atol=1e-10)

    res_const = audit_ood(
        method="mahalanobis",
        X_train=X_const,
        X_id_test=X_id,
        X_ood_test=X_ood,
        ridge_eps=1e-2,
    )
    assert res_const.status == AuditStatus.WARN
    assert any(f.code == "OOD_MAHALANOBIS_JITTER_APPLIED" for f in res_const.findings)
    assert res_const.auroc == pytest.approx(1.0, abs=1e-12)

    # Case 2: Symmetric 2-point singular training set where beta^2 == 0 => alpha == 0, S singular!
    X_sym = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    scorer_sym = MahalanobisScorer(covariance_method="ledoit_wolf", ridge_eps=1e-3).fit(X_sym)
    assert scorer_sym.shrinkage_alpha_ == pytest.approx(0.0, abs=1e-12)
    assert scorer_sym.jitter_applied_ is True
    scores_sym = scorer_sym.score(np.array([[0.0, 0.0], [0.0, 1.0]]))
    assert np.all(np.isfinite(scores_sym))
    assert scores_sym[1] > scores_sym[0]

    # Case 3: Ridge mode on constant features also emits warning and finite scores
    res_ridge_zero = audit_ood(
        method="mahalanobis",
        X_train=X_const,
        X_id_test=X_id,
        X_ood_test=X_ood,
        covariance_method="ridge",
        ridge_eps=1e-2,
    )
    assert res_ridge_zero.status == AuditStatus.WARN
    assert any(f.code == "OOD_MAHALANOBIS_ZERO_VARIANCE" for f in res_ridge_zero.findings)

    # Case 4: Extreme rank-1 collinear dynamic range (1e18 + 1e-12 == 1e18 in float64)
    # triggers symmetric eigh eigenvalue-floor fallback cleanly with finite scores
    signs = np.array([1.0, -1.0] * 10, dtype=np.float64)[:, None]
    X_extreme = signs * np.array([[1e9, 1e9]], dtype=np.float64)
    maha_eigh = MahalanobisScorer(
        covariance_method="ridge", ridge_eps=1e-12, class_conditional=False
    ).fit(X_extreme, y_train=np.zeros(20, dtype=np.int64))
    assert maha_eigh.eigh_fallback_used_ is True
    assert any(w["code"] == "OOD_MAHALANOBIS_EIGH_FALLBACK" for w in maha_eigh.warnings_)
    eigh_scores = maha_eigh.score(np.array([[0.0, 0.0], [1.0, -1.0]]))
    assert np.all(np.isfinite(eigh_scores))
    assert eigh_scores[1] > eigh_scores[0]

    # Manual shrinkage override in [0, 1]
    maha_manual = MahalanobisScorer(covariance_method="ledoit_wolf", shrinkage=0.5).fit(X_sym)
    assert maha_manual.shrinkage_alpha_ == pytest.approx(0.5, abs=1e-15)
    assert np.all(np.isfinite(maha_manual.score(np.array([[0.0, 0.0], [1.0, 1.0]]))))


def test_train_only_fit_invariance_mahalanobis_and_knn() -> None:
    """Changing X_id_test or X_ood_test must never alter fitted train parameters."""
    rng = np.random.default_rng(77)
    X_train = rng.normal(0.0, 1.0, size=(30, 5))
    y_train = np.array([0] * 15 + [1] * 15, dtype=np.int64)

    maha = MahalanobisScorer().fit(X_train, y_train)
    means_before = maha.means_.copy()
    cov_before = maha.covariance_.copy()
    alpha_before = maha.shrinkage_alpha_

    _ = maha.score(rng.normal(100.0, 50.0, size=(25, 5)))
    _ = maha.score(rng.normal(-100.0, 50.0, size=(25, 5)))

    assert np.array_equal(maha.means_, means_before)
    assert np.array_equal(maha.covariance_, cov_before)
    assert maha.shrinkage_alpha_ == alpha_before

    knn = KNNScorer(k=5, metric="cosine").fit(X_train)
    ref_before = knn.reference_bank_.copy()
    _ = knn.score(rng.normal(50.0, 10.0, size=(25, 5)))
    assert np.array_equal(knn.reference_bank_, ref_before)

    # audit_ood fitted shrinkage_alpha is invariant to OOD test perturbation
    r1 = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        y_train=y_train,
        X_id_test=rng.normal(0.0, 1.0, size=(10, 5)),
        X_ood_test=rng.normal(5.0, 1.0, size=(10, 5)),
    )
    r2 = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        y_train=y_train,
        X_id_test=rng.normal(0.0, 1.0, size=(10, 5)),
        X_ood_test=rng.normal(500.0, 10.0, size=(10, 5)),
    )
    assert r1.shrinkage_alpha == pytest.approx(r2.shrinkage_alpha, abs=1e-15)


# ---------------------------------------------------------------------------
# 4. KNNScorer tests (L2, cosine, k > n_train clamping, zero-norm rows)
# ---------------------------------------------------------------------------


def test_knn_l2_and_cosine_exact_distances_and_separation() -> None:
    """Verify exact k-th neighbor distances for L2 and cosine metrics."""
    X_train = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0]], dtype=np.float64)

    # Unnormalized L2, k=2 from origin [0, 0]: distances are [1, 2, 3] => 2nd smallest = 2.0
    knn_l2 = KNNScorer(k=2, metric="l2", normalize=False).fit(X_train)
    d_l2 = knn_l2.score(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert d_l2[0] == pytest.approx(2.0, abs=1e-12)
    assert d_l2[1] == pytest.approx(1.0, abs=1e-12)

    # Cosine metric: [1, 0] and [2, 0] normalize to [1, 0]; [0, 3] normalizes to [0, 1]
    # Query [1, 0]: cosine distances are [0, 0, 1] => k=1 -> 0.0, k=2 -> 0.0, k=3 -> 1.0
    # Query [-1, 0]: cosine distances are [2, 2, 1] => k=1 -> 1.0, k=2 -> 2.0
    knn_cos = KNNScorer(k=2, metric="cosine", normalize=False).fit(X_train)
    d_cos = knn_cos.score(np.array([[1.0, 0.0], [-1.0, 0.0]]))
    assert d_cos[0] == pytest.approx(0.0, abs=1e-12)
    assert d_cos[1] == pytest.approx(2.0, abs=1e-12)

    # Full audit_ood separation for both L2 and cosine
    rng = np.random.default_rng(55)
    tr = rng.normal(loc=[5.0, 0.0, 0.0, 0.0], scale=0.2, size=(40, 4))
    id_t = rng.normal(loc=[5.0, 0.0, 0.0, 0.0], scale=0.2, size=(20, 4))
    ood_t = rng.normal(loc=[-5.0, 0.0, 0.0, 0.0], scale=0.2, size=(20, 4))

    for metric in ("l2", "cosine"):
        res = audit_ood(
            method="knn",
            X_train=tr,
            X_id_test=id_t,
            X_ood_test=ood_t,
            k=5,
            knn_metric=metric,
        )
        assert res.status == AuditStatus.PASS
        assert res.auroc == pytest.approx(1.0, abs=1e-12)
        assert res.fpr_at_95_tpr == pytest.approx(0.0, abs=1e-12)
        assert res.summary["knn_metric"] == metric


def test_knn_k_clamping_and_zero_norm_vectors() -> None:
    """k > n_train clamps k_effective_ with WARNING; zero-norm vectors never produce NaN."""
    X_train = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    X_id = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    X_ood = np.array([[0.0, 0.0], [-1.0, -1.0]], dtype=np.float64)

    res = audit_ood(
        method="knn",
        X_train=X_train,
        X_id_test=X_id,
        X_ood_test=X_ood,
        k=25,
        knn_metric="cosine",
    )
    assert res.status == AuditStatus.WARN
    assert res.summary["k_requested"] == 25
    assert res.summary["k_effective"] == 3
    assert res.summary["k_clamped"] is True
    codes = {f.code: f.severity for f in res.findings}
    assert codes["OOD_KNN_K_CLAMPED"] == Severity.WARNING
    assert codes["OOD_KNN_ZERO_NORM_VECTORS"] == Severity.WARNING
    assert res.auroc is not None and math.isfinite(res.auroc)
    assert res.fpr_at_95_tpr is not None and math.isfinite(res.fpr_at_95_tpr)


# ---------------------------------------------------------------------------
# 5. Thresholds, AuditReport combined JSON roundtrip, and input validation
# ---------------------------------------------------------------------------


def test_audit_ood_quality_thresholds_and_combined_report_json() -> None:
    """Violating min_auroc / max_fpr95 emits quality ERROR; combined report serializes strictly."""
    rng = np.random.default_rng(9)
    # Identical distributions -> AUROC ~ 0.5, FPR95 ~ 0.95 -> fails strict thresholds
    X_train = rng.normal(0.0, 1.0, size=(40, 4))
    X_id = rng.normal(0.0, 1.0, size=(40, 4))
    X_ood = rng.normal(0.0, 1.0, size=(40, 4))

    ood_res = audit_ood(
        method="mahalanobis",
        X_train=X_train,
        X_id_test=X_id,
        X_ood_test=X_ood,
        min_auroc=0.90,
        max_fpr95=0.10,
    )
    assert ood_res.status == AuditStatus.FAIL
    err_codes = {f.code for f in ood_res.findings if f.severity == Severity.ERROR}
    assert "OOD_AUROC_BELOW_THRESHOLD" in err_codes
    assert "OOD_FPR95_ABOVE_THRESHOLD" in err_codes

    # Combined AuditReport(calibration=..., ood=...).to_json(strict_finite=True)
    cal_res = audit_calibration(
        np.array([0, 1, 0, 1, 0, 1]),
        probs=np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85]),
        subjects=["s1", "s1", "s1", "s2", "s2", "s2"],
    )
    report = AuditReport(calibration=cal_res, ood=ood_res).finalize()
    assert report.exit_code == ExitCode.QUALITY_THRESHOLD_FAILED
    json_text = report.to_json(strict_finite=True)
    assert "NaN" not in json_text
    assert "Infinity" not in json_text
    rebuilt = AuditReport.from_json(json_text)
    assert rebuilt == report


def test_ood_input_validation_errors() -> None:
    """Reject NaN/Inf, empty inputs, wrong dimensions, unfitted scorers, and bad hyperparameters."""
    X = np.ones((5, 3), dtype=np.float64)

    # NaN / Inf rejection
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_ood_metrics([0.1, np.nan], [0.5, 0.6])
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_ood_metrics([0.1, 0.2], [0.5, np.inf])
    with pytest.raises(ValueError, match="NaN or Inf"):
        MahalanobisScorer().fit(X_nan)
    with pytest.raises(ValueError, match="NaN or Inf"):
        KNNScorer().fit(X_inf)
    with pytest.raises(ValueError, match="NaN or Inf"):
        MSPScorer().score(X_nan)

    # Empty & wrong shape rejection
    with pytest.raises(ValueError, match="non-empty"):
        compute_ood_metrics([], [1.0])
    with pytest.raises(ValueError, match="2D"):
        MahalanobisScorer().fit(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="non-empty"):
        KNNScorer().fit(np.empty((0, 3)))

    # Unfitted scorer rejection
    with pytest.raises(RuntimeError, match="fitted"):
        MahalanobisScorer().score(X)
    with pytest.raises(RuntimeError, match="fitted"):
        KNNScorer().score(X)

    # Feature dimension mismatch
    maha_fit = MahalanobisScorer().fit(X)
    with pytest.raises(ValueError, match="features"):
        maha_fit.score(np.ones((4, 4)))
    knn_fit = KNNScorer().fit(X)
    with pytest.raises(ValueError, match="features"):
        knn_fit.score(np.ones((4, 4)))

    # Missing X_train & bad method/params
    with pytest.raises(ValueError, match="X_train is required"):
        audit_ood(method="mahalanobis", X_id_test=X, X_ood_test=X)
    with pytest.raises(ValueError, match="X_train is required"):
        audit_ood(method="knn", X_id_test=X, X_ood_test=X)
    with pytest.raises(ValueError, match="method"):
        audit_ood(method="invalid", X_id_test=X, X_ood_test=X)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="class count"):
        audit_ood(method="msp", X_id_test=np.zeros((3, 2)), X_ood_test=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="tpr_level"):
        compute_ood_metrics([0.1, 0.2], [0.5, 0.6], tpr_level=0.0)
    with pytest.raises(ValueError, match="k must be"):
        KNNScorer(k=0)
    with pytest.raises(ValueError, match="k must be"):
        KNNScorer(k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shrinkage"):
        MahalanobisScorer(shrinkage=1.5)
    with pytest.raises(ValueError, match="ridge_eps"):
        MahalanobisScorer(ridge_eps=-1e-4)
    with pytest.raises(ValueError, match="input_type"):
        MSPScorer(input_type="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        MSPScorer(temperature=0.0)
    with pytest.raises(ValueError, match="sum to 1.0"):
        MSPScorer(input_type="probs").score(np.array([[0.7, 0.7]]))
    # Minor prob drift renormalizes cleanly in MSP
    msp_drifted = MSPScorer(input_type="probs").score(np.array([[0.7004, 0.3000]]))
    assert msp_drifted[0] == pytest.approx(1.0 - 0.7004 / 1.0004, abs=1e-12)


def test_core_import_hygiene_no_optional_dependencies() -> None:
    """Importing calibration and ood must never pull in sklearn, mne, torch, or pydantic."""
    code = (
        "import sys; "
        "import eeg_leakguard.calibration, eeg_leakguard.ood; "
        "forbidden = {'sklearn', 'mne', 'torch', 'pydantic'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Forbidden imports loaded: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
