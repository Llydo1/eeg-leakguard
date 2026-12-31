"""Analytical, invariance, and edge-case tests for eeg_leakguard.calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eeg_leakguard.calibration import (
    TemperatureScaler,
    audit_calibration,
    compute_ece,
    compute_subject_ece,
)
from eeg_leakguard.schema import (
    AuditReport,
    AuditStatus,
    ExitCode,
    Severity,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. Analytical ECE & reliability bin tests
# ---------------------------------------------------------------------------


def test_compute_ece_perfect_calibration_zero() -> None:
    """Perfectly calibrated binary and multi-class predictions yield exact ECE == 0.0."""
    # Binary: 10 samples at p=0.8 (8 correct, 2 wrong) + 10 at p=0.6 (6 correct, 4 wrong)
    probs_1d = np.array([0.8] * 10 + [0.6] * 10, dtype=np.float64)
    y_bin = np.array([1] * 8 + [0] * 2 + [1] * 6 + [0] * 4, dtype=np.int64)

    ece_1d, bins_1d = compute_ece(y_bin, probs_1d, n_bins=10, strategy="uniform")
    assert ece_1d == pytest.approx(0.0, abs=1e-12)
    assert sum(b["count"] for b in bins_1d) == len(y_bin)

    # Equivalent explicit 2D representation must match identically
    probs_2d = np.column_stack((1.0 - probs_1d, probs_1d))
    ece_2d, bins_2d = compute_ece(y_bin, probs_2d, n_bins=10, strategy="uniform")
    assert ece_2d == pytest.approx(ece_1d, abs=1e-15)
    assert bins_2d == bins_1d

    # Multi-class (C=3): 4 samples at conf=0.75 (3 right, 1 wrong), 2 at conf=0.5 (1 right)
    probs_mc = np.array(
        [
            [0.75, 0.15, 0.10],
            [0.75, 0.15, 0.10],
            [0.10, 0.75, 0.15],
            [0.10, 0.15, 0.75],
            [0.50, 0.25, 0.25],
            [0.25, 0.50, 0.25],
        ],
        dtype=np.float64,
    )
    y_mc = np.array([0, 0, 1, 0, 0, 2], dtype=np.int64)
    ece_mc, bins_mc = compute_ece(y_mc, probs_mc, n_bins=5, strategy="uniform")
    assert ece_mc == pytest.approx(0.0, abs=1e-12)
    assert sum(b["count"] for b in bins_mc) == len(y_mc)


def test_compute_ece_analytical_hand_verified_bins() -> None:
    """Verify exact per-bin statistics, empty bins, and left-closed first bin boundary."""
    # n_bins=2 => Bin 0: [0.0, 0.5], Bin 1: (0.5, 1.0]
    # Sample 0: conf=0.5 (lands in Bin 0), pred=0, y=0 (correct)
    # Sample 1: conf=0.5 (lands in Bin 0), pred=0, y=1 (wrong) => Bin 0 acc=0.5, conf=0.5, gap=0.0
    # Sample 2: conf=0.9 (lands in Bin 1), pred=1, y=1 (correct)
    # Sample 3: conf=0.9 (lands in Bin 1), pred=1, y=0 (wrong) => Bin 1 acc=0.5, conf=0.9, gap=0.4
    # ECE = (2/4)*0.0 + (2/4)*0.4 = 0.2
    probs = np.array(
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.1, 0.9],
            [0.1, 0.9],
        ],
        dtype=np.float64,
    )
    y_true = np.array([0, 1, 1, 0], dtype=np.int64)

    ece, bins = compute_ece(y_true, probs, n_bins=2, strategy="uniform")
    assert ece == pytest.approx(0.2, abs=1e-12)
    assert len(bins) == 2
    assert bins[0]["bin_index"] == 0
    assert bins[0]["lower"] == pytest.approx(0.0)
    assert bins[0]["upper"] == pytest.approx(0.5)
    assert bins[0]["count"] == 2
    assert bins[0]["avg_confidence"] == pytest.approx(0.5)
    assert bins[0]["avg_accuracy"] == pytest.approx(0.5)
    assert bins[0]["gap"] == pytest.approx(0.0)

    assert bins[1]["bin_index"] == 1
    assert bins[1]["count"] == 2
    assert bins[1]["avg_confidence"] == pytest.approx(0.9)
    assert bins[1]["avg_accuracy"] == pytest.approx(0.5)
    assert bins[1]["gap"] == pytest.approx(0.4)

    # With n_bins=4, bins [0, 0.25] and (0.5, 0.75] are empty -> None avg stats and 0.0 gap
    ece4, bins4 = compute_ece(y_true, probs, n_bins=4, strategy="uniform")
    assert ece4 == pytest.approx(0.2, abs=1e-12)
    empty_bins = [b for b in bins4 if b["count"] == 0]
    assert len(empty_bins) == 2
    for b in empty_bins:
        assert b["avg_confidence"] is None
        assert b["avg_accuracy"] is None
        assert b["gap"] == 0.0


def test_compute_ece_quantile_binning_and_tied_edges() -> None:
    """Quantile binning collapses tied edges cleanly, including constant confidence."""
    # All identical confidences -> collapses cleanly to 1 bin
    probs_const = np.tile([0.2, 0.8], (10, 1))
    y_const = np.array([1] * 6 + [0] * 4, dtype=np.int64)
    ece_c, bins_c = compute_ece(y_const, probs_const, n_bins=10, strategy="quantile")
    assert len(bins_c) == 1
    assert bins_c[0]["count"] == 10
    assert ece_c == pytest.approx(abs(0.6 - 0.8), abs=1e-12)

    # Distinct + partially tied confidences
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.55, 0.99, size=60)
    raw[:20] = 0.75
    probs = np.column_stack((1.0 - raw, raw))
    y = (rng.uniform(size=60) < raw).astype(np.int64)
    ece_q, bins_q = compute_ece(y, probs, n_bins=6, strategy="quantile")
    assert 0.0 <= ece_q <= 1.0
    assert sum(b["count"] for b in bins_q) == 60
    assert all(b["count"] >= 0 for b in bins_q)


# ---------------------------------------------------------------------------
# 2. Proper scoring rules (Brier & NLL) & probability normalization policy
# ---------------------------------------------------------------------------


def test_brier_and_nll_exact_analytical_values() -> None:
    """Verify exact multi-class Brier score [0, 2] and NLL including 1e-15 clipping."""
    # Multi-class C=3:
    # Row 0: p=[0.7, 0.2, 0.1], y=0 => Brier = 0.3^2 + 0.2^2 + 0.1^2 = 0.14; NLL = -log(0.7)
    # Row 1: p=[0.1, 0.8, 0.1], y=2 => Brier = 0.1^2 + 0.8^2 + 0.9^2 = 1.46; NLL = -log(0.1)
    # Mean Brier = 0.80, Mean NLL = 0.5 * (-log(0.7) - log(0.1))
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], dtype=np.float64)
    y = np.array([0, 2], dtype=np.int64)
    res = audit_calibration(y, probs=probs, n_bins=5)

    expected_brier = 0.5 * (0.14 + 1.46)
    expected_nll = 0.5 * (-math.log(0.7) - math.log(0.1))
    assert res.brier_score == pytest.approx(expected_brier, abs=1e-12)
    assert res.nll == pytest.approx(expected_nll, abs=1e-12)

    # Worst possible deterministic wrong prediction => Brier == 2.0, NLL == -log(1e-15)
    probs_wrong = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    y_wrong = np.array([1, 0], dtype=np.int64)
    res_wrong = audit_calibration(y_wrong, probs=probs_wrong)
    assert res_wrong.brier_score == pytest.approx(2.0, abs=1e-12)
    assert res_wrong.nll == pytest.approx(-math.log(1e-15), abs=1e-10)
    assert math.isfinite(res_wrong.nll)

    # Binary 1D Brier equals 2 * mean((q - y)^2)
    q = np.array([0.8, 0.3], dtype=np.float64)
    y_b = np.array([1, 0], dtype=np.int64)
    res_bin = audit_calibration(y_b, probs=q)
    expected_bin_brier = 2.0 * float(np.mean((q - y_b) ** 2))
    assert res_bin.brier_score == pytest.approx(expected_bin_brier, abs=1e-12)


def test_probability_normalization_tolerance_and_rejection() -> None:
    """Minor drift (<=1e-3, bounds within 1e-6) renormalizes cleanly; larger drift raises."""
    y = np.array([0, 1], dtype=np.int64)
    # Row sum drift = 5e-4 <= 1e-3 and tiny -5e-7 within 1e-6 -> accepted & renormalized
    drifted = np.array([[0.7005, 0.3000], [-5e-7, 1.0 + 5e-7]], dtype=np.float64)
    ece, _ = compute_ece(y, drifted, n_bins=5)
    assert math.isfinite(ece)

    # Row sum drift > 1e-3 -> ValueError
    bad_sum = np.array([[0.705, 0.300], [0.2, 0.8]], dtype=np.float64)
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_ece(y, bad_sum)

    # Entry below -1e-6 -> ValueError
    bad_neg = np.array([[-1e-4, 1.0001], [0.2, 0.8]], dtype=np.float64)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_ece(y, bad_neg)

    # 1D binary out of bounds -> ValueError
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_ece(y, np.array([0.5, 1.01]))


# ---------------------------------------------------------------------------
# 3. Subject-aware ECE, dominant-subject masking, and single-class subjects
# ---------------------------------------------------------------------------


def test_pooled_vs_subject_macro_divergence_dominant_subject_masking() -> None:
    """Unequal epoch counts mask miscalibrated minority subjects in pooled ECE."""
    # Dominant 'sub-big': 1000 perfectly calibrated epochs at conf=0.8 (800 right) -> ECE=0.0
    # 4 minority subjects: 20 epochs each at conf=0.9 but only 10 right (acc=0.5) -> ECE=0.40 each
    n_big = 1000
    probs_big = np.full(n_big, 0.8, dtype=np.float64)
    y_big = np.array([1] * 800 + [0] * 200, dtype=np.int64)
    subj_big = ["sub-big"] * n_big

    probs_small_list, y_small_list, subj_small_list = [], [], []
    for k in range(4):
        probs_small_list.append(np.full(20, 0.9, dtype=np.float64))
        y_small_list.append(np.array([1] * 10 + [0] * 10, dtype=np.int64))
        subj_small_list.extend([f"sub-small-{k}"] * 20)

    probs = np.concatenate([probs_big] + probs_small_list)
    y = np.concatenate([y_big] + y_small_list)
    subjects = subj_big + subj_small_list

    res = audit_calibration(y, probs=probs, subjects=subjects, n_bins=10, max_pooled_macro_gap=0.05)

    # Analytical values:
    # pooled_ece = (1000/1080)*0.0 + (80/1080)*0.40 = 32/1080 ~= 0.0296296
    # subject_macro_ece = (0.0 + 4*0.40) / 5 = 0.32
    expected_pooled = 32.0 / 1080.0
    expected_macro = 0.32
    expected_std = float(np.std([0.0, 0.4, 0.4, 0.4, 0.4], ddof=0))

    assert res.n_subjects == 5
    assert res.pooled_ece == pytest.approx(expected_pooled, abs=1e-12)
    assert res.subject_macro_ece == pytest.approx(expected_macro, abs=1e-12)
    assert res.subject_ece_std == pytest.approx(expected_std, abs=1e-12)
    assert res.subject_ece_min == pytest.approx(0.0, abs=1e-12)
    assert res.subject_ece_max == pytest.approx(0.4, abs=1e-12)
    assert res.pooled_vs_macro_gap == pytest.approx(
        abs(expected_macro - expected_pooled), abs=1e-12
    )

    # Default fail_on_pooled_macro_gap=False -> WARNING + WARN status
    assert res.status == AuditStatus.WARN
    div_findings = [f for f in res.findings if f.code == "CALIBRATION_POOLED_MACRO_DIVERGENCE"]
    assert len(div_findings) == 1
    assert div_findings[0].severity == Severity.WARNING
    assert res.summary["gap_flagged"] is True

    # With fail_on_pooled_macro_gap=True -> ERROR + FAIL status + ExitCode 3
    res_fail = audit_calibration(
        y,
        probs=probs,
        subjects=subjects,
        n_bins=10,
        max_pooled_macro_gap=0.05,
        fail_on_pooled_macro_gap=True,
    )
    assert res_fail.status == AuditStatus.FAIL
    div_err = [f for f in res_fail.findings if f.code == "CALIBRATION_POOLED_MACRO_DIVERGENCE"]
    assert len(div_err) == 1
    assert div_err[0].severity == Severity.ERROR

    report = AuditReport(calibration=res_fail).finalize()
    assert report.exit_code == ExitCode.QUALITY_THRESHOLD_FAILED


def test_single_class_subjects_and_excluded_subjects() -> None:
    """Single-class subjects compute cleanly without crashing; small subjects are excluded."""
    # sub-A: 10 samples, all class 1 (single-class), conf=0.8, all right => ECE=0.2
    # sub-B: 10 samples, classes {0, 1}, conf=0.8, 8 right => ECE=0.0, n_classes_present=2
    # sub-tiny: 2 samples => excluded when min_samples_per_subject=5
    probs = np.array([0.8] * 10 + [0.8] * 10 + [0.9, 0.9], dtype=np.float64)
    y = np.array([1] * 10 + [1] * 8 + [0] * 2 + [1, 0], dtype=np.int64)
    subjects = ["sub-A"] * 10 + ["sub-B"] * 10 + ["sub-tiny"] * 2

    subj_res = compute_subject_ece(y, probs, subjects, n_bins=5, min_samples_per_subject=5)
    assert subj_res["n_subjects_evaluated"] == 2
    assert subj_res["excluded_subjects"] == ["sub-tiny"]
    assert subj_res["per_subject_ece"]["sub-A"]["n_classes_present"] == 1
    assert subj_res["per_subject_ece"]["sub-A"]["ece"] == pytest.approx(0.2, abs=1e-12)
    assert subj_res["per_subject_ece"]["sub-A"]["accuracy"] == pytest.approx(1.0)
    assert subj_res["per_subject_ece"]["sub-A"]["avg_confidence"] == pytest.approx(0.8)
    assert subj_res["per_subject_ece"]["sub-B"]["n_classes_present"] == 2
    assert subj_res["per_subject_ece"]["sub-B"]["ece"] == pytest.approx(0.0, abs=1e-12)
    assert subj_res["subject_macro_ece"] == pytest.approx(0.1, abs=1e-12)
    assert subj_res["subject_ece_std"] == pytest.approx(0.1, abs=1e-12)

    audit = audit_calibration(
        y, probs=probs, subjects=subjects, n_bins=5, min_samples_per_subject=5
    )
    codes = {f.code: f.severity for f in audit.findings}
    assert codes["CALIBRATION_SUBJECTS_EXCLUDED"] == Severity.WARNING
    # 1 of 2 evaluated subjects (50%) is single-class -> escalated WARNING, divergence suppressed
    assert codes["CALIBRATION_SINGLE_CLASS_SUBJECT"] == Severity.WARNING
    assert "CALIBRATION_POOLED_MACRO_DIVERGENCE" not in codes
    assert audit.n_subjects == 3
    assert audit.summary["n_subjects_evaluated"] == 2

    # When < 50% of evaluated subjects are single-class (1 of 3), finding stays INFO
    probs_3 = np.concatenate([probs[:20], np.array([0.8] * 10)])
    y_3 = np.concatenate([y[:20], np.array([1] * 8 + [0] * 2)])
    subj_3 = ["sub-A"] * 10 + ["sub-B"] * 10 + ["sub-C"] * 10
    audit_third = audit_calibration(y_3, probs=probs_3, subjects=subj_3, n_bins=5)
    codes_third = {f.code: f.severity for f in audit_third.findings}
    assert codes_third["CALIBRATION_SINGLE_CLASS_SUBJECT"] == Severity.INFO

    # Edge case: ALL subjects excluded -> None macro metrics, no crash or NaN
    audit_all_excl = audit_calibration(
        y, probs=probs, subjects=subjects, n_bins=5, min_samples_per_subject=50
    )
    assert audit_all_excl.subject_macro_ece is None
    assert audit_all_excl.subject_ece_std is None
    assert audit_all_excl.pooled_vs_macro_gap is None
    assert audit_all_excl.per_subject_ece == {}
    assert audit_all_excl.status == AuditStatus.WARN


# ---------------------------------------------------------------------------
# 4. Validation-only TemperatureScaler tests
# ---------------------------------------------------------------------------


def test_temperature_scaler_overconfident_reduces_nll_and_preserves_argmax() -> None:
    """Overconfident logits yield T > 1, lower val NLL & test ECE, and 100% argmax invariance."""
    rng = np.random.default_rng(42)
    n_val, n_test, n_classes = 600, 600, 3

    # Generate true calibrated logits, then inflate by 4x to create severe overconfidence
    true_logits_val = rng.normal(0.0, 1.2, size=(n_val, n_classes))
    exp_v = np.exp(true_logits_val - true_logits_val.max(axis=1, keepdims=True))
    p_true_val = exp_v / exp_v.sum(axis=1, keepdims=True)
    y_val = np.array([rng.choice(n_classes, p=p) for p in p_true_val], dtype=np.int64)
    overconf_val = 4.0 * true_logits_val

    true_logits_test = rng.normal(0.0, 1.2, size=(n_test, n_classes))
    exp_t = np.exp(true_logits_test - true_logits_test.max(axis=1, keepdims=True))
    p_true_test = exp_t / exp_t.sum(axis=1, keepdims=True)
    y_test = np.array([rng.choice(n_classes, p=p) for p in p_true_test], dtype=np.int64)
    overconf_test = 4.0 * true_logits_test

    scaler = TemperatureScaler().fit(overconf_val, y_val)
    assert scaler.is_fitted_ is True
    assert scaler.converged_ is True
    assert scaler.temperature_ > 2.0  # should be near 4.0
    assert scaler.val_nll_before_ is not None
    assert scaler.val_nll_after_ is not None
    assert scaler.val_nll_after_ < scaler.val_nll_before_

    cal_probs = scaler.transform(overconf_test)
    assert cal_probs.dtype == np.float64
    assert cal_probs.shape == (n_test, n_classes)
    assert np.allclose(cal_probs.sum(axis=1), 1.0, atol=1e-12)
    # predict_proba alias matches transform identically
    assert np.array_equal(scaler.predict_proba(overconf_test), cal_probs)

    # Top-1 predictions MUST be 100% invariant under positive temperature scaling
    assert np.array_equal(np.argmax(cal_probs, axis=1), np.argmax(overconf_test, axis=1))

    # End-to-end audit_calibration with validation-only temperature scaling
    subjects_test = [f"sub-{i % 6:02d}" for i in range(n_test)]
    res = audit_calibration(
        y_test,
        logits=overconf_test,
        subjects=subjects_test,
        val_logits=overconf_val,
        val_y_true=y_val,
        n_bins=15,
    )
    ts = res.temperature_scaling
    assert ts is not None
    assert ts.fit_split == "val"
    assert ts.temperature == pytest.approx(scaler.temperature_, abs=1e-12)
    assert ts.val_nll_after <= ts.val_nll_before
    assert ts.test_ece_after < ts.test_ece_before
    assert ts.test_nll_after < ts.test_nll_before
    assert ts.test_brier_after < ts.test_brier_before
    assert ts.test_subject_macro_ece_before is not None
    assert ts.test_subject_macro_ece_after is not None
    assert ts.test_subject_macro_ece_after < ts.test_subject_macro_ece_before

    # Train/val-only invariance: mutating test logits/labels must NOT alter fitted temperature
    res_other_test = audit_calibration(
        (y_test + 1) % n_classes,
        logits=-overconf_test,
        val_logits=overconf_val,
        val_y_true=y_val,
    )
    assert res_other_test.temperature_scaling is not None
    assert res_other_test.temperature_scaling.temperature == pytest.approx(
        ts.temperature, abs=1e-15
    )
    assert res_other_test.temperature_scaling.val_nll_before == pytest.approx(
        ts.val_nll_before, abs=1e-15
    )
    assert res_other_test.temperature_scaling.val_nll_after == pytest.approx(
        ts.val_nll_after, abs=1e-15
    )


def test_temperature_scaler_binary_1d_and_boundary_regimes() -> None:
    """Verify 1D binary logit promotion, underconfident T<1, flat logits, and extreme bounds."""
    rng = np.random.default_rng(123)
    # 1D binary underconfident logits
    z_true = rng.normal(0.0, 2.0, size=400)
    y_bin = (rng.uniform(size=400) < _sigmoid(z_true)).astype(np.int64)
    z_under = 0.25 * z_true

    scaler_bin = TemperatureScaler().fit(z_under, y_bin)
    assert scaler_bin.temperature_ < 0.6
    assert scaler_bin.val_nll_after_ <= scaler_bin.val_nll_before_
    probs_1d = scaler_bin.transform(z_under)
    expected_pos = _sigmoid(z_under / scaler_bin.temperature_)
    assert np.allclose(probs_1d[:, 1], expected_pos, atol=1e-12)
    assert np.allclose(probs_1d[:, 0], 1.0 - expected_pos, atol=1e-12)

    # Constant equal logits across classes -> flat NLL -> stays cleanly at T == 1.0
    flat_logits = np.full((20, 3), 5.0, dtype=np.float64)
    y_flat = np.arange(20) % 3
    scaler_flat = TemperatureScaler().fit(flat_logits, y_flat)
    assert scaler_flat.temperature_ == pytest.approx(1.0, abs=1e-12)
    assert scaler_flat.val_nll_after_ == pytest.approx(scaler_flat.val_nll_before_, abs=1e-12)

    # 100% linearly separable logits -> optimal T at min_temperature bound
    sep_logits = np.array([[5.0, -5.0], [-5.0, 5.0]] * 10, dtype=np.float64)
    y_sep = np.array([0, 1] * 10, dtype=np.int64)
    scaler_sep = TemperatureScaler(min_temperature=0.05, max_temperature=50.0).fit(
        sep_logits, y_sep
    )
    assert scaler_sep.temperature_ == pytest.approx(0.05, rel=1e-4)
    assert scaler_sep.val_nll_after_ <= scaler_sep.val_nll_before_

    # 0% accurate logits -> optimal T at max_temperature bound
    scaler_adv = TemperatureScaler(min_temperature=0.05, max_temperature=50.0).fit(
        sep_logits, 1 - y_sep
    )
    assert scaler_adv.temperature_ == pytest.approx(50.0, rel=1e-4)
    assert scaler_adv.val_nll_after_ < scaler_adv.val_nll_before_

    # Numerical stability on extreme logit magnitudes (no overflow / NaN)
    huge_logits = np.array([[1e5, 0.0, -1e5], [0.0, 1e5, -1e5]], dtype=np.float64)
    probs_huge = scaler_flat.transform(huge_logits)
    assert np.all(np.isfinite(probs_huge))
    assert np.allclose(probs_huge, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # Constrained bounds excluding T=1.0 (e.g. min_temperature=2.0)
    scaler_shifted = TemperatureScaler(
        init_temperature=3.0, min_temperature=2.0, max_temperature=10.0
    ).fit(sep_logits, 1 - y_sep)
    assert 2.0 <= scaler_shifted.temperature_ <= 10.0
    assert scaler_shifted.val_nll_after_ < scaler_shifted.val_nll_before_


def test_single_class_dataset_and_single_subject_ddof0() -> None:
    """Single-class dataset without subjects emits INFO; single subject has std == 0.0."""
    probs = np.array([[0.8, 0.2], [0.7, 0.3], [0.9, 0.1]], dtype=np.float64)
    y_single = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # integral floats accepted

    res = audit_calibration(y_single, probs=probs, n_bins=5)
    assert res.status == AuditStatus.PASS
    assert any(
        f.code == "CALIBRATION_SINGLE_CLASS_DATASET" and f.severity == Severity.INFO
        for f in res.findings
    )

    # Single integer subject -> population std (ddof=0) == 0.0
    subj_res = compute_subject_ece(y_single, probs, subjects=[42, 42, 42], n_bins=5)
    assert subj_res["n_subjects_evaluated"] == 1
    assert subj_res["subject_ece_std"] == pytest.approx(0.0, abs=1e-15)
    assert "42" in subj_res["per_subject_ece"]


# ---------------------------------------------------------------------------
# 5. Thresholds, AuditReport JSON roundtrip, and input validation
# ---------------------------------------------------------------------------


def test_audit_calibration_max_ece_threshold_and_json_roundtrip() -> None:
    """max_ece triggers quality ERROR; AuditReport.to_json(strict_finite=True) roundtrips."""
    probs = np.tile([0.1, 0.9], (20, 1))
    y = np.array([1] * 10 + [0] * 10, dtype=np.int64)  # ECE = 0.40
    subjects = ["sub-01"] * 10 + ["sub-02"] * 10

    res = audit_calibration(y, probs=probs, subjects=subjects, max_ece=0.10)
    assert res.status == AuditStatus.FAIL
    err_codes = [f.code for f in res.findings if f.severity == Severity.ERROR]
    assert "CALIBRATION_ECE_THRESHOLD_EXCEEDED" in err_codes

    report = AuditReport(calibration=res).finalize()
    assert report.exit_code == ExitCode.QUALITY_THRESHOLD_FAILED
    raw_json = report.to_json(strict_finite=True)
    rebuilt = AuditReport.from_json(raw_json)
    assert rebuilt == report


def test_audit_calibration_both_probs_and_logits() -> None:
    """When both probs and logits are passed, probs drive pre-scaling metrics and logits scale."""
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    probs = np.array([[0.8, 0.2], [0.2, 0.8], [0.8, 0.2], [0.2, 0.8]], dtype=np.float64)
    y = np.array([0, 1, 0, 0], dtype=np.int64)

    res = audit_calibration(
        y, probs=probs, logits=logits, val_logits=logits, val_y_true=y, n_bins=5
    )
    ece_expected, _ = compute_ece(y, probs, n_bins=5)
    assert res.pooled_ece == pytest.approx(ece_expected, abs=1e-12)
    assert res.temperature_scaling is not None


def test_calibration_input_validation_errors() -> None:
    """Reject NaN/Inf, empty inputs, bad shapes, booleans, unfitted transform, and missing args."""
    valid_p = np.array([[0.7, 0.3], [0.2, 0.8]])
    valid_y = np.array([0, 1])

    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_ece(valid_y, np.array([[np.nan, 0.3], [0.2, 0.8]]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        audit_calibration(valid_y, logits=np.array([[np.inf, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="non-empty"):
        compute_ece([], [])
    with pytest.raises(ValueError, match="At least one"):
        audit_calibration(valid_y)
    with pytest.raises(ValueError, match="together"):
        audit_calibration(valid_y, logits=valid_p, val_logits=valid_p)
    with pytest.raises(ValueError, match="Held-out test 'logits'"):
        audit_calibration(valid_y, probs=valid_p, val_logits=valid_p, val_y_true=valid_y)
    with pytest.raises(ValueError, match="at least 2"):
        compute_ece(np.array([0, 0]), np.array([[1.0], [1.0]]))
    with pytest.raises(ValueError, match="booleans"):
        compute_ece(np.array([True, False]), valid_p)
    with pytest.raises(ValueError, match="class index"):
        compute_ece(np.array([0, 2]), valid_p)
    with pytest.raises(ValueError, match="n_bins"):
        compute_ece(valid_y, valid_p, n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        compute_ece(valid_y, valid_p, n_bins=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strategy"):
        compute_ece(valid_y, valid_p, strategy="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="None"):
        compute_subject_ece(valid_y, valid_p, np.array(["s1", None], dtype=object))

    unfitted = TemperatureScaler()
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.transform(valid_p)

    fitted = TemperatureScaler().fit(valid_p, valid_y)
    with pytest.raises(ValueError, match="classes"):
        fitted.transform(np.zeros((2, 3)))

    with pytest.raises(ValueError, match="strictly positive"):
        TemperatureScaler(init_temperature=0.0)
    with pytest.raises(ValueError, match="finite"):
        TemperatureScaler(init_temperature=float("nan"))
    with pytest.raises(ValueError, match="min_temperature < max_temperature"):
        TemperatureScaler(min_temperature=5.0, max_temperature=1.0)
    with pytest.raises(ValueError, match="non-integer"):
        compute_ece(np.array([0.5, 1.0]), valid_p)
    with pytest.raises(ValueError, match="non-negative"):
        compute_ece(np.array([-1, 0]), valid_p)
    with pytest.raises(ValueError, match="does not match"):
        audit_calibration(valid_y, probs=valid_p, logits=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="val_logits class count"):
        audit_calibration(
            valid_y, logits=valid_p, val_logits=np.zeros((2, 3)), val_y_true=valid_y
        )
    with pytest.raises(ValueError, match="val_y_true length"):
        audit_calibration(
            valid_y, logits=valid_p, val_logits=valid_p, val_y_true=np.array([0])
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_subject_ece(valid_y, valid_p, np.array([1.0, np.nan]))
