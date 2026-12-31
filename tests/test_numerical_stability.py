"""Regression tests for numerical stability, calibration guards, overlap, CLI, and schema."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import eeg_leakguard
from eeg_leakguard import cli
from eeg_leakguard.calibration import (
    audit_calibration,
    compute_subject_ece,
    compute_subject_level_calibration,
)
from eeg_leakguard.ood import KNNScorer, MahalanobisScorer, audit_ood
from eeg_leakguard.overlap import audit_near_duplicates, audit_window_overlap
from eeg_leakguard.schema import (
    PACKAGE_VERSION,
    AuditReport,
    AuditStatus,
    ExitCode,
    Finding,
    OverlapAuditResult,
    Severity,
    SplitAuditResult,
    TemperatureScalingResult,
    get_audit_report_json_schema,
)
from eeg_leakguard.splits import audit_cv_splits, audit_splits


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1.0, 1e6, 1e100])
def test_mahalanobis_ledoit_wolf_scale_invariance(scale: float) -> None:
    """Ledoit-Wolf Mahalanobis scores and alpha are invariant across 109 orders of magnitude."""
    rng = np.random.default_rng(12345)
    X_train = rng.normal(0.0, 1.0, size=(40, 12))
    y_train = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    X_id = rng.normal(0.0, 1.0, size=(15, 12))
    X_ood = rng.normal(4.0, 1.0, size=(15, 12))

    ref = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_train, y_train)
    ref_id = ref.score(X_id)
    ref_ood = ref.score(X_ood)

    scaled = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_train * scale, y_train)
    s_id = scaled.score(X_id * scale)
    s_ood = scaled.score(X_ood * scale)

    assert np.all(np.isfinite(s_id))
    assert np.all(np.isfinite(s_ood))
    assert scaled.shrinkage_alpha_ is not None and ref.shrinkage_alpha_ is not None
    assert scaled.shrinkage_alpha_ == pytest.approx(ref.shrinkage_alpha_, abs=1e-12)
    np.testing.assert_allclose(s_id, ref_id, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(s_ood, ref_ood, rtol=1e-11, atol=1e-11)

    res = audit_ood(
        method="mahalanobis",
        X_train=X_train * scale,
        y_train=y_train,
        X_id_test=X_id * scale,
        X_ood_test=X_ood * scale,
        covariance_method="ledoit_wolf",
    )
    assert res.auroc == pytest.approx(1.0, abs=1e-12)
    assert res.status == AuditStatus.PASS


def test_mahalanobis_ledoit_wolf_matches_sklearn_across_scales() -> None:
    """Analytical shrinkage alpha matches sklearn.covariance.LedoitWolf when installed."""
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(7)
    X_base = rng.normal(0.0, 1.0, size=(30, 15))
    for scale in (1e-9, 1e-6, 1.0, 1e6, 1e100):
        X = X_base * scale
        ours = MahalanobisScorer(covariance_method="ledoit_wolf", class_conditional=False).fit(X)
        sk = sklearn_cov.LedoitWolf().fit(X_base)
        assert ours.shrinkage_alpha_ is not None
        assert ours.shrinkage_alpha_ == pytest.approx(float(sk.shrinkage_), abs=1e-12)


def test_mahalanobis_ridge_scale_mismatch_warning_on_volt_scale() -> None:
    """Ridge Mahalanobis emits OOD_RIDGE_SCALE_MISMATCH on Volt-scale EEG (~1e-6 V)."""
    rng = np.random.default_rng(9)
    X_tr = rng.normal(0.0, 1e-6, size=(30, 8))
    X_id = rng.normal(0.0, 1e-6, size=(15, 8))
    X_ood = rng.normal(5e-6, 1e-6, size=(15, 8))

    res = audit_ood(
        method="mahalanobis",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        covariance_method="ridge",
        ridge_eps=1e-4,
    )
    codes = {f.code for f in res.findings}
    assert "OOD_RIDGE_SCALE_MISMATCH" in codes
    assert res.status == AuditStatus.WARN


def test_mahalanobis_ridge_overflow_safe_at_1e155() -> None:
    """Ridge Mahalanobis scales residuals before R^T R at 1e155 without overflow or NaN."""
    rng = np.random.default_rng(101)
    X_tr = rng.normal(0.0, 1.0, size=(40, 10))
    X_id = rng.normal(0.0, 1.0, size=(15, 10))
    X_ood = rng.normal(5.0, 1.0, size=(15, 10))

    scale = 1e155
    scorer = MahalanobisScorer(covariance_method="ridge", ridge_eps=1e-4).fit(X_tr * scale)
    s_id = scorer.score(X_id * scale)
    s_ood = scorer.score(X_ood * scale)
    assert np.all(np.isfinite(s_id))
    assert np.all(np.isfinite(s_ood))
    assert scorer.covariance_ is None
    assert any(w["code"] == "OOD_MAHALANOBIS_COV_OVERFLOW" for w in scorer.warnings_)

    res = audit_ood(
        method="mahalanobis",
        X_train=X_tr * scale,
        X_id_test=X_id * scale,
        X_ood_test=X_ood * scale,
        covariance_method="ridge",
        ridge_eps=1e-4,
    )
    assert res.auroc == pytest.approx(1.0, abs=1e-12)

    # Also verify rank-deficient p > n at 1e155 falls back cleanly with finite scores
    X_tr_wide = rng.normal(0.0, 1.0, size=(12, 20)) * scale
    wide_scorer = MahalanobisScorer(covariance_method="ridge", ridge_eps=1e-4).fit(X_tr_wide)
    s_wide = wide_scorer.score(rng.normal(0.0, 1.0, size=(6, 20)) * scale)
    assert np.all(np.isfinite(s_wide))


def test_exact_1nn_dc_offset_no_false_positive() -> None:
    """Large DC offset (1e16 + signal) does not trigger false 1-NN exact-match warnings."""
    offset = 1e16
    X_tr = offset + np.array([[0.0, 2.0], [4.0, 6.0], [8.0, 10.0], [12.0, 14.0]])
    X_id = offset + np.array([[16.0, 18.0], [20.0, 22.0], [24.0, 26.0], [28.0, 30.0]])
    X_ood = offset + np.array([[100.0, 102.0], [104.0, 106.0]])

    res = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        k=1,
        knn_metric="l2",
        knn_normalize=False,
    )
    assert not any(f.code == "OOD_TRAIN_TEST_EXACT_MATCH" for f in res.findings)


def test_ood_exact_match_skipped_and_pseudoreplication_warning() -> None:
    """Emit INFO when 1-NN exact check exceeds 2M pairs and WARNING on low unique groups."""
    rng = np.random.default_rng(77)
    X_tr_big = rng.normal(0.0, 1.0, size=(1500, 2))
    X_id_big = rng.normal(0.0, 1.0, size=(1500, 2))
    X_ood_big = rng.normal(4.0, 1.0, size=(20, 2))
    res_skip = audit_ood(
        method="mahalanobis",
        X_train=X_tr_big,
        X_id_test=X_id_big,
        X_ood_test=X_ood_big,
    )
    skip_findings = [f for f in res_skip.findings if f.code == "OOD_EXACT_MATCH_SKIPPED"]
    assert len(skip_findings) == 1
    assert skip_findings[0].severity == Severity.INFO
    assert skip_findings[0].category == "info"

    # Pseudoreplication: 100 epochs > p=24, but only 8 unique subjects < p=24
    X_tr = rng.normal(0.0, 1.0, size=(100, 24))
    X_id = rng.normal(0.0, 1.0, size=(20, 24))
    X_ood = rng.normal(3.0, 1.0, size=(20, 24))
    few_groups = np.repeat([f"sub-{i}" for i in range(8)], [13, 13, 13, 13, 12, 12, 12, 12])
    res_pseudo = audit_ood(
        method="mahalanobis",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        id_train_groups=few_groups,
    )
    pseudo = [f for f in res_pseudo.findings if f.code == "OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N"]
    assert len(pseudo) == 1
    assert pseudo[0].severity == Severity.WARNING
    assert res_pseudo.summary["n_unique_train_groups"] == 8

    # Enough unique subjects (>= p) should not warn
    many_groups = np.array([f"sub-{i % 30}" for i in range(100)])
    res_ok = audit_ood(
        method="mahalanobis",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        id_train_groups=many_groups,
    )
    assert not any(f.code == "OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N" for f in res_ok.findings)


def test_knn_norm_overflow_1e300_query_zero_warning_and_exact_match() -> None:
    """KNNScorer handles 1e300 without overflow, warns on query zeros, and flags exact matches."""
    X_tr = np.array([[1e300, 0.0], [0.99e300, 0.01e300], [1e300, 0.02e300]])
    X_id = np.array([[1e300, 0.01e300]])
    X_ood = np.array([[-1e300, 0.0]])
    res = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        k=1,
        knn_metric="cosine",
    )
    assert res.auroc == pytest.approx(1.0)
    assert np.isfinite(res.id_score_stats["mean"])
    assert np.isfinite(res.ood_score_stats["mean"])

    scorer = KNNScorer(k=1, metric="cosine").fit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    scores = scorer.score(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert np.all(np.isfinite(scores))
    assert any(w["code"] == "OOD_KNN_ZERO_NORM_VECTORS" for w in scorer.warnings_)

    rng = np.random.default_rng(11)
    X_ref = rng.normal(0.0, 1.0, size=(20, 4))
    res_dup = audit_ood(
        method="knn",
        X_train=X_ref,
        X_id_test=X_ref[:10].copy(),
        X_ood_test=rng.normal(5.0, 1.0, size=(10, 4)),
        k=1,
        knn_metric="l2",
    )
    dup_findings = [f for f in res_dup.findings if f.code == "OOD_TRAIN_TEST_EXACT_MATCH"]
    assert len(dup_findings) == 1
    assert dup_findings[0].severity == Severity.WARNING
    assert dup_findings[0].category == "quality"


def test_calibration_single_class_with_subjects_and_macro_proper_scores() -> None:
    """CALIBRATION_SINGLE_CLASS_DATASET fires even with subjects; macro Brier/NLL populated."""
    probs = np.array([[0.8, 0.2], [0.7, 0.3], [0.9, 0.1], [0.6, 0.4]])
    y = np.zeros(4, dtype=np.int64)
    subjects = ["s1", "s1", "s2", "s2"]

    sub_res = compute_subject_ece(y, probs, subjects, n_bins=5)
    assert "brier_score" in sub_res["per_subject_ece"]["s1"]
    assert "nll" in sub_res["per_subject_ece"]["s1"]
    assert sub_res["subject_macro_brier"] is not None
    assert sub_res["subject_macro_nll"] is not None

    res = audit_calibration(y, probs=probs, subjects=subjects, n_bins=5)
    codes = {f.code: f.severity for f in res.findings}
    assert codes["CALIBRATION_SINGLE_CLASS_DATASET"] == Severity.INFO
    assert codes["CALIBRATION_SMALL_SAMPLE_BIAS"] == Severity.INFO
    assert codes["CALIBRATION_SMALL_POOLED_SAMPLE_BIAS"] == Severity.INFO
    assert codes["CALIBRATION_SINGLE_CLASS_SUBJECT"] == Severity.WARNING
    assert "CALIBRATION_POOLED_MACRO_DIVERGENCE" not in codes
    assert res.summary["subject_macro_brier"] == pytest.approx(sub_res["subject_macro_brier"])
    assert res.summary["subject_macro_nll"] == pytest.approx(sub_res["subject_macro_nll"])


def test_calibration_single_class_cohort_suppresses_divergence_and_computes_cox() -> None:
    """100% single-class subjects escalate warning, suppress divergence, and attach Cox stats."""
    rng = np.random.default_rng(55)
    # 20 subjects, 10 epochs each, single diagnosis per subject (10 class 0, 10 class 1)
    subj_labels = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    subjects = np.repeat([f"sub-{i:02d}" for i in range(20)], 10)
    y = np.repeat(subj_labels, 10)
    base = np.where(y[:, None] == 1, np.array([-1.5, 1.5]), np.array([1.5, -1.5]))
    logits = base + rng.normal(0.0, 0.8, size=(200, 2))
    val_logits = rng.normal(0.0, 1.5, size=(60, 2))
    val_y = rng.integers(0, 2, size=60)

    res = audit_calibration(
        y,
        logits=logits,
        subjects=subjects,
        val_logits=val_logits,
        val_y_true=val_y,
        n_bins=10,
        max_pooled_macro_gap=0.01,
    )
    codes = {f.code: f.severity for f in res.findings}
    assert codes["CALIBRATION_SINGLE_CLASS_SUBJECT"] == Severity.WARNING
    assert "CALIBRATION_POOLED_MACRO_DIVERGENCE" not in codes
    assert res.summary["divergence_suppressed_single_class"] is True
    assert res.summary["gap_flagged"] is False
    assert res.subject_level_summary is not None
    assert res.subject_level_summary["n_subjects"] == 20
    assert res.subject_level_summary["calibration_method"] == "cox_binary_logistic"
    assert res.subject_level_summary["calibration_intercept"] is not None
    assert res.subject_level_summary["calibration_slope"] is not None

    # TemperatureScalingResult stores per-subject macro NLL & Brier before/after
    ts = res.temperature_scaling
    assert ts is not None
    assert ts.test_subject_macro_nll_before is not None
    assert ts.test_subject_macro_nll_after is not None
    assert ts.test_subject_macro_brier_before is not None
    assert ts.test_subject_macro_brier_after is not None
    assert ts.test_subject_macro_nll_before == pytest.approx(res.summary["subject_macro_nll"])
    assert ts.test_subject_macro_brier_before == pytest.approx(res.summary["subject_macro_brier"])

    # Direct call for 3-class single-label cohort
    y3 = np.repeat(np.array([0, 1, 2, 0, 1, 2, 0, 1, 2]), 5)
    s3 = np.repeat([f"p-{i}" for i in range(9)], 5)
    z3 = np.eye(3)[y3] * 2.0 + rng.normal(0.0, 1.0, size=(45, 3))
    slc3 = compute_subject_level_calibration(z3, y3, s3)
    assert slc3["n_subjects"] == 9
    assert slc3["n_classes"] == 3
    assert 0.0 <= slc3["subject_accuracy"] <= 1.0
    assert 0.0 <= slc3["subject_balanced_accuracy"] <= 1.0

    # Multi-label subject rejected by compute_subject_level_calibration
    with pytest.raises(ValueError, match="one label per subject"):
        compute_subject_level_calibration(z3[:4], np.array([0, 1, 0, 0]), ["s0", "s0", "s1", "s1"])


def test_calibration_small_sample_bias_warning_when_gap_exceeded() -> None:
    """Small-sample bias escalates to WARNING (quality) when pooled_vs_macro_gap > max_gap."""
    probs_big = np.vstack([np.tile([0.8, 0.2], (50, 1)), np.tile([0.2, 0.8], (50, 1))])
    y_big = np.array([0] * 40 + [1] * 10 + [1] * 40 + [0] * 10, dtype=np.int64)
    probs_small = np.tile([0.05, 0.95], (10, 1))
    y_small = np.array([0] * 9 + [1], dtype=np.int64)

    res = audit_calibration(
        np.concatenate([y_big, y_small]),
        probs=np.vstack([probs_big, probs_small]),
        subjects=["big"] * 100 + ["small"] * 10,
        n_bins=10,
        max_pooled_macro_gap=0.05,
    )
    bias = [f for f in res.findings if f.code == "CALIBRATION_SMALL_SAMPLE_BIAS"]
    assert len(bias) == 1
    assert bias[0].severity == Severity.WARNING
    assert bias[0].category == "quality"


def test_calibration_val_subjects_leakage_and_logits_nll_exactness() -> None:
    """Overlapping val_subjects triggers leakage ERROR (exit 2); logits use exact log-softmax."""
    rng = np.random.default_rng(3)
    logits = rng.normal(0.0, 2.0, size=(20, 3))
    y = rng.integers(0, 3, size=20)
    val_logits = rng.normal(0.0, 2.0, size=(12, 3))
    val_y = rng.integers(0, 3, size=12)

    res_leak = audit_calibration(
        y,
        logits=logits,
        subjects=["s1"] * 10 + ["s2"] * 10,
        val_logits=val_logits,
        val_y_true=val_y,
        val_subjects=["s2"] * 6 + ["s3"] * 6,
    )
    leak_findings = [
        f for f in res_leak.findings if f.code == "CALIBRATION_VAL_TEST_SUBJECT_LEAKAGE"
    ]
    assert len(leak_findings) == 1
    assert leak_findings[0].severity == Severity.ERROR
    assert leak_findings[0].category == "leakage"
    assert AuditReport(calibration=res_leak).finalize().exit_code == ExitCode.LEAKAGE_DETECTED

    extreme_logits = np.array([[100.0, 0.0], [0.0, 100.0]])
    extreme_y = np.array([1, 0], dtype=np.int64)
    res_nll = audit_calibration(
        extreme_y,
        logits=extreme_logits,
        val_logits=extreme_logits,
        val_y_true=extreme_y,
    )
    assert res_nll.nll == pytest.approx(100.0, abs=1e-9)
    assert res_nll.temperature_scaling is not None
    assert res_nll.temperature_scaling.test_nll_before == pytest.approx(res_nll.nll, abs=1e-12)


def test_overlap_n2000_exact_boundary_speed_and_exactness() -> None:
    """N=2000, V=0, guard_band=1.0 at exact boundary runs well under 0.25s with 0 violations."""
    starts = np.zeros(2000, dtype=np.float64)
    ends = np.ones(2000, dtype=np.float64)
    splits = np.array(["train"] * 1000 + ["test"] * 1000)
    starts[1000:] = 2.0
    ends[1000:] = 3.0

    t0 = time.perf_counter()
    res = audit_window_overlap(starts, ends, splits, guard_band=1.0)
    elapsed = time.perf_counter() - t0

    assert res.cross_split_interval_overlaps == 0
    assert res.guard_band_violations == 0
    assert res.summary["min_signed_gap_observed"] == pytest.approx(1.0)
    assert res.summary["min_non_overlapping_gap_observed"] == pytest.approx(1.0)
    assert elapsed < 0.25, f"Expected < 0.25s, took {elapsed:.4f}s"


def test_overlap_reports_non_overlapping_gap_in_guard_band_message() -> None:
    """WINDOW_GUARD_BAND_VIOLATION reports min non-overlapping gap, not negative overlap gap."""
    res = audit_window_overlap(
        np.array([0.0, 1.0, 10.0, 12.5]),
        np.array([3.0, 4.0, 12.0, 14.5]),
        np.array(["train", "test", "train", "test"]),
        guard_band=1.0,
    )
    assert res.cross_split_interval_overlaps == 1
    assert res.guard_band_violations == 1
    assert res.summary["min_signed_gap_observed"] == pytest.approx(-2.0)
    assert res.summary["min_non_overlapping_gap_observed"] == pytest.approx(0.5)
    gb_finding = next(f for f in res.findings if f.code == "WINDOW_GUARD_BAND_VIOLATION")
    assert "0.5" in gb_finding.message
    assert "-2.0" not in gb_finding.message


def test_near_duplicates_overflow_safe_at_1e300() -> None:
    """Cosine and Pearson near-duplicate detection never overflow on 1e300 amplitudes."""
    win = np.array(
        [
            [1e300, 2e300, 3e300],
            [1e300, 2e300, 3e300],
            [-3e300, 2e300, -1e300],
        ],
        dtype=np.float64,
    )
    splits = np.array(["train", "test", "test"])
    for metric in ("cosine", "pearson"):
        res = audit_near_duplicates(win, splits, metric=metric, threshold=0.99)
        assert res.exact_duplicate_pairs == 1
        assert res.max_cross_split_similarity is not None
        assert np.isfinite(res.max_cross_split_similarity)


def test_splits_causal_order_and_float_tolerance() -> None:
    """audit_splits enforces causal ordering and tolerates 0.3 - 0.1 == 0.19999999999999998."""
    res_tol = audit_splits(
        ["train", "test"],
        timestamps=[0.1, 0.3],
        min_temporal_gap=0.2,
    )
    assert res_tol.status == AuditStatus.PASS
    assert res_tol.summary["total_temporal_gap_violations"] == 0

    res_clean = audit_splits(
        ["train", "train", "val", "test"],
        subjects=["s1", "s1", "s1", "s1"],
        timestamps=[0.0, 2.0, 5.0, 10.0],
        min_temporal_gap=2.0,
        require_subject_disjoint=False,
        require_causal_order=True,
    )
    assert not any(f.code == "SPLIT_CAUSAL_ORDER_VIOLATION" for f in res_clean.findings)

    res_bad = audit_splits(
        ["train", "val", "test"],
        subjects=["s1", "s1", "s1"],
        timestamps=[10.0, 15.0, 5.0],
        require_subject_disjoint=False,
        require_causal_order=True,
    )
    assert any(
        f.code == "SPLIT_CAUSAL_ORDER_VIOLATION" and f.category == "leakage"
        for f in res_bad.findings
    )
    assert res_bad.status == AuditStatus.FAIL


def test_cv_splits_detects_intra_fold_duplicate_indices() -> None:
    """audit_cv_splits emits CV_DUPLICATE_INDICES WARNING when train/val contains duplicates."""
    res = audit_cv_splits(
        folds=[(np.array([0, 0, 1]), np.array([2, 3, 3]))],
        n_samples=4,
    )
    dup_findings = [f for f in res.findings if f.code == "CV_DUPLICATE_INDICES"]
    assert len(dup_findings) == 1
    assert dup_findings[0].severity == Severity.WARNING
    assert dup_findings[0].category == "quality"
    assert dup_findings[0].details["train_duplicates"] == 1
    assert dup_findings[0].details["val_duplicates"] == 1


def test_schema_strict_routes_by_category_and_rejects_bad_types() -> None:
    """strict=True routes quality warnings to exit 3; rejects None max_overlap and string bool."""
    rep_qual = AuditReport(
        splits=SplitAuditResult(
            status=AuditStatus.WARN,
            n_samples=10,
            findings=[
                Finding(
                    code="SPLIT_SINGLE_CLASS",
                    module="splits",
                    severity=Severity.WARNING,
                    category="quality",
                    message="Single class in test.",
                )
            ],
        )
    )
    assert rep_qual.resolve_exit_code(strict=False) == ExitCode.OK
    assert rep_qual.resolve_exit_code(strict=True) == ExitCode.QUALITY_THRESHOLD_FAILED

    with pytest.raises(ValueError, match="max_overlap_duration"):
        OverlapAuditResult.from_dict(
            {"status": "pass", "n_windows": 2, "max_overlap_duration": None}
        )

    with pytest.raises(ValueError, match="boolean"):
        TemperatureScalingResult.from_dict({"temperature": 1.0, "converged": "false"})

    txt = rep_qual.format_summary("text")
    md = rep_qual.format_summary("markdown")
    assert "SPLIT_SINGLE_CLASS" in txt
    assert "## eeg-leakguard Audit Report" in md
    assert "`SPLIT_SINGLE_CLASS`" in md
    with pytest.raises(ValueError, match="Unsupported summary format"):
        rep_qual.format_summary("html")  # type: ignore[arg-type]


def test_cli_tsv_strict_bool_argparse_exit4_formats_and_main(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI handles TSV, strict bools, argparse exit 4, and summary formats."""
    tsv_path = tmp_path / "participants.tsv"
    tsv_path.write_text(
        "split\tsubject\tsession\tblock\ttimestamp\tlabel\n"
        "train\tsub-01\tses-01\trun-01\t0.0\t0\n"
        "train\tsub-01\tses-01\trun-01\t2.0\t1\n"
        "test\tsub-02\tses-01\trun-01\t5.0\t0\n"
        "test\tsub-02\tses-01\trun-01\t7.0\t1\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"
    rc = cli.main(
        [
            "audit-splits",
            "--input",
            str(tsv_path),
            "--allow-session-overlap",
            "--allow-block-overlap",
            "--require-causal-order",
            "--format",
            "markdown",
            "--summary",
            "--out",
            str(out_json),
        ]
    )
    assert rc == int(ExitCode.OK)
    stdout = capsys.readouterr().out
    assert "## eeg-leakguard Audit Report" in stdout
    saved = AuditReport.read_json(out_json)
    assert saved.exit_code == ExitCode.OK

    bad_cfg = tmp_path / "bad_bool.json"
    bad_cfg.write_text(
        json.dumps({"splits": {"input": tsv_path.name, "allow_subject_overlap": "false"}}),
        encoding="utf-8",
    )
    rc_bool = cli.main(["audit-all", "--config", str(bad_cfg)])
    assert rc_bool == int(ExitCode.INPUT_VALIDATION_ERROR)
    rep_bool = AuditReport.from_json(capsys.readouterr().out)
    assert "boolean" in rep_bool.findings[0].message.lower()

    rc_bad_flag = cli.main(["audit-splits", "--nonexistent-flag"])
    assert rc_bad_flag == int(ExitCode.INPUT_VALIDATION_ERROR)
    rep_flag = AuditReport.from_json(capsys.readouterr().out)
    assert rep_flag.exit_code == ExitCode.INPUT_VALIDATION_ERROR

    rc_txt = cli.main(["audit-splits", "--input", str(tsv_path), "--format", "text"])
    assert rc_txt == int(ExitCode.OK)
    assert "eeg-leakguard Audit Report: PASS" in capsys.readouterr().out

    cal_npz = tmp_path / "cal.npz"
    np.savez(
        cal_npz,
        y_true=np.array([0, 1, 0, 1]),
        probs=np.tile([0.5, 0.5], (4, 1)),
        subjects=np.array(["s1", "s1", "s2", "s2"]),
    )
    rc_cal = cli.main(
        ["audit-calibration", "--input", str(cal_npz), "--min-samples-per-subject", "2"]
    )
    assert rc_cal == int(ExitCode.OK)
    capsys.readouterr()

    ood_npz = tmp_path / "ood.npz"
    np.savez(
        ood_npz,
        X_train=np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]),
        X_id_test=np.array([[0.05, 0.05]]),
        X_ood_test=np.array([[10.0, 10.0]]),
    )
    rc_ood = cli.main(
        [
            "audit-ood",
            "--input",
            str(ood_npz),
            "--method",
            "knn",
            "--k",
            "1",
            "--no-knn-normalize",
        ]
    )
    assert rc_ood == int(ExitCode.OK)
    capsys.readouterr()

    # --standardize flag and config key on audit-ood
    rng = np.random.default_rng(13)
    mix_npz = tmp_path / "ood_mix.npz"
    np.savez(
        mix_npz,
        X_train=np.column_stack([rng.normal(0.0, 1e-6, 30), rng.normal(0.0, 1e2, 30)]),
        X_id_test=np.column_stack([rng.normal(0.0, 1e-6, 20), rng.normal(0.0, 1e2, 20)]),
        X_ood_test=np.column_stack([rng.normal(5e-6, 1e-6, 20), rng.normal(0.0, 1e2, 20)]),
    )
    rc_std = cli.main(
        ["audit-ood", "--input", str(mix_npz), "--method", "mahalanobis", "--standardize"]
    )
    assert rc_std == int(ExitCode.OK)
    rep_std = AuditReport.from_json(capsys.readouterr().out)
    assert rep_std.ood is not None
    assert rep_std.ood.summary["standardize"] is True
    assert not any(f.code == "OOD_FEATURE_SCALE_DISPARITY" for f in rep_std.ood.findings)

    std_cfg = tmp_path / "ood_std.json"
    std_cfg.write_text(
        json.dumps({"ood": {"input": mix_npz.name, "method": "mahalanobis", "standardize": True}}),
        encoding="utf-8",
    )
    rc_std_cfg = cli.main(["audit-all", "--config", str(std_cfg)])
    assert rc_std_cfg == int(ExitCode.OK)
    rep_std_cfg = AuditReport.from_json(capsys.readouterr().out)
    assert rep_std_cfg.ood is not None
    assert rep_std_cfg.ood.summary["standardize"] is True

    src_dir = str(Path(eeg_leakguard.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    proc = subprocess.run(
        [sys.executable, "-m", "eeg_leakguard", "--version"],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
        timeout=30,
        env=env,
    )
    assert proc.stdout.strip() == f"eeg-leakguard {PACKAGE_VERSION}"


def test_format_summary_reports_untruncated_gap_total_and_real_schema_id() -> None:
    """format_summary uses summary.total_temporal_gap_violations (>100) + real schema $id."""
    ts = np.arange(30, dtype=np.float64) * 0.1
    splits = np.array(["train", "test"] * 15)
    sp = audit_splits(splits=splits, timestamps=ts, min_temporal_gap=10.0)
    assert len(sp.temporal_gap_violations) == 100
    assert sp.summary["total_temporal_gap_violations"] == 225
    assert sp.summary["temporal_gap_violations_truncated"] is True

    rep = AuditReport(splits=sp).finalize()
    txt = rep.format_summary("text")
    md = rep.format_summary("markdown")
    assert "gap_viol=225 (truncated)" in txt
    assert "gap_viol=225 (truncated)" in md

    schema = get_audit_report_json_schema()
    assert "eeg-leakguard.org" not in schema["$id"]
    assert "github.com/Llydo1/eeg-leakguard" in schema["$id"]


def test_cli_val_subjects_leakage_and_temporal_group_col(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI forwards val_subjects (bundled or --val-subjects file) and --temporal-group-col."""
    rng = np.random.default_rng(7)
    test_npz = tmp_path / "cal_test.npz"
    val_npz = tmp_path / "cal_val.npz"
    val_no_subj = tmp_path / "cal_val_nosubj.npz"
    val_subj_csv = tmp_path / "val_subj.csv"
    np.savez(
        test_npz,
        y_true=rng.integers(0, 2, size=10),
        logits=rng.normal(0.0, 1.0, size=(10, 2)),
        subjects=np.array(["s1"] * 5 + ["s2"] * 5),
    )
    np.savez(
        val_npz,
        y_true=rng.integers(0, 2, size=10),
        logits=rng.normal(0.0, 1.0, size=(10, 2)),
        subjects=np.array(["s2"] * 5 + ["s3"] * 5),
    )
    rc = cli.main(["audit-calibration", "--input", str(test_npz), "--val-input", str(val_npz)])
    out = json.loads(capsys.readouterr().out)
    assert rc == int(ExitCode.LEAKAGE_DETECTED)
    codes = {f["code"] for f in out["calibration"]["findings"]}
    assert "CALIBRATION_VAL_TEST_SUBJECT_LEAKAGE" in codes

    # Separate --val-subjects CSV file overrides subjects on --val-input
    np.savez(
        val_no_subj,
        y_true=rng.integers(0, 2, size=10),
        logits=rng.normal(0.0, 1.0, size=(10, 2)),
    )
    val_subj_csv.write_text(
        "subject\n" + "\n".join(["s1"] * 5 + ["s9"] * 5) + "\n", encoding="utf-8"
    )
    rc_flag = cli.main(
        [
            "audit-calibration",
            "--input",
            str(test_npz),
            "--val-input",
            str(val_no_subj),
            "--val-subjects",
            str(val_subj_csv),
        ]
    )
    out_flag = json.loads(capsys.readouterr().out)
    assert rc_flag == int(ExitCode.LEAKAGE_DETECTED)
    assert any(
        f["code"] == "CALIBRATION_VAL_TEST_SUBJECT_LEAKAGE"
        for f in out_flag["calibration"]["findings"]
    )

    # --val-subjects without --val-input returns exit 4
    rc_missing = cli.main(
        ["audit-calibration", "--input", str(test_npz), "--val-subjects", str(val_subj_csv)]
    )
    assert rc_missing == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    meta_csv = tmp_path / "splits_tgrp.csv"
    meta_csv.write_text(
        "split,subject,timestamp,tgrp\n"
        "train,s1,0.0,g1\n"
        "test,s2,0.1,g2\n",
        encoding="utf-8",
    )
    rc_grp = cli.main(
        [
            "audit-splits",
            "--input",
            str(meta_csv),
            "--min-temporal-gap",
            "5.0",
            "--temporal-group-col",
            "tgrp",
        ]
    )
    assert rc_grp == int(ExitCode.OK)
    capsys.readouterr()

    cfg_json = tmp_path / "cfg.json"
    rev_csv = tmp_path / "rev.csv"
    rev_csv.write_text(
        "split,timestamp,tgrp\n"
        "test,0.0,g1\n"
        "train,10.0,g1\n",
        encoding="utf-8",
    )
    cfg_json.write_text(
        json.dumps(
            {
                "splits": {
                    "input": rev_csv.name,
                    "temporal_group_keys": "tgrp",
                    "require_causal_order": True,
                    "causal_split_order": ["test", "train"],
                }
            }
        ),
        encoding="utf-8",
    )
    rc_cfg = cli.main(["audit-all", "--config", str(cfg_json)])
    assert rc_cfg == int(ExitCode.OK)
    capsys.readouterr()


def test_unified_gap_tolerance_unix_epoch_and_subnormal_ties() -> None:
    """ULP-based FP tolerance handles 0.1/0.3, Unix epoch 1.7e9 ms violations, and ties."""
    sp_01 = audit_splits(
        splits=["train", "test"], timestamps=[0.1, 0.3], min_temporal_gap=0.2
    )
    assert sp_01.summary["total_temporal_gap_violations"] == 0

    ov_01 = audit_window_overlap(
        starts=[0.0, 0.3], ends=[0.1, 0.5], splits=["train", "test"], guard_band=0.2
    )
    assert ov_01.guard_band_violations == 0

    # Unix-epoch timestamps [1.7e9, 1.7e9 + 0.1] pass at threshold 0.1
    t0 = 1.7e9
    sp_ep = audit_splits(
        splits=["train", "test"], timestamps=[t0, t0 + 0.1], min_temporal_gap=0.1
    )
    assert sp_ep.summary["total_temporal_gap_violations"] == 0

    # Unix-epoch exact boundary 2.0 ms passes within 4*ulp (~0.95 us), while 0.5 ms < 2.0 ms fails
    sp_ep_ok = audit_splits(
        splits=["train", "test"], timestamps=[t0, t0 + 0.002], min_temporal_gap=0.002
    )
    assert sp_ep_ok.summary["total_temporal_gap_violations"] == 0

    sp_ep_bad = audit_splits(
        splits=["train", "test"], timestamps=[t0, t0 + 0.0005], min_temporal_gap=0.002
    )
    assert sp_ep_bad.summary["total_temporal_gap_violations"] == 1

    ov_ep = audit_window_overlap(
        starts=[t0 - 1.0, t0 + 0.1],
        ends=[t0, t0 + 1.1],
        splits=["train", "test"],
        guard_band=0.1,
    )
    assert ov_ep.guard_band_violations == 0

    ov_ep_bad = audit_window_overlap(
        starts=[t0 - 1.0, t0 + 0.0005],
        ends=[t0, t0 + 1.0],
        splits=["train", "test"],
        guard_band=0.002,
    )
    assert ov_ep_bad.guard_band_violations == 1

    sub_gap = 2.2250738585072014e-308
    sp_tie = audit_splits(
        splits=["train", "test"], timestamps=[1.0, 1.0], min_temporal_gap=sub_gap
    )
    assert sp_tie.summary["total_temporal_gap_violations"] == 1

    ov_tie = audit_window_overlap(
        starts=[0.0, 1.0], ends=[1.0, 2.0], splits=["train", "test"], guard_band=sub_gap
    )
    assert ov_tie.guard_band_violations == 1

    sp_causal = audit_splits(
        splits=["test", "train"], timestamps=[0.0, 10.0], require_causal_order=True
    )
    assert sp_causal.summary["leakage_detected"] is True
    assert sp_causal.summary["any_leakage_detected"] is True
    assert sp_causal.summary["any_overlap_detected"] is True


def test_overlap_quantization_collapse_warning() -> None:
    """hash_quantization_decimals collapsing >=50% Volt-scale windows emits WARNING."""
    rng = np.random.default_rng(19)
    volt_windows = rng.normal(0.0, 1e-6, size=(10, 16))
    splits = ["train"] * 5 + ["test"] * 5
    res = audit_near_duplicates(
        volt_windows,
        splits,
        check_exact_hash=True,
        hash_quantization_decimals=2,
    )
    collapse = [f for f in res.findings if f.code == "OVERLAP_QUANTIZATION_COLLAPSE"]
    assert len(collapse) == 1
    assert collapse[0].severity == Severity.WARNING


def test_ood_1nn_exact_match_standardize_disparity_and_cov_overflow() -> None:
    """1-NN exact match works on k=10 & mahalanobis; standardize & overflow guard verified."""
    rng = np.random.default_rng(29)
    X_tr = rng.normal(0.0, 1.0, size=(30, 6))
    X_ood = rng.normal(6.0, 1.0, size=(20, 6))

    res_knn10 = audit_ood(
        method="knn", X_train=X_tr, X_id_test=X_tr[:15].copy(), X_ood_test=X_ood, k=10
    )
    assert any(f.code == "OOD_TRAIN_TEST_EXACT_MATCH" for f in res_knn10.findings)

    res_maha_dup = audit_ood(
        method="mahalanobis", X_train=X_tr, X_id_test=X_tr[:15].copy(), X_ood_test=X_ood
    )
    assert any(f.code == "OOD_TRAIN_TEST_EXACT_MATCH" for f in res_maha_dup.findings)

    X_mix_tr = np.column_stack(
        [rng.normal(0.0, 1e-6, size=40), rng.normal(0.0, 1e2, size=40)]
    )
    X_mix_id = np.column_stack(
        [rng.normal(0.0, 1e-6, size=30), rng.normal(0.0, 1e2, size=30)]
    )
    X_mix_ood = np.column_stack(
        [rng.normal(5e-6, 1e-6, size=30), rng.normal(0.0, 1e2, size=30)]
    )
    res_unstd = audit_ood(
        method="mahalanobis",
        X_train=X_mix_tr,
        X_id_test=X_mix_id,
        X_ood_test=X_mix_ood,
        standardize=False,
    )
    assert any(f.code == "OOD_FEATURE_SCALE_DISPARITY" for f in res_unstd.findings)

    res_std = audit_ood(
        method="mahalanobis",
        X_train=X_mix_tr,
        X_id_test=X_mix_id,
        X_ood_test=X_mix_ood,
        standardize=True,
    )
    assert not any(f.code == "OOD_FEATURE_SCALE_DISPARITY" for f in res_std.findings)
    assert res_std.auroc == pytest.approx(1.0, abs=1e-2)

    ref = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_tr)
    big = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_tr * 1e160)
    assert big.covariance_ is None
    assert any(w["code"] == "OOD_MAHALANOBIS_COV_OVERFLOW" for w in big.warnings_)
    np.testing.assert_allclose(big.score(X_tr[:5] * 1e160), ref.score(X_tr[:5]), rtol=1e-9)


def test_calibration_val_subjects_validation_and_probs_logits_mismatch() -> None:
    """Reject bad val_subjects combos, float32(nan) subjects, and warn on probs/logits mismatch."""
    rng = np.random.default_rng(31)
    logits = rng.normal(0.0, 2.0, size=(12, 3))
    y = rng.integers(0, 3, size=12)
    probs_ok = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs_ok /= probs_ok.sum(axis=1, keepdims=True)

    with pytest.raises(ValueError, match="length"):
        audit_calibration(
            y,
            logits=logits,
            val_logits=logits,
            val_y_true=y,
            val_subjects=[],
        )

    with pytest.raises(ValueError, match="val_logits"):
        audit_calibration(y, logits=logits, val_subjects=["s1"] * 12)

    with pytest.raises(ValueError, match="NaN or Inf"):
        audit_calibration(
            y,
            logits=logits,
            subjects=np.array([np.float32("nan")] + ["s1"] * 11, dtype=object),
        )

    with pytest.raises(ValueError, match="NaN or Inf"):
        audit_calibration(
            y,
            logits=logits,
            subjects=np.array([np.float32("nan")] * 12, dtype=np.float32),
        )

    res_ok = audit_calibration(
        y, probs=probs_ok, logits=logits, val_logits=logits, val_y_true=y
    )
    assert not any(f.code == "CALIBRATION_PROBS_LOGITS_MISMATCH" for f in res_ok.findings)
    assert res_ok.temperature_scaling is not None
    assert res_ok.nll == pytest.approx(res_ok.temperature_scaling.test_nll_before, abs=1e-12)

    probs_bad = np.full_like(probs_ok, 1.0 / 3.0)
    res_bad = audit_calibration(
        y, probs=probs_bad, logits=logits, val_logits=logits, val_y_true=y
    )
    mismatch = [f for f in res_bad.findings if f.code == "CALIBRATION_PROBS_LOGITS_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0].severity == Severity.WARNING


def test_ood_knn_standardize_small_id_tpr_and_ridge_extreme_scales() -> None:
    """kNN honors standardize=True; n_id<20 flags degenerate TPR; ridge safe at 1e153/1e308."""
    import warnings

    rng = np.random.default_rng(123)
    # 1. kNN standardize=True recovers signal on mixed-scale features + zero-var column
    X_tr = np.column_stack(
        [rng.normal(0.0, 1e-6, 40), rng.normal(0.0, 1e2, 40), np.full(40, 3.0)]
    )
    X_id = np.column_stack(
        [rng.normal(0.0, 1e-6, 25), rng.normal(0.0, 1e2, 25), np.full(25, 3.0)]
    )
    X_ood = np.column_stack(
        [rng.normal(5e-6, 1e-6, 25), rng.normal(0.0, 1e2, 25), np.full(25, 3.0)]
    )
    res_raw = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        k=5,
        knn_normalize=False,
        standardize=False,
    )
    res_std = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id,
        X_ood_test=X_ood,
        k=5,
        knn_normalize=False,
        standardize=True,
    )
    assert res_raw.summary["standardize"] is False
    assert res_std.summary["standardize"] is True
    assert res_std.auroc is not None and res_raw.auroc is not None
    assert res_std.auroc > 0.99
    assert res_std.auroc > res_raw.auroc + 0.3

    # 2. Small n_id_test (< 20) triggers OOD_SMALL_ID_TPR_DEGENERATE (INFO); n_id=20 does not
    res_small = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id[:10],
        X_ood_test=X_ood[:10],
        k=5,
        standardize=True,
    )
    assert res_small.summary["effective_tpr_at_threshold"] == pytest.approx(1.0)
    deg = [f for f in res_small.findings if f.code == "OOD_SMALL_ID_TPR_DEGENERATE"]
    assert len(deg) == 1
    assert deg[0].severity == Severity.INFO
    assert deg[0].category == "info"

    res_n20 = audit_ood(
        method="knn",
        X_train=X_tr,
        X_id_test=X_id[:20],
        X_ood_test=X_ood[:20],
        k=5,
        standardize=True,
    )
    assert res_n20.summary["effective_tpr_at_threshold"] == pytest.approx(0.95)
    assert not any(f.code == "OOD_SMALL_ID_TPR_DEGENERATE" for f in res_n20.findings)

    # 3. Ridge at 1e153 (rank-deficient p > n) and asymmetric 1e308 without overflow warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        X_tr_wide = rng.normal(0.0, 1.0, size=(12, 20)) * 1e153
        s_153 = MahalanobisScorer(covariance_method="ridge", ridge_eps=1e-4).fit(X_tr_wide)
        out_153 = s_153.score(rng.normal(0.0, 1.0, size=(6, 20)) * 1e153)
        assert np.all(np.isfinite(out_153))
        if s_153._eigh_inv_vals is not None:
            assert np.all(np.isfinite(s_153._eigh_inv_vals))

        X_tr_asym = 1e308 + rng.uniform(0.0, 1e307, size=(20, 6))
        X_id_asym = 1e308 + rng.uniform(0.0, 1e307, size=(10, 6))
        X_ood_asym = 1e308 + rng.uniform(2e307, 4e307, size=(10, 6))
        s_308 = MahalanobisScorer(covariance_method="ridge", ridge_eps=1e-4).fit(X_tr_asym)
        out_id_308 = s_308.score(X_id_asym)
        out_ood_308 = s_308.score(X_ood_asym)
        assert np.all(np.isfinite(out_id_308))
        assert np.all(np.isfinite(out_ood_308))


def test_calibration_negative_cox_max_ece_subject_after_and_bound_hit() -> None:
    """Negative Cox slope, single-class max_ece exemption, post-T* summary, and bound hit."""
    rng = np.random.default_rng(321)
    # 1. Inverted-sign single-label subjects yield negative Cox slope (< 0)
    subj_y = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    subjects = np.repeat([f"s-{i:02d}" for i in range(20)], 8)
    y = np.repeat(subj_y, 8)
    inv_logits = np.where(y[:, None] == 1, np.array([2.0, -2.0]), np.array([-2.0, 2.0]))
    inv_logits = inv_logits + rng.normal(0.0, 0.4, size=(160, 2))
    slc_inv = compute_subject_level_calibration(inv_logits, y, subjects)
    assert slc_inv["calibration_slope"] is not None
    assert slc_inv["calibration_slope"] < 0.0

    # 2. single_class_dominant suppresses subject_macro_ece failure under max_ece
    # Two opposing single-label subjects cancel in pooled bin 0.6 (pooled=0.10, macro=0.50).
    probs_cancel = np.tile([0.6, 0.4], (20, 1))
    y_cancel = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    subj_cancel = np.array(["sA"] * 10 + ["sB"] * 10)
    res_exempt = audit_calibration(
        y_cancel, probs=probs_cancel, subjects=subj_cancel, n_bins=10, max_ece=0.20
    )
    assert res_exempt.pooled_ece == pytest.approx(0.10, abs=1e-12)
    assert res_exempt.subject_macro_ece == pytest.approx(0.50, abs=1e-12)
    assert not any(f.code == "CALIBRATION_ECE_THRESHOLD_EXCEEDED" for f in res_exempt.findings)

    # 3. Mixed single-class-dominant (2/3 single-class) populates subset subject_level_summary
    probs_mix = np.vstack([probs_cancel, np.tile([0.8, 0.2], (10, 1))])
    y_mix = np.concatenate([y_cancel, np.array([0] * 8 + [1] * 2, dtype=np.int64)])
    subj_mix = np.concatenate([subj_cancel, np.array(["sC"] * 10)])
    res_mix = audit_calibration(y_mix, probs=probs_mix, subjects=subj_mix, n_bins=10)
    assert res_mix.summary["divergence_suppressed_single_class"] is True
    assert res_mix.subject_level_summary is not None
    assert res_mix.subject_level_summary["n_subjects"] == 2
    assert res_mix.subject_level_summary["subset"] == "single_class_evaluated_only"

    # 4. test_subject_level_after populated + roundtrips; T* bound hit emits INFO
    val_noise = rng.normal(0.0, 4.0, size=(60, 2))
    val_y = np.array([0, 1] * 30, dtype=np.int64)
    res_ts = audit_calibration(
        y,
        logits=inv_logits,
        subjects=subjects,
        val_logits=val_noise,
        val_y_true=val_y,
        n_bins=10,
    )
    assert res_ts.temperature_scaling is not None
    assert res_ts.temperature_scaling.test_subject_level_after is not None
    assert res_ts.temperature_scaling.test_subject_level_after["n_subjects"] == 20
    bound_hits = [f for f in res_ts.findings if f.code == "CALIBRATION_TEMPERATURE_BOUND_HIT"]
    assert len(bound_hits) == 1
    assert bound_hits[0].severity == Severity.INFO
    assert bound_hits[0].details["bound"] == "max_temperature"

    rebuilt = AuditReport.from_json(AuditReport(calibration=res_ts).finalize().to_json())
    assert rebuilt.calibration is not None
    assert rebuilt.calibration.temperature_scaling is not None
    assert (
        rebuilt.calibration.temperature_scaling.test_subject_level_after
        == res_ts.temperature_scaling.test_subject_level_after
    )

    # Lower-bound hit on tiny separable validation logits (strictly decreasing NLL to T=1e-3)
    sep_logits = np.array([[0.005, -0.005], [-0.005, 0.005]] * 10, dtype=np.float64)
    sep_y = np.array([0, 1] * 10, dtype=np.int64)
    res_lo = audit_calibration(
        sep_y, logits=sep_logits, val_logits=sep_logits, val_y_true=sep_y, n_bins=5
    )
    lo_hits = [f for f in res_lo.findings if f.code == "CALIBRATION_TEMPERATURE_BOUND_HIT"]
    assert len(lo_hits) == 1
    assert lo_hits[0].severity == Severity.INFO
    assert lo_hits[0].details["bound"] == "min_temperature"
