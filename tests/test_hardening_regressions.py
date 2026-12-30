"""Regression tests for numerical, calibration, overlap, CLI, and schema hardening.

Covers:
1. Scale-invariant Ledoit-Wolf Mahalanobis (1e-9, 1e-6, 1.0, 1e6, 1e100) +
   ridge scale-mismatch warning + 1e300 norm overflow safety + kNN query
   zero-norm warning & exact-match detection.
2. Calibration single-class dataset detection with subjects, per-subject
   Brier/NLL & macro proper scoring rules, small-sample ECE bias guard,
   val_subjects leakage detection, and exact log-softmax NLL unification.
3. Overlap exact-boundary guard-band sweep performance (N=2000, V=0,
   guard_band=1.0 in < 0.25s), min_non_overlapping_gap_observed tracking, and
   1e300 near-duplicate norm overflow safety.
4. Splits causal order enforcement, floating-point tolerance on temporal gaps
   (0.1/0.3 with min_temporal_gap=0.2), and CV intra-fold duplicate index check.
5. Schema strict=True category routing, OverlapAuditResult.from_dict rejecting
   max_overlap_duration=None, AuditReport.format_summary(text/markdown).
6. CLI TSV loading, strict boolean config parsing, argparse bad-flag exit code 4,
   --format text/markdown & --summary, missing CLI flags, and
   python -m eeg_leakguard --version.
"""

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
from eeg_leakguard.calibration import audit_calibration, compute_subject_ece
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
)
from eeg_leakguard.splits import audit_cv_splits, audit_splits

# ---------------------------------------------------------------------------
# 1. OOD: Scale-invariant Mahalanobis, overflow safety, kNN diagnostics
# ---------------------------------------------------------------------------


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


def test_knn_norm_overflow_1e300_query_zero_warning_and_exact_match() -> None:
    """KNNScorer handles 1e300 without overflow, warns on query zeros, and flags exact matches."""
    # 1. 1e300 magnitude must not overflow L2/cosine normalization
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

    # 2. Standalone KNNScorer.score() records OOD_KNN_ZERO_NORM_VECTORS for query zeros
    scorer = KNNScorer(k=1, metric="cosine").fit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    scores = scorer.score(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert np.all(np.isfinite(scores))
    assert any(w["code"] == "OOD_KNN_ZERO_NORM_VECTORS" for w in scorer.warnings_)

    # 3. Exact train-test match >= 50% emits OOD_TRAIN_TEST_EXACT_MATCH warning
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


# ---------------------------------------------------------------------------
# 2. Calibration: single-class w/ subjects, small-sample bias, val_subjects, NLL
# ---------------------------------------------------------------------------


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
    assert res.summary["subject_macro_brier"] == pytest.approx(sub_res["subject_macro_brier"])
    assert res.summary["subject_macro_nll"] == pytest.approx(sub_res["subject_macro_nll"])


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

    # Exact log-softmax NLL matches temperature_scaling.test_nll_before even on extreme logits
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


# ---------------------------------------------------------------------------
# 3. Overlap: speed at N=2000 exact boundary, non-overlapping gap, 1e300 norm
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Splits: causal order, float tolerance, CV duplicate indices
# ---------------------------------------------------------------------------


def test_splits_causal_order_and_float_tolerance() -> None:
    """audit_splits enforces causal ordering and tolerates 0.3 - 0.1 == 0.19999999999999998."""
    # Float tolerance: 0.1 and 0.3 with min_temporal_gap=0.2 must pass cleanly
    res_tol = audit_splits(
        ["train", "test"],
        timestamps=[0.1, 0.3],
        min_temporal_gap=0.2,
    )
    assert res_tol.status == AuditStatus.PASS
    assert res_tol.summary["total_temporal_gap_violations"] == 0

    # Causal order clean
    res_clean = audit_splits(
        ["train", "train", "val", "test"],
        subjects=["s1", "s1", "s1", "s1"],
        timestamps=[0.0, 2.0, 5.0, 10.0],
        min_temporal_gap=2.0,
        require_subject_disjoint=False,
        require_causal_order=True,
    )
    assert not any(f.code == "SPLIT_CAUSAL_ORDER_VIOLATION" for f in res_clean.findings)

    # Causal order violation (test timestamp before train)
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


# ---------------------------------------------------------------------------
# 5. Schema: strict routing by category, max_overlap_duration=None, format_summary
# ---------------------------------------------------------------------------


def test_schema_strict_routes_by_category_and_rejects_none_max_overlap() -> None:
    """strict=True routes quality warnings in splits to exit 3; None max_overlap raises."""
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

    txt = rep_qual.format_summary("text")
    md = rep_qual.format_summary("markdown")
    assert "SPLIT_SINGLE_CLASS" in txt
    assert "## eeg-leakguard Audit Report" in md
    assert "`SPLIT_SINGLE_CLASS`" in md
    with pytest.raises(ValueError, match="Unsupported summary format"):
        rep_qual.format_summary("html")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. CLI: TSV, strict bool, argparse exit 4, --format/--summary, new flags, __main__
# ---------------------------------------------------------------------------


def test_cli_tsv_strict_bool_argparse_exit4_formats_and_main(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI handles TSV, strict bools, argparse exit 4, and summary formats."""
    # 1. TSV BIDS-style loading + --format markdown + --out JSON + --summary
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

    # 2. Loose string boolean "false" in JSON config rejected with exit 4
    bad_cfg = tmp_path / "bad_bool.json"
    bad_cfg.write_text(
        json.dumps({"splits": {"input": tsv_path.name, "allow_subject_overlap": "false"}}),
        encoding="utf-8",
    )
    rc_bool = cli.main(["audit-all", "--config", str(bad_cfg)])
    assert rc_bool == int(ExitCode.INPUT_VALIDATION_ERROR)
    rep_bool = AuditReport.from_json(capsys.readouterr().out)
    assert "boolean" in rep_bool.findings[0].message.lower()

    # 3. Unknown CLI flag returns ExitCode.INPUT_VALIDATION_ERROR (4), not argparse's 2
    rc_bad_flag = cli.main(["audit-splits", "--nonexistent-flag"])
    assert rc_bad_flag == int(ExitCode.INPUT_VALIDATION_ERROR)
    rep_flag = AuditReport.from_json(capsys.readouterr().out)
    assert rep_flag.exit_code == ExitCode.INPUT_VALIDATION_ERROR

    # 4. --format text without --out prints plain-text summary
    rc_txt = cli.main(["audit-splits", "--input", str(tsv_path), "--format", "text"])
    assert rc_txt == int(ExitCode.OK)
    assert "eeg-leakguard Audit Report: PASS" in capsys.readouterr().out

    # 5. Calibration --min-samples-per-subject & OOD --no-knn-normalize flags work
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

    # 6. python -m eeg_leakguard --version returns 0 and version string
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


# ---------------------------------------------------------------------------
# 7. Pre-v0.2.0 precision hardening regressions
# ---------------------------------------------------------------------------


def test_format_summary_reports_untruncated_gap_total_and_real_schema_id() -> None:
    """format_summary uses summary.total_temporal_gap_violations (>100) + real schema $id."""
    from eeg_leakguard.schema import get_audit_report_json_schema

    # 30 train/test samples all within 10 s -> 15 * 15 = 225 violations (> 100 cap)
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
    """CLI forwards val_subjects (exit 2 on leak) and wires --temporal-group-col."""
    rng = np.random.default_rng(7)
    test_npz = tmp_path / "cal_test.npz"
    val_npz = tmp_path / "cal_val.npz"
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

    # --temporal-group-col splits two recordings apart so min_temporal_gap passes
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

    # Config with temporal_group_keys + causal_split_order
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
    """Relative FP tolerance handles 0.1/0.3, Unix epoch 1.7e9, and exact subnormal ties."""
    # 1. Classic [0.1, 0.3] with gap=0.2
    sp_01 = audit_splits(
        splits=["train", "test"], timestamps=[0.1, 0.3], min_temporal_gap=0.2
    )
    assert sp_01.summary["total_temporal_gap_violations"] == 0

    ov_01 = audit_window_overlap(
        starts=[0.0, 0.3], ends=[0.1, 0.5], splits=["train", "test"], guard_band=0.2
    )
    assert ov_01.guard_band_violations == 0

    # 2. Large Unix-epoch timestamps [1.7e9, 1.7e9 + 0.1]
    t0 = 1.7e9
    sp_ep = audit_splits(
        splits=["train", "test"], timestamps=[t0, t0 + 0.1], min_temporal_gap=0.1
    )
    assert sp_ep.summary["total_temporal_gap_violations"] == 0

    ov_ep = audit_window_overlap(
        starts=[t0 - 1.0, t0 + 0.1],
        ends=[t0, t0 + 1.1],
        splits=["train", "test"],
        guard_band=0.1,
    )
    assert ov_ep.guard_band_violations == 0

    # 3. Subnormal exact tie (gap == 0.0) MUST still be flagged even at t = 1.0
    sub_gap = 2.2250738585072014e-308
    sp_tie = audit_splits(
        splits=["train", "test"], timestamps=[1.0, 1.0], min_temporal_gap=sub_gap
    )
    assert sp_tie.summary["total_temporal_gap_violations"] == 1

    ov_tie = audit_window_overlap(
        starts=[0.0, 1.0], ends=[1.0, 2.0], splits=["train", "test"], guard_band=sub_gap
    )
    assert ov_tie.guard_band_violations == 1

    # 4. any_leakage_detected & any_overlap_detected reflect causal order violation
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

    # 1. Exact train-test leakage caught on BOTH knn(k=10) and mahalanobis
    res_knn10 = audit_ood(
        method="knn", X_train=X_tr, X_id_test=X_tr[:15].copy(), X_ood_test=X_ood, k=10
    )
    assert any(f.code == "OOD_TRAIN_TEST_EXACT_MATCH" for f in res_knn10.findings)

    res_maha_dup = audit_ood(
        method="mahalanobis", X_train=X_tr, X_id_test=X_tr[:15].copy(), X_ood_test=X_ood
    )
    assert any(f.code == "OOD_TRAIN_TEST_EXACT_MATCH" for f in res_maha_dup.findings)

    # 2. Mixed-unit features emit OOD_FEATURE_SCALE_DISPARITY when standardize=False
    X_mix_tr = np.column_stack(
        [rng.normal(0.0, 1e-6, size=40), rng.normal(0.0, 1e2, size=40)]
    )
    X_mix_id = np.column_stack(
        [rng.normal(0.0, 1e-6, size=30), rng.normal(0.0, 1e2, size=30)]
    )
    # OOD shifted only on the Volt-scale feature (5 stds)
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

    # 3. Extreme scale >= 1e150 stores covariance_=None with warning while score() is exact
    ref = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_tr)
    big = MahalanobisScorer(covariance_method="ledoit_wolf").fit(X_tr * 1e160)
    assert big.covariance_ is None
    assert any(w["code"] == "OOD_MAHALANOBIS_COV_OVERFLOW" for w in big.warnings_)
    np.testing.assert_allclose(big.score(X_tr[:5] * 1e160), ref.score(X_tr[:5]), rtol=1e-9)


def test_calibration_val_subjects_validation_and_probs_logits_mismatch() -> None:
    """Reject bad val_subjects combos and warn when probs and logits disagree."""
    rng = np.random.default_rng(31)
    logits = rng.normal(0.0, 2.0, size=(12, 3))
    y = rng.integers(0, 3, size=12)
    probs_ok = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs_ok /= probs_ok.sum(axis=1, keepdims=True)

    # 1. Empty val_subjects=[] with val_logits rejected
    with pytest.raises(ValueError, match="length"):
        audit_calibration(
            y,
            logits=logits,
            val_logits=logits,
            val_y_true=y,
            val_subjects=[],
        )

    # 2. val_subjects without val_logits rejected
    with pytest.raises(ValueError, match="val_logits"):
        audit_calibration(y, logits=logits, val_subjects=["s1"] * 12)

    # 3. Consistent probs + logits agree exactly on NLL via log_softmax
    res_ok = audit_calibration(
        y, probs=probs_ok, logits=logits, val_logits=logits, val_y_true=y
    )
    assert not any(f.code == "CALIBRATION_PROBS_LOGITS_MISMATCH" for f in res_ok.findings)
    assert res_ok.temperature_scaling is not None
    assert res_ok.nll == pytest.approx(res_ok.temperature_scaling.test_nll_before, abs=1e-12)

    # 4. Inconsistent probs + logits emit CALIBRATION_PROBS_LOGITS_MISMATCH WARNING
    probs_bad = np.full_like(probs_ok, 1.0 / 3.0)
    res_bad = audit_calibration(
        y, probs=probs_bad, logits=logits, val_logits=logits, val_y_true=y
    )
    mismatch = [f for f in res_bad.findings if f.code == "CALIBRATION_PROBS_LOGITS_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0].severity == Severity.WARNING

