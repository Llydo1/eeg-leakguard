"""Unmocked end-to-end tests for the ``eeg-leakguard`` CLI.

Every test executes the real audit pipeline against real temporary CSV, JSON,
and NPZ artifacts via both :func:`eeg_leakguard.cli.main` and
``python -m eeg_leakguard.cli`` subprocesses (no monkeypatching of ``audit_*``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import eeg_leakguard
from eeg_leakguard import cli
from eeg_leakguard.schema import AuditReport, AuditStatus, ExitCode


def _src_env() -> dict[str, str]:
    """Return environment with repository ``src/`` prepended to ``PYTHONPATH``."""
    src_dir = str(Path(eeg_leakguard.__file__).resolve().parents[1])
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


def _run_subprocess(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke ``python -m eeg_leakguard.cli`` with bounded timeout and UTF-8 decoding."""
    return subprocess.run(
        [sys.executable, "-m", "eeg_leakguard.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=_src_env(),
        check=False,
    )


def _assert_strict_rfc8259_and_no_abs_paths(raw_json: str, tmp_path: Path) -> AuditReport:
    """Validate strict RFC-8259 JSON, round-trip via AuditReport, and block path leaks."""
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    assert str(tmp_path) not in raw_json
    assert tmp_path.as_posix() not in raw_json
    if tmp_path.parent != tmp_path:
        assert str(tmp_path.parent) not in raw_json
        assert tmp_path.parent.as_posix() not in raw_json
    report = AuditReport.from_json(raw_json)
    re_serialized = report.to_json()
    assert AuditReport.from_json(re_serialized).to_dict() == report.to_dict()
    return report


def _write_clean_splits_csv(path: Path) -> Path:
    path.write_text(
        "split,subject,session,block,timestamp,label\n"
        "train,sub-01,ses-01,run-01,0.0,0\n"
        "train,sub-01,ses-01,run-01,4.0,1\n"
        "val,sub-02,ses-01,run-01,0.0,0\n"
        "val,sub-02,ses-01,run-01,4.0,1\n"
        "test,sub-03,ses-01,run-01,0.0,0\n"
        "test,sub-03,ses-01,run-01,4.0,1\n",
        encoding="utf-8",
    )
    return path


def _write_clean_overlap_metadata_csv(path: Path) -> Path:
    path.write_text(
        "split,start,end,group\n"
        "train,0.0,2.0,sub-01\n"
        "train,4.0,6.0,sub-01\n"
        "test,10.0,12.0,sub-01\n"
        "test,16.0,18.0,sub-01\n",
        encoding="utf-8",
    )
    return path


def _write_well_calibrated_npz(path: Path) -> Path:
    # Per subject: 10 class-0 rows with [0.8, 0.2] (8 right) and
    # 10 class-1 rows with [0.2, 0.8] (8 right) -> exact ECE == 0.0 per subject and pooled.
    y_one_subj = np.array([0] * 8 + [1] * 2 + [1] * 8 + [0] * 2, dtype=np.int64)
    p_one_subj = np.vstack(
        [
            np.tile([0.8, 0.2], (10, 1)),
            np.tile([0.2, 0.8], (10, 1)),
        ]
    )
    y_true = np.concatenate([y_one_subj, y_one_subj])
    probs = np.vstack([p_one_subj, p_one_subj])
    subjects = np.array(["sub-01"] * 20 + ["sub-02"] * 20)
    np.savez(path, y_true=y_true, probs=probs, subjects=subjects)
    return path


def _write_separable_ood_npz(
    path: Path,
    *,
    n_train: int = 16,
    n_test: int = 20,
    dim: int = 40,
    shift: float = 8.0,
    seed: int = 123,
) -> Path:
    rng = np.random.default_rng(seed)
    X_train = rng.normal(loc=0.0, scale=0.5, size=(n_train, dim))
    y_train = np.array([i % 2 for i in range(n_train)], dtype=np.int64)
    X_id_test = rng.normal(loc=0.0, scale=0.5, size=(n_test, dim))
    X_ood_test = rng.normal(loc=shift, scale=0.5, size=(n_test, dim))
    np.savez(
        path,
        X_train=X_train,
        y_train=y_train,
        X_id_test=X_id_test,
        X_ood_test=X_ood_test,
    )
    return path


def test_e2e_audit_splits_clean_leaked_temporal_and_strict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end audit-splits covers clean, subject leak, temporal gap, and --strict."""
    # 1. Clean BIDS-style CSV (distinct subjects sharing ses-01/run-01) via subprocess
    clean_csv = _write_clean_splits_csv(tmp_path / "splits_clean.csv")
    clean_out = tmp_path / "splits_clean_report.json"
    proc = _run_subprocess(["audit-splits", "--input", str(clean_csv), "--out", str(clean_out)])
    assert proc.returncode == int(ExitCode.OK), proc.stderr
    report = _assert_strict_rfc8259_and_no_abs_paths(
        clean_out.read_text(encoding="utf-8"), tmp_path
    )
    assert report.status == AuditStatus.PASS
    assert report.splits is not None
    assert report.splits.summary["leakage_detected"] is False
    assert report.splits.session_overlaps == {}
    assert report.splits.block_overlaps == {}

    # 2. Subject-leaked CSV via cli.main
    leaked_csv = tmp_path / "splits_leaked.csv"
    leaked_csv.write_text(
        "split,subject,session,block,timestamp,label\n"
        "train,sub-01,ses-01,run-01,0.0,0\n"
        "train,sub-01,ses-01,run-01,4.0,1\n"
        "test,sub-01,ses-02,run-01,20.0,0\n"
        "test,sub-02,ses-01,run-01,4.0,1\n",
        encoding="utf-8",
    )
    rc = cli.main(["audit-splits", "--input", str(leaked_csv)])
    captured = capsys.readouterr().out
    assert rc == int(ExitCode.LEAKAGE_DETECTED)
    report_leak = _assert_strict_rfc8259_and_no_abs_paths(captured, tmp_path)
    assert report_leak.splits is not None
    assert "train__test" in report_leak.splits.subject_overlaps
    assert "sub-01" in report_leak.splits.subject_overlaps["train__test"]

    # 3. Temporal-gap violation (allow subject overlap so failure is purely temporal gap)
    temp_csv = tmp_path / "splits_temporal.csv"
    temp_csv.write_text(
        "split,subject,session,block,timestamp,label\n"
        "train,sub-01,ses-01,run-01,10.0,0\n"
        "train,sub-01,ses-01,run-01,11.0,1\n"
        "test,sub-01,ses-01,run-01,12.5,0\n"
        "test,sub-01,ses-01,run-01,30.0,1\n",
        encoding="utf-8",
    )
    rc_temp = cli.main(
        [
            "audit-splits",
            "--input",
            str(temp_csv),
            "--allow-subject-overlap",
            "--min-temporal-gap",
            "5.0",
        ]
    )
    captured_temp = capsys.readouterr().out
    assert rc_temp == int(ExitCode.LEAKAGE_DETECTED)
    report_temp = _assert_strict_rfc8259_and_no_abs_paths(captured_temp, tmp_path)
    assert report_temp.splits is not None
    assert report_temp.splits.summary["total_temporal_gap_violations"] == 2
    assert report_temp.splits.min_temporal_gap_observed == pytest.approx(1.5)

    # 4. Single-class / imbalance warning -> exit 0 normal, exit 3 with --strict
    imb_csv = tmp_path / "splits_imbalance.csv"
    rows = ["split,subject,label"]
    rows.extend(f"train,sub-01,{0 if i < 12 else 1}" for i in range(13))
    rows.extend("test,sub-02,0" for _ in range(4))
    imb_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    rc_warn = cli.main(["audit-splits", "--input", str(imb_csv), "--imbalance-threshold", "5.0"])
    rep_warn = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_warn == int(ExitCode.OK)
    assert rep_warn.status == AuditStatus.WARN

    # --strict routes findings strictly by category: quality warnings inside splits
    # (e.g. SPLIT_SINGLE_CLASS / SPLIT_CLASS_IMBALANCE) yield QUALITY_THRESHOLD_FAILED (3).
    proc_strict = _run_subprocess(
        ["audit-splits", "--input", str(imb_csv), "--imbalance-threshold", "5.0", "--strict"]
    )
    assert proc_strict.returncode == int(ExitCode.QUALITY_THRESHOLD_FAILED), proc_strict.stderr
    rep_strict = _assert_strict_rfc8259_and_no_abs_paths(proc_strict.stdout, tmp_path)
    assert rep_strict.status == AuditStatus.FAIL
    assert rep_strict.splits is not None
    assert rep_strict.splits.summary["leakage_detected"] is False
    assert {f.category for f in rep_strict.splits.findings} == {"quality"}


def test_e2e_audit_overlap_clean_interval_guard_dups_and_curve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end audit-overlap covers clean, overlap, guard band, hash/cosine dups, and curve."""
    # 1. Clean windows with guard-band curve export via subprocess
    clean_meta = _write_clean_overlap_metadata_csv(tmp_path / "overlap_clean.csv")
    clean_out = tmp_path / "overlap_clean.json"
    proc = _run_subprocess(
        [
            "audit-overlap",
            "--metadata",
            str(clean_meta),
            "--guard-band",
            "2.0",
            "--guard-band-curve",
            "0,2,5,8",
            "--out",
            str(clean_out),
        ]
    )
    assert proc.returncode == int(ExitCode.OK), proc.stderr
    rep_clean = _assert_strict_rfc8259_and_no_abs_paths(
        clean_out.read_text(encoding="utf-8"), tmp_path
    )
    assert rep_clean.overlap is not None
    assert rep_clean.overlap.cross_split_interval_overlaps == 0
    assert rep_clean.overlap.guard_band_violations == 0
    assert rep_clean.overlap.guard_band_curve is not None
    assert [pt["guard_band"] for pt in rep_clean.overlap.guard_band_curve] == [0.0, 2.0, 5.0, 8.0]
    assert rep_clean.overlap.guard_band_curve[0]["n_violating_pairs"] == 0
    assert rep_clean.overlap.guard_band_curve[-1]["n_violating_pairs"] == 1

    # 2. Sliding-window interval overlap (exit 2)
    ov_meta = tmp_path / "overlap_sliding.csv"
    ov_meta.write_text(
        "split,start,end,group\n"
        "train,0.0,4.0,sub-01\n"
        "test,2.5,6.5,sub-01\n",
        encoding="utf-8",
    )
    rc_ov = cli.main(["audit-overlap", "--metadata", str(ov_meta)])
    rep_ov = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_ov == int(ExitCode.LEAKAGE_DETECTED)
    assert rep_ov.overlap is not None
    assert rep_ov.overlap.cross_split_interval_overlaps == 1
    assert rep_ov.overlap.max_overlap_duration == pytest.approx(1.5)

    # 3. Guard-band violation without overlap (exit 2)
    gb_meta = tmp_path / "overlap_guard.csv"
    gb_meta.write_text(
        "split,start,end,group\n"
        "train,0.0,2.0,sub-01\n"
        "test,2.5,4.5,sub-01\n",
        encoding="utf-8",
    )
    rc_gb = cli.main(["audit-overlap", "--metadata", str(gb_meta), "--guard-band", "1.0"])
    rep_gb = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_gb == int(ExitCode.LEAKAGE_DETECTED)
    assert rep_gb.overlap is not None
    assert rep_gb.overlap.cross_split_interval_overlaps == 0
    assert rep_gb.overlap.guard_band_violations == 1

    # 4. Exact SHA-256 hash duplicate + cosine near-duplicate in NPZ (exit 2)
    base = np.array([1.0, 2.0, -1.5, 0.5, 3.0], dtype=np.float64)
    near_dup = base * 1.001 + np.array([0.0, 0.0, 0.0, 0.0, 0.01])
    unrelated = np.array([-3.0, 1.0, 2.0, -2.5, 0.1], dtype=np.float64)
    win_npz = tmp_path / "windows_dup.npz"
    np.savez(
        win_npz,
        windows=np.vstack([base, base.copy(), near_dup, unrelated]),
        splits=np.array(["train", "test", "test", "train"]),
    )
    proc_dup = _run_subprocess(
        ["audit-overlap", "--windows", str(win_npz), "--metric", "cosine", "--threshold", "0.99"]
    )
    assert proc_dup.returncode == int(ExitCode.LEAKAGE_DETECTED), proc_dup.stderr
    rep_dup = _assert_strict_rfc8259_and_no_abs_paths(proc_dup.stdout, tmp_path)
    assert rep_dup.overlap is not None
    assert rep_dup.overlap.exact_duplicate_pairs == 1
    assert rep_dup.overlap.near_duplicate_pairs >= 1


def test_e2e_audit_calibration_clean_max_ece_divergence_and_temp_scaling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end audit-calibration covers clean, max_ece fail, divergence, and val scaling."""
    # 1. Well-calibrated NPZ (exit 0)
    cal_npz = _write_well_calibrated_npz(tmp_path / "cal_clean.npz")
    proc_ok = _run_subprocess(["audit-calibration", "--input", str(cal_npz), "--max-ece", "0.05"])
    assert proc_ok.returncode == int(ExitCode.OK), proc_ok.stderr
    rep_ok = _assert_strict_rfc8259_and_no_abs_paths(proc_ok.stdout, tmp_path)
    assert rep_ok.calibration is not None
    assert rep_ok.calibration.pooled_ece == pytest.approx(0.0, abs=1e-12)
    assert rep_ok.calibration.subject_macro_ece == pytest.approx(0.0, abs=1e-12)

    # 2. max_ece threshold failure (exit 3)
    bad_cal_npz = tmp_path / "cal_bad.npz"
    np.savez(
        bad_cal_npz,
        y_true=np.array([0, 0, 0, 0, 1, 1], dtype=np.int64),
        probs=np.array(
            [
                [0.05, 0.95],
                [0.05, 0.95],
                [0.05, 0.95],
                [0.05, 0.95],
                [0.95, 0.05],
                [0.95, 0.05],
            ]
        ),
    )
    rc_bad = cli.main(["audit-calibration", "--input", str(bad_cal_npz), "--max-ece", "0.10"])
    rep_bad = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_bad == int(ExitCode.QUALITY_THRESHOLD_FAILED)
    assert rep_bad.calibration is not None
    assert any(
        f.code == "CALIBRATION_ECE_THRESHOLD_EXCEEDED" for f in rep_bad.calibration.findings
    )

    # 3. Pooled-vs-macro divergence warning: exit 0 normal, exit 3 with --strict
    div_npz = tmp_path / "cal_div.npz"
    y_dom = np.array([0] * 80 + [1] * 20 + [1] * 80 + [0] * 20, dtype=np.int64)
    p_dom = np.vstack([np.tile([0.8, 0.2], (100, 1)), np.tile([0.2, 0.8], (100, 1))])
    y_min = np.array([0] * 9 + [1], dtype=np.int64)
    p_min = np.tile([0.05, 0.95], (10, 1))
    np.savez(
        div_npz,
        y_true=np.concatenate([y_dom, y_min]),
        probs=np.vstack([p_dom, p_min]),
        subjects=np.array(["sub-dom"] * 200 + ["sub-min"] * 10),
    )
    rc_div = cli.main(
        ["audit-calibration", "--input", str(div_npz), "--max-pooled-macro-gap", "0.05"]
    )
    rep_div = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_div == int(ExitCode.OK)
    assert rep_div.status == AuditStatus.WARN
    assert rep_div.calibration is not None
    assert rep_div.calibration.pooled_vs_macro_gap is not None
    assert rep_div.calibration.pooled_vs_macro_gap > 0.05
    assert any(
        f.code == "CALIBRATION_POOLED_MACRO_DIVERGENCE" for f in rep_div.calibration.findings
    )

    proc_div_strict = _run_subprocess(
        [
            "audit-calibration",
            "--input",
            str(div_npz),
            "--max-pooled-macro-gap",
            "0.05",
            "--strict",
        ]
    )
    assert proc_div_strict.returncode == int(ExitCode.QUALITY_THRESHOLD_FAILED)
    rep_div_strict = _assert_strict_rfc8259_and_no_abs_paths(proc_div_strict.stdout, tmp_path)
    assert rep_div_strict.status == AuditStatus.FAIL

    # 4. Validation-only temperature scaling on overconfident logits
    rng = np.random.default_rng(42)
    def _make_overconfident_logits(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 3, size=n)
        logits = rng.normal(0.0, 1.0, size=(n, 3))
        logits[np.arange(n), y] += 1.5
        logits *= 4.0  # Strongly overconfident
        return logits, y

    val_logits, val_y = _make_overconfident_logits(120)
    test_logits, test_y = _make_overconfident_logits(120)
    val_npz = tmp_path / "cal_val.npz"
    test_npz = tmp_path / "cal_test.npz"
    np.savez(val_npz, logits=val_logits, y_true=val_y)
    np.savez(test_npz, logits=test_logits, y_true=test_y)

    rc_ts = cli.main(
        ["audit-calibration", "--input", str(test_npz), "--val-input", str(val_npz)]
    )
    rep_ts = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_ts == int(ExitCode.OK)
    assert rep_ts.calibration is not None
    ts = rep_ts.calibration.temperature_scaling
    assert ts is not None
    assert ts.fit_split == "val"
    assert ts.val_nll_before is not None and ts.val_nll_after is not None
    assert ts.val_nll_after <= ts.val_nll_before
    assert ts.temperature > 1.0


def test_e2e_audit_ood_msp_mahalanobis_knn_and_thresholds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end audit-ood covers MSP, p>n LW/ridge Mahalanobis, kNN L2/cosine, and fails."""
    # 1. MSP (exit 0)
    msp_npz = tmp_path / "ood_msp.npz"
    np.savez(
        msp_npz,
        X_id_test=np.array([[6.0, -2.0, -2.0], [5.5, -1.5, -2.0], [-2.0, 6.0, -2.0]]),
        X_ood_test=np.array([[0.1, 0.0, -0.1], [0.0, 0.0, 0.0], [-0.1, 0.1, 0.0]]),
    )
    rc_msp = cli.main(["audit-ood", "--input", str(msp_npz), "--method", "msp"])
    rep_msp = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_msp == int(ExitCode.OK)
    assert rep_msp.ood is not None
    assert rep_msp.ood.auroc == pytest.approx(1.0)
    assert rep_msp.ood.score_direction == "higher_is_ood"

    # 2. p > n Ledoit-Wolf Mahalanobis (exit 0, AUROC == 1.0) via subprocess
    maha_npz = _write_separable_ood_npz(
        tmp_path / "ood_maha_pgn.npz", n_train=16, n_test=20, dim=40, shift=8.0
    )
    proc_lw = _run_subprocess(
        [
            "audit-ood",
            "--input",
            str(maha_npz),
            "--method",
            "mahalanobis",
            "--cov-method",
            "ledoit_wolf",
            "--min-auroc",
            "0.99",
            "--max-fpr95",
            "0.05",
        ]
    )
    assert proc_lw.returncode == int(ExitCode.OK), proc_lw.stderr
    rep_lw = _assert_strict_rfc8259_and_no_abs_paths(proc_lw.stdout, tmp_path)
    assert rep_lw.ood is not None
    assert rep_lw.ood.covariance_method == "ledoit_wolf"
    assert rep_lw.ood.auroc == pytest.approx(1.0)
    assert rep_lw.ood.fpr_at_95_tpr == pytest.approx(0.0)
    assert rep_lw.ood.shrinkage_alpha is not None
    assert 0.0 <= rep_lw.ood.shrinkage_alpha <= 1.0

    # 3. Ridge Mahalanobis
    rc_ridge = cli.main(
        [
            "audit-ood",
            "--input",
            str(maha_npz),
            "--method",
            "mahalanobis",
            "--cov-method",
            "ridge",
            "--ridge-eps",
            "1e-3",
        ]
    )
    rep_ridge = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_ridge == int(ExitCode.OK)
    assert rep_ridge.ood is not None
    assert rep_ridge.ood.covariance_method == "ridge"
    assert rep_ridge.ood.auroc == pytest.approx(1.0)

    # 4. Directional clusters for kNN (CLI defaults to knn_normalize=True with no flag)
    rng = np.random.default_rng(7)
    dir_id = np.array([1.0, 0.0, 0.0, 0.0])
    dir_ood = np.array([-1.0, 0.0, 0.0, 0.0])
    X_tr_dir = dir_id + rng.normal(0.0, 0.08, size=(20, 4))
    X_id_dir = (dir_id + rng.normal(0.0, 0.08, size=(15, 4))) * rng.uniform(0.5, 5.0, (15, 1))
    X_ood_dir = (dir_ood + rng.normal(0.0, 0.08, size=(15, 4))) * rng.uniform(0.5, 5.0, (15, 1))
    knn_dir_npz = tmp_path / "ood_knn_dir.npz"
    np.savez(knn_dir_npz, X_train=X_tr_dir, X_id_test=X_id_dir, X_ood_test=X_ood_dir)

    rc_knn_l2 = cli.main(
        [
            "audit-ood",
            "--input",
            str(knn_dir_npz),
            "--method",
            "knn",
            "--knn-metric",
            "l2",
            "--k",
            "3",
        ]
    )
    rep_knn_l2 = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_knn_l2 == int(ExitCode.OK)
    assert rep_knn_l2.ood is not None
    assert rep_knn_l2.ood.auroc == pytest.approx(1.0)

    # 5. kNN cosine on well-separated directional clusters (exit 0)
    rc_cos = cli.main(
        [
            "audit-ood",
            "--input",
            str(knn_dir_npz),
            "--method",
            "knn",
            "--knn-metric",
            "cosine",
            "--k",
            "3",
        ]
    )
    rep_cos = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_cos == int(ExitCode.OK)
    assert rep_cos.ood is not None
    assert rep_cos.ood.auroc == pytest.approx(1.0)
    assert rep_cos.ood.fpr_at_95_tpr == pytest.approx(0.0)

    # 6. Failed min_auroc and max_fpr95 thresholds (exit 3)
    bad_ood_npz = tmp_path / "ood_overlap.npz"
    np.savez(
        bad_ood_npz,
        X_train=rng.normal(0.0, 1.0, size=(20, 4)),
        X_id_test=rng.normal(0.0, 1.0, size=(20, 4)),
        X_ood_test=rng.normal(0.0, 1.0, size=(20, 4)),
    )
    rc_fail = cli.main(
        [
            "audit-ood",
            "--input",
            str(bad_ood_npz),
            "--method",
            "mahalanobis",
            "--min-auroc",
            "0.99",
            "--max-fpr95",
            "0.05",
        ]
    )
    rep_fail = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_fail == int(ExitCode.QUALITY_THRESHOLD_FAILED)
    assert rep_fail.ood is not None
    codes = {f.code for f in rep_fail.ood.findings}
    assert "OOD_AUROC_BELOW_THRESHOLD" in codes
    assert "OOD_FPR95_ABOVE_THRESHOLD" in codes


def test_e2e_audit_all_clean_precedence_validation_and_roundtrip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end audit-all checks clean config, 2>3 precedence, exit 4, and zero path leaks."""
    splits_clean = _write_clean_splits_csv(tmp_path / "splits_clean.csv")
    overlap_clean = _write_clean_overlap_metadata_csv(tmp_path / "overlap_clean.csv")
    cal_clean = _write_well_calibrated_npz(tmp_path / "cal_clean.npz")
    ood_clean = _write_separable_ood_npz(tmp_path / "ood_clean.npz")

    # 1. Clean multi-module config via subprocess
    clean_cfg = tmp_path / "audit_all_clean.json"
    clean_cfg.write_text(
        json.dumps(
            {
                "splits": {"input": splits_clean.name, "min_temporal_gap": 2.0},
                "overlap": {
                    "metadata": overlap_clean.name,
                    "guard_band": 1.0,
                    "guard_band_curve": [0.0, 2.0, 5.0],
                },
                "calibration": {"input": cal_clean.name, "max_ece": 0.05},
                "ood": {
                    "input": ood_clean.name,
                    "method": "mahalanobis",
                    "min_auroc": 0.99,
                    "max_fpr95": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    out_clean = tmp_path / "report_all_clean.json"
    proc_clean = _run_subprocess(
        ["audit-all", "--config", str(clean_cfg), "--out", str(out_clean)]
    )
    assert proc_clean.returncode == int(ExitCode.OK), proc_clean.stderr
    rep_clean = _assert_strict_rfc8259_and_no_abs_paths(
        out_clean.read_text(encoding="utf-8"), tmp_path
    )
    assert rep_clean.status == AuditStatus.PASS
    assert rep_clean.splits is not None
    assert rep_clean.overlap is not None
    assert rep_clean.calibration is not None
    assert rep_clean.ood is not None

    # 2. Mixed leakage (splits exit 2) + quality failure (ood exit 3) -> exact precedence 2
    splits_leaked = tmp_path / "splits_leaked.csv"
    splits_leaked.write_text(
        "split,subject,label\n"
        "train,sub-01,0\n"
        "train,sub-02,1\n"
        "test,sub-01,0\n"
        "test,sub-03,1\n",
        encoding="utf-8",
    )
    bad_cal = tmp_path / "cal_bad.npz"
    np.savez(
        bad_cal,
        y_true=np.array([0, 0, 1, 1], dtype=np.int64),
        probs=np.array([[0.1, 0.9], [0.1, 0.9], [0.9, 0.1], [0.9, 0.1]]),
    )
    mixed_cfg = tmp_path / "audit_all_mixed.json"
    mixed_cfg.write_text(
        json.dumps(
            {
                "splits": {"input": splits_leaked.name},
                "calibration": {"input": bad_cal.name, "max_ece": 0.05},
            }
        ),
        encoding="utf-8",
    )
    rc_mixed = cli.main(["audit-all", "--config", str(mixed_cfg)])
    rep_mixed = _assert_strict_rfc8259_and_no_abs_paths(capsys.readouterr().out, tmp_path)
    assert rc_mixed == int(ExitCode.LEAKAGE_DETECTED)
    assert rep_mixed.exit_code == ExitCode.LEAKAGE_DETECTED
    assert rep_mixed.splits is not None and rep_mixed.splits.status == AuditStatus.FAIL
    assert rep_mixed.calibration is not None and rep_mixed.calibration.status == AuditStatus.FAIL

    # 3. Validation error (exit 4 beats leakage 2 and quality 3)
    val_err_cfg = tmp_path / "audit_all_val_err.json"
    val_err_cfg.write_text(
        json.dumps(
            {
                "splits": {"input": splits_leaked.name},
                "calibration": {"input": bad_cal.name, "max_ece": 0.05},
                "ood": {"input": "does_not_exist.npz"},
            }
        ),
        encoding="utf-8",
    )
    proc_err = _run_subprocess(["audit-all", "--config", str(val_err_cfg)])
    assert proc_err.returncode == int(ExitCode.INPUT_VALIDATION_ERROR), proc_err.stderr
    rep_err = _assert_strict_rfc8259_and_no_abs_paths(proc_err.stdout, tmp_path)
    assert rep_err.exit_code == ExitCode.INPUT_VALIDATION_ERROR
    assert any(f.category == "validation" for f in rep_err.findings)
