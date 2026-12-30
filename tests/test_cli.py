"""Unit tests for eeg_leakguard.cli subcommands, loaders, configs, and exit codes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import eeg_leakguard
from eeg_leakguard import cli
from eeg_leakguard.schema import (
    PACKAGE_VERSION,
    AuditReport,
    AuditStatus,
    CalibrationAuditResult,
    ExitCode,
    Finding,
    OODAuditResult,
    OverlapAuditResult,
    Severity,
    SplitAuditResult,
)


def _ok_splits_result(n_samples: int = 4) -> SplitAuditResult:
    return SplitAuditResult(
        status=AuditStatus.PASS,
        n_samples=n_samples,
        split_counts={"train": n_samples // 2, "test": n_samples - n_samples // 2},
    )


def _ok_overlap_result(n_windows: int = 4) -> OverlapAuditResult:
    return OverlapAuditResult(
        status=AuditStatus.PASS,
        n_windows=n_windows,
        cross_split_interval_overlaps=0,
        guard_band=0.0,
    )


def _ok_cal_result(n_samples: int = 4, n_classes: int = 2) -> CalibrationAuditResult:
    return CalibrationAuditResult(
        status=AuditStatus.PASS,
        n_samples=n_samples,
        n_classes=n_classes,
        pooled_ece=0.02,
    )


def _ok_ood_result(method: str = "mahalanobis") -> OODAuditResult:
    return OODAuditResult(
        status=AuditStatus.PASS,
        method=method,
        n_train=10,
        n_id_test=5,
        n_ood_test=5,
        auroc=0.95,
        auprc=0.94,
        fpr_at_95_tpr=0.05,
    )


def _parse_strict_report(raw_json: str) -> AuditReport:
    """Ensure CLI output is strict RFC-8259 JSON and round-trips through AuditReport."""
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    return AuditReport.from_json(raw_json)


def test_cli_version_and_module_entrypoint() -> None:
    """python -m eeg_leakguard.cli --version prints package version cleanly."""
    src_dir = str(Path(eeg_leakguard.__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-m", "eeg_leakguard.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
        env={**dict(__import__("os").environ), "PYTHONPATH": src_dir},
    )
    assert proc.stdout.strip() == f"eeg-leakguard {PACKAGE_VERSION}"


def test_audit_splits_csv_json_npz_and_column_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """audit-splits loads CSV, JSON (records & column dict), and NPZ with --*-col overrides."""
    captured: list[dict[str, Any]] = []

    def _fake_audit_splits(**kwargs: Any) -> SplitAuditResult:
        captured.append(kwargs)
        return _ok_splits_result(n_samples=len(kwargs["splits"]))

    monkeypatch.setattr(cli, "audit_splits", _fake_audit_splits)

    # 1. CSV with custom column names and options
    csv_path = tmp_path / "splits_custom.csv"
    csv_path.write_text(
        "part,subj,sess,blk,ts,y\n"
        "train,sub-01,ses-01,b1,1.0,0\n"
        "train,sub-01,ses-01,b1,2.5,1\n"
        "test,sub-02,ses-01,b1,10.0,0\n"
        "test,sub-02,ses-01,b1,12.5,1\n",
        encoding="utf-8",
    )
    rc = cli.main(
        [
            "audit-splits",
            "--input",
            str(csv_path),
            "--split-col",
            "part",
            "--subject-col",
            "subj",
            "--session-col",
            "sess",
            "--block-col",
            "blk",
            "--timestamp-col",
            "ts",
            "--label-col",
            "y",
            "--min-temporal-gap",
            "5.0",
            "--imbalance-threshold",
            "8.0",
            "--allow-subject-overlap",
        ]
    )
    assert rc == int(ExitCode.OK)
    raw_out = capsys.readouterr().out
    assert str(tmp_path) not in raw_out
    report = _parse_strict_report(raw_out)
    assert report.status == AuditStatus.PASS
    assert report.exit_code == ExitCode.OK
    assert len(report.input_fingerprints) == 1
    assert report.input_fingerprints[0].metadata == {"filename": "splits_custom.csv"}

    call = captured[-1]
    np.testing.assert_array_equal(call["splits"], ["train", "train", "test", "test"])
    np.testing.assert_array_equal(call["subjects"], ["sub-01", "sub-01", "sub-02", "sub-02"])
    np.testing.assert_allclose(call["timestamps"], [1.0, 2.5, 10.0, 12.5])
    assert call["labels"].dtype == np.int64
    assert call["min_temporal_gap"] == 5.0
    assert call["imbalance_ratio_threshold"] == 8.0
    assert call["require_subject_disjoint"] is False

    # 2. JSON list of records
    json_rec = tmp_path / "splits_records.json"
    json_rec.write_text(
        json.dumps(
            [
                {"split": "train", "subject": "s1", "timestamp": 0.0, "label": "rest"},
                {"split": "test", "subject": "s2", "timestamp": 5.0, "label": "task"},
            ]
        ),
        encoding="utf-8",
    )
    assert cli.main(["audit-splits", "--input", str(json_rec)]) == int(ExitCode.OK)
    capsys.readouterr()
    np.testing.assert_array_equal(captured[-1]["labels"], ["rest", "task"])

    # 3. JSON column dict
    json_cols = tmp_path / "splits_cols.json"
    json_cols.write_text(
        json.dumps({"split": ["train", "test"], "subject": ["s1", "s2"]}),
        encoding="utf-8",
    )
    assert cli.main(["audit-splits", "--input", str(json_cols)]) == int(ExitCode.OK)
    capsys.readouterr()
    assert captured[-1]["timestamps"] is None

    # 4. NPZ with fixed-width byte strings (decoded cleanly with allow_pickle=False)
    npz_path = tmp_path / "splits_bytes.npz"
    np.savez(
        npz_path,
        splits=np.array([b"train", b"test"], dtype="S5"),
        subjects=np.array(["sub-01", "sub-02"], dtype=str),
        timestamps=np.array([1.0, 8.0], dtype=np.float64),
    )
    assert cli.main(["audit-splits", "--input", str(npz_path)]) == int(ExitCode.OK)
    capsys.readouterr()
    np.testing.assert_array_equal(captured[-1]["splits"], ["train", "test"])


def test_audit_splits_leakage_exit_code_2_and_out_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Leakage failure writes UTF-8 JSON to --out (creating parent dirs) and returns exit code 2."""

    def _leaky_splits(**kwargs: Any) -> SplitAuditResult:
        return SplitAuditResult(
            status=AuditStatus.FAIL,
            n_samples=len(kwargs["splits"]),
            subject_overlaps={"train__test": ["sub-01"]},
            findings=[
                Finding(
                    code="SPLIT_SUBJECT_LEAKAGE",
                    module="splits",
                    severity=Severity.ERROR,
                    category="leakage",
                    message="Subject sub-01 appears in train and test.",
                    details={"subjects": ["sub-01"]},
                )
            ],
        )

    monkeypatch.setattr(cli, "audit_splits", _leaky_splits)

    meta_csv = tmp_path / "leaky.csv"
    meta_csv.write_text("split,subject\ntrain,sub-01\ntest,sub-01\n", encoding="utf-8")
    out_file = tmp_path / "reports" / "nested" / "audit_report.json"

    rc = cli.main(["audit-splits", "--input", str(meta_csv), "--out", str(out_file)])
    assert rc == int(ExitCode.LEAKAGE_DETECTED)
    assert capsys.readouterr().out == ""
    assert out_file.is_file()

    text = out_file.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    loaded = AuditReport.read_json(out_file)
    assert loaded.exit_code == ExitCode.LEAKAGE_DETECTED
    assert loaded.status == AuditStatus.FAIL
    assert loaded.splits is not None
    assert loaded.splits.subject_overlaps == {"train__test": ["sub-01"]}


def test_audit_overlap_metadata_windows_and_guard_band_curve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """audit-overlap supports metadata+windows, windows-only, and --guard-band-curve."""
    overlap_calls: list[dict[str, Any]] = []
    curve_calls: list[dict[str, Any]] = []

    def _fake_overlap(**kwargs: Any) -> OverlapAuditResult:
        overlap_calls.append(kwargs)
        return _ok_overlap_result(n_windows=len(kwargs["splits"]))

    def _fake_curve(**kwargs: Any) -> list[dict[str, Any]]:
        curve_calls.append(kwargs)
        return [
            {
                "guard_band": float(g),
                "n_violating_pairs": 0,
                "n_affected_eval_windows": 0,
                "fraction_affected_eval_windows": 0.0,
                "n_surviving_eval_windows": 2,
                "surviving_accuracy": None,
            }
            for g in kwargs["guard_bands"]
        ]

    monkeypatch.setattr(cli, "audit_overlap", _fake_overlap)
    monkeypatch.setattr(cli, "audit_guard_band_curve", _fake_curve)

    meta_csv = tmp_path / "win_meta.csv"
    meta_csv.write_text(
        "split,start,end,group\n"
        "train,0.0,2.0,rec-1\n"
        "train,2.0,4.0,rec-1\n"
        "test,10.0,12.0,rec-1\n"
        "test,12.0,14.0,rec-1\n",
        encoding="utf-8",
    )
    win_npz = tmp_path / "win_data.npz"
    np.savez(
        win_npz,
        windows=np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5),
        splits=np.array(["train", "train", "test", "test"], dtype=str),
    )

    rc = cli.main(
        [
            "audit-overlap",
            "--metadata",
            str(meta_csv),
            "--windows",
            str(win_npz),
            "--guard-band",
            "2.0",
            "--metric",
            "pearson",
            "--threshold",
            "0.95",
            "--no-exact-hash",
            "--guard-band-curve",
            "0, 1.5, 3.0",
        ]
    )
    assert rc == int(ExitCode.OK)
    report = _parse_strict_report(capsys.readouterr().out)
    assert [fp.metadata["filename"] for fp in report.input_fingerprints] == [
        "win_meta.csv",
        "win_data.npz",
    ]
    assert report.overlap is not None
    assert report.overlap.guard_band_curve is not None
    assert [pt["guard_band"] for pt in report.overlap.guard_band_curve] == [0.0, 1.5, 3.0]

    call = overlap_calls[-1]
    assert call["guard_band"] == 2.0
    assert call["metric"] == "pearson"
    assert call["threshold"] == 0.95
    assert call["check_exact_hash"] is False
    assert call["windows"].shape == (4, 3, 5)
    assert curve_calls[-1]["guard_bands"] == [0.0, 1.5, 3.0]

    # Windows-only mode (no --metadata)
    rc_win_only = cli.main(["audit-overlap", "--windows", str(win_npz)])
    assert rc_win_only == int(ExitCode.OK)
    capsys.readouterr()
    assert overlap_calls[-1]["starts"] is None
    assert overlap_calls[-1]["windows"].shape == (4, 3, 5)

    # Error: neither --metadata nor --windows -> exit code 4
    rc_empty = cli.main(["audit-overlap"])
    assert rc_empty == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # Error: --guard-band-curve without --metadata -> exit code 4
    rc_bad_curve = cli.main(
        ["audit-overlap", "--windows", str(win_npz), "--guard-band-curve", "0,1"]
    )
    assert rc_bad_curve == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # Error: mismatched splits between metadata and windows NPZ -> exit code 4
    bad_win = tmp_path / "bad_splits_win.npz"
    np.savez(
        bad_win,
        windows=np.zeros((4, 2), dtype=np.float64),
        splits=np.array(["test", "test", "train", "train"], dtype=str),
    )
    rc_mismatch = cli.main(
        ["audit-overlap", "--metadata", str(meta_csv), "--windows", str(bad_win)]
    )
    assert rc_mismatch == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()


def test_audit_calibration_formats_quality_and_strict_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """audit-calibration loads NPZ/CSV/JSON + --val-input and handles quality & strict codes."""
    cal_calls: list[dict[str, Any]] = []
    cal_return: list[CalibrationAuditResult] = [_ok_cal_result()]

    def _fake_cal(**kwargs: Any) -> CalibrationAuditResult:
        cal_calls.append(kwargs)
        return cal_return[0]

    monkeypatch.setattr(cli, "audit_calibration", _fake_cal)

    # 1. NPZ test + NPZ val-input
    test_npz = tmp_path / "cal_test.npz"
    np.savez(
        test_npz,
        y_true=np.array([0, 1, 2, 0], dtype=np.int64),
        logits=np.array(
            [[2.0, 0.1, -0.5], [-0.2, 1.5, 0.0], [0.0, 0.1, 2.2], [1.1, 0.2, -0.1]],
            dtype=np.float64,
        ),
        subjects=np.array(["s1", "s1", "s2", "s2"], dtype=str),
    )
    val_npz = tmp_path / "cal_val.npz"
    np.savez(
        val_npz,
        y_true=np.array([0, 1, 2], dtype=np.int64),
        logits=np.array([[1.2, 0.1, -0.2], [0.0, 1.4, 0.1], [-0.3, 0.2, 1.9]]),
    )
    rc = cli.main(
        [
            "audit-calibration",
            "--input",
            str(test_npz),
            "--val-input",
            str(val_npz),
            "--n-bins",
            "10",
            "--binning",
            "quantile",
            "--max-ece",
            "0.15",
            "--max-pooled-macro-gap",
            "0.04",
            "--fail-on-gap",
        ]
    )
    assert rc == int(ExitCode.OK)
    report = _parse_strict_report(capsys.readouterr().out)
    assert len(report.input_fingerprints) == 2
    assert cal_calls[-1]["n_bins"] == 10
    assert cal_calls[-1]["binning_strategy"] == "quantile"
    assert cal_calls[-1]["max_ece"] == 0.15
    assert cal_calls[-1]["max_pooled_macro_gap"] == 0.04
    assert cal_calls[-1]["fail_on_pooled_macro_gap"] is True
    assert cal_calls[-1]["val_logits"].shape == (3, 3)

    # 2. CSV with prob_0, prob_1, prob_2
    csv_cal = tmp_path / "cal_probs.csv"
    csv_cal.write_text(
        "y_true,subject,prob_0,prob_1,prob_2\n"
        "0,sub-01,0.7,0.2,0.1\n"
        "1,sub-01,0.1,0.8,0.1\n"
        "2,sub-02,0.1,0.1,0.8\n",
        encoding="utf-8",
    )
    assert cli.main(["audit-calibration", "--input", str(csv_cal)]) == int(ExitCode.OK)
    capsys.readouterr()
    assert cal_calls[-1]["probs"].shape == (3, 3)
    np.testing.assert_array_equal(cal_calls[-1]["subjects"], ["sub-01", "sub-01", "sub-02"])

    # 3. Binary CSV with single logit column
    csv_bin = tmp_path / "cal_bin.csv"
    csv_bin.write_text("y_true,logit\n0,-1.5\n1,2.0\n", encoding="utf-8")
    assert cli.main(["audit-calibration", "--input", str(csv_bin)]) == int(ExitCode.OK)
    capsys.readouterr()
    assert cal_calls[-1]["logits"].shape == (2,)

    # 4. Warning -> OK (0) without --strict, QUALITY_THRESHOLD_FAILED (3) with --strict
    cal_return[0] = CalibrationAuditResult(
        status=AuditStatus.WARN,
        n_samples=2,
        n_classes=2,
        findings=[
            Finding(
                code="CALIBRATION_POOLED_MACRO_DIVERGENCE",
                module="calibration",
                severity=Severity.WARNING,
                category="quality",
                message="Gap exceeds threshold.",
            )
        ],
    )
    assert cli.main(["audit-calibration", "--input", str(csv_bin)]) == int(ExitCode.OK)
    rep_warn = _parse_strict_report(capsys.readouterr().out)
    assert rep_warn.status == AuditStatus.WARN

    assert cli.main(["audit-calibration", "--input", str(csv_bin), "--strict"]) == int(
        ExitCode.QUALITY_THRESHOLD_FAILED
    )
    rep_strict = _parse_strict_report(capsys.readouterr().out)
    assert rep_strict.status == AuditStatus.FAIL

    # 5. Quality ERROR -> exit code 3 even without --strict
    cal_return[0] = CalibrationAuditResult(
        status=AuditStatus.FAIL,
        n_samples=2,
        n_classes=2,
        findings=[
            Finding(
                code="CALIBRATION_ECE_THRESHOLD_EXCEEDED",
                module="calibration",
                severity=Severity.ERROR,
                category="quality",
                message="ECE exceeds max_ece.",
            )
        ],
    )
    assert cli.main(["audit-calibration", "--input", str(csv_bin)]) == int(
        ExitCode.QUALITY_THRESHOLD_FAILED
    )
    capsys.readouterr()


def test_audit_ood_methods_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """audit-ood forwards Mahalanobis/kNN/MSP parameters and enforces X_train requirement."""
    ood_calls: list[dict[str, Any]] = []
    ood_return: list[OODAuditResult] = [_ok_ood_result()]

    def _fake_ood(**kwargs: Any) -> OODAuditResult:
        ood_calls.append(kwargs)
        return ood_return[0]

    monkeypatch.setattr(cli, "audit_ood", _fake_ood)

    full_npz = tmp_path / "ood_full.npz"
    np.savez(
        full_npz,
        X_train=np.ones((10, 4), dtype=np.float64),
        y_train=np.array([0, 1] * 5, dtype=np.int64),
        X_id_test=np.ones((5, 4), dtype=np.float64),
        X_ood_test=np.full((5, 4), 5.0, dtype=np.float64),
    )
    rc = cli.main(
        [
            "audit-ood",
            "--input",
            str(full_npz),
            "--method",
            "mahalanobis",
            "--cov-method",
            "ridge",
            "--ridge-eps",
            "0.01",
            "--min-auroc",
            "0.85",
            "--max-fpr95",
            "0.2",
        ]
    )
    assert rc == int(ExitCode.OK)
    _parse_strict_report(capsys.readouterr().out)
    assert ood_calls[-1]["covariance_method"] == "ridge"
    assert ood_calls[-1]["ridge_eps"] == 0.01
    assert ood_calls[-1]["min_auroc"] == 0.85
    assert ood_calls[-1]["max_fpr95"] == 0.2

    # MSP without X_train succeeds
    msp_npz = tmp_path / "ood_msp.npz"
    np.savez(
        msp_npz,
        X_id_test=np.array([[2.0, -1.0], [1.8, -0.9]]),
        X_ood_test=np.array([[0.1, 0.0], [0.0, 0.1]]),
    )
    ood_return[0] = _ok_ood_result(method="msp")
    assert cli.main(["audit-ood", "--input", str(msp_npz), "--method", "msp"]) == int(ExitCode.OK)
    capsys.readouterr()
    assert ood_calls[-1]["X_train"] is None

    # kNN without X_train fails with INPUT_VALIDATION_ERROR (4)
    rc_missing_train = cli.main(["audit-ood", "--input", str(msp_npz), "--method", "knn"])
    assert rc_missing_train == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()


def test_audit_all_config_relative_paths_overrides_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """audit-all resolves relative paths, honors config & CLI overrides, and obeys precedence."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "configs"
    data_dir.mkdir()
    cfg_dir.mkdir()

    splits_csv = data_dir / "splits.csv"
    splits_csv.write_text("split,subject\ntrain,s1\ntest,s2\n", encoding="utf-8")

    overlap_csv = data_dir / "overlap.csv"
    overlap_csv.write_text("split,start,end\ntrain,0.0,1.0\ntest,5.0,6.0\n", encoding="utf-8")

    cal_npz = data_dir / "cal.npz"
    np.savez(cal_npz, y_true=np.array([0, 1]), probs=np.array([[0.9, 0.1], [0.2, 0.8]]))

    ood_npz = data_dir / "ood.npz"
    np.savez(
        ood_npz,
        X_train=np.ones((6, 3)),
        X_id_test=np.ones((3, 3)),
        X_ood_test=np.full((3, 3), 4.0),
    )

    cfg_path = cfg_dir / "audit_all.json"
    cfg_path.write_text(
        json.dumps(
            {
                "strict": False,
                "splits": {"input": "../data/splits.csv"},
                "overlap": {"metadata": "../data/overlap.csv", "guard_band": 1.0},
                "calibration": {"input": "../data/cal.npz", "n_bins": 5},
                "ood": {"input": "../data/ood.npz", "method": "knn", "k": 3},
            }
        ),
        encoding="utf-8",
    )

    seen_ood_methods: list[str] = []
    monkeypatch.setattr(cli, "audit_splits", lambda **kw: _ok_splits_result(len(kw["splits"])))
    monkeypatch.setattr(cli, "audit_overlap", lambda **kw: _ok_overlap_result(len(kw["splits"])))
    monkeypatch.setattr(cli, "audit_calibration", lambda **kw: _ok_cal_result())

    def _fake_ood(**kw: Any) -> OODAuditResult:
        seen_ood_methods.append(kw["method"])
        return _ok_ood_result(method=kw["method"])

    monkeypatch.setattr(cli, "audit_ood", _fake_ood)

    rc = cli.main(["audit-all", "--config", str(cfg_path)])
    assert rc == int(ExitCode.OK)
    raw_out = capsys.readouterr().out
    assert str(tmp_path) not in raw_out
    report = _parse_strict_report(raw_out)
    assert report.splits is not None
    assert report.overlap is not None
    assert report.calibration is not None
    assert report.ood is not None
    assert seen_ood_methods[-1] == "knn"
    assert [fp.metadata["filename"] for fp in report.input_fingerprints] == [
        "audit_all.json",
        "splits.csv",
        "overlap.csv",
        "cal.npz",
        "ood.npz",
    ]

    # Explicit CLI --ood-method overrides config method
    rc_override = cli.main(["audit-all", "--config", str(cfg_path), "--ood-method", "msp"])
    assert rc_override == int(ExitCode.OK)
    capsys.readouterr()
    assert seen_ood_methods[-1] == "msp"

    # Precedence: Leakage (2) + Quality (3) -> 2; Leakage (2) + Validation (4) -> 4
    monkeypatch.setattr(
        cli,
        "audit_splits",
        lambda **kw: SplitAuditResult(
            status=AuditStatus.FAIL,
            n_samples=2,
            findings=[
                Finding(
                    code="SPLIT_SUBJECT_LEAKAGE",
                    module="splits",
                    severity=Severity.ERROR,
                    category="leakage",
                    message="Leakage.",
                )
            ],
        ),
    )
    monkeypatch.setattr(
        cli,
        "audit_ood",
        lambda **kw: OODAuditResult(
            status=AuditStatus.FAIL,
            method="knn",
            findings=[
                Finding(
                    code="OOD_AUROC_BELOW_THRESHOLD",
                    module="ood",
                    severity=Severity.ERROR,
                    category="quality",
                    message="Low AUROC.",
                )
            ],
        ),
    )
    rc_leak_vs_qual = cli.main(["audit-all", "--config", str(cfg_path)])
    assert rc_leak_vs_qual == int(ExitCode.LEAKAGE_DETECTED)
    capsys.readouterr()

    rc_val_outranks = cli.main(
        [
            "audit-all",
            "--splits-input",
            str(splits_csv),
            "--ood-input",
            str(tmp_path / "does_not_exist.npz"),
        ]
    )
    assert rc_val_outranks == int(ExitCode.INPUT_VALIDATION_ERROR)
    rep_val = _parse_strict_report(capsys.readouterr().out)
    assert rep_val.splits is not None
    assert any(f.category == "validation" for f in rep_val.findings)


def test_cli_validation_errors_and_runtime_error_emit_structured_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing files, bad inputs, pickled NPZ, and unexpected exceptions emit valid JSON reports."""
    # 1. Missing input file -> 4, no absolute path leaked
    missing = tmp_path / "missing_meta.csv"
    rc = cli.main(["audit-splits", "--input", str(missing)])
    assert rc == int(ExitCode.INPUT_VALIDATION_ERROR)
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    rep = _parse_strict_report(out)
    assert rep.findings[0].category == "validation"
    assert rep.findings[0].severity == Severity.ERROR

    # 2. Missing required column -> 4
    bad_col_csv = tmp_path / "bad_col.csv"
    bad_col_csv.write_text("subject,label\ns1,0\ns2,1\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(bad_col_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 3. Malformed CSV row count -> 4
    bad_row_csv = tmp_path / "bad_row.csv"
    bad_row_csv.write_text("split,subject\ntrain,s1\ntest\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(bad_row_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 4. Non-RFC-8259 JSON with bare NaN -> 4
    nan_json = tmp_path / "bad_nan.json"
    nan_json.write_text('{"split": ["train", "test"], "timestamp": [1.0, NaN]}', encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(nan_json)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 5. Broken JSON syntax -> 4
    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{not valid json", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(broken_json)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 6. Pickled object NPZ safely rejected with allow_pickle=False -> 4
    pickled_npz = tmp_path / "pickled.npz"
    np.savez(pickled_npz, split=np.array(["train", "test"], dtype=object))
    assert cli.main(["audit-splits", "--input", str(pickled_npz)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    rep_pkl = _parse_strict_report(capsys.readouterr().out)
    assert "dtype=object" in rep_pkl.findings[0].message

    # 7. Corrupted NPZ -> 4
    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"not a zip archive")
    assert cli.main(["audit-ood", "--input", str(corrupt_npz)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 8. audit-all with no config and no flags -> 4
    assert cli.main(["audit-all"]) == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # 9. audit-all config with unknown key -> 4
    bad_cfg = tmp_path / "bad_cfg.json"
    bad_cfg.write_text(json.dumps({"unknown_module": {}}), encoding="utf-8")
    assert cli.main(["audit-all", "--config", str(bad_cfg)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 10. Unexpected runtime exception -> 1 (RUNTIME_ERROR) with structured JSON
    good_csv = tmp_path / "ok.csv"
    good_csv.write_text("split,subject\ntrain,s1\ntest,s2\n", encoding="utf-8")

    def _boom(**kwargs: Any) -> SplitAuditResult:
        raise RuntimeError("simulated unexpected failure")

    monkeypatch.setattr(cli, "audit_splits", _boom)
    rc_rt = cli.main(["audit-splits", "--input", str(good_csv)])
    assert rc_rt == int(ExitCode.RUNTIME_ERROR)
    rep_rt = _parse_strict_report(capsys.readouterr().out)
    assert rep_rt.exit_code == ExitCode.RUNTIME_ERROR
    assert rep_rt.findings[0].category == "runtime"
    assert "simulated unexpected failure" in rep_rt.findings[0].message


def test_strict_mode_promotes_leakage_warning_to_exit_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--strict promotes a splits leakage WARNING from exit code 0 to LEAKAGE_DETECTED (2)."""
    csv_path = tmp_path / "within_subj.csv"
    csv_path.write_text("split,subject\ntrain,s1\ntest,s1\n", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "audit_splits",
        lambda **kw: SplitAuditResult(
            status=AuditStatus.WARN,
            n_samples=2,
            findings=[
                Finding(
                    code="SPLIT_SUBJECT_OVERLAP_ALLOWED",
                    module="splits",
                    severity=Severity.WARNING,
                    category="leakage",
                    message="Within-subject overlap allowed.",
                )
            ],
        ),
    )

    assert cli.main(["audit-splits", "--input", str(csv_path), "--allow-subject-overlap"]) == int(
        ExitCode.OK
    )
    capsys.readouterr()

    assert cli.main(
        ["audit-splits", "--input", str(csv_path), "--allow-subject-overlap", "--strict"]
    ) == int(ExitCode.LEAKAGE_DETECTED)
    rep = _parse_strict_report(capsys.readouterr().out)
    assert rep.status == AuditStatus.FAIL
    assert rep.exit_code == ExitCode.LEAKAGE_DETECTED


def test_cli_additional_format_and_validation_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover extra edge cases: JSON calibration records, bad CSV headers, bad options, OSError."""
    monkeypatch.setattr(cli, "audit_splits", lambda **kw: _ok_splits_result(len(kw["splits"])))
    monkeypatch.setattr(cli, "audit_overlap", lambda **kw: _ok_overlap_result(len(kw["splits"])))
    monkeypatch.setattr(cli, "audit_calibration", lambda **kw: _ok_cal_result())
    monkeypatch.setattr(cli, "audit_ood", lambda **kw: _ok_ood_result())

    # 1. JSON records calibration with 2D probs list
    cal_json = tmp_path / "cal_records.json"
    cal_json.write_text(
        json.dumps(
            [
                {"y_true": 0, "probs": [0.85, 0.15], "subject": "s1"},
                {"y_true": 1, "probs": [0.20, 0.80], "subject": "s2"},
            ]
        ),
        encoding="utf-8",
    )
    assert cli.main(["audit-calibration", "--input", str(cal_json)]) == int(ExitCode.OK)
    capsys.readouterr()

    # 2. Ambiguous probability columns in CSV -> 4
    ambig_csv = tmp_path / "ambig_cal.csv"
    ambig_csv.write_text("y_true,prob,prob_0,prob_1\n0,0.2,0.8,0.2\n", encoding="utf-8")
    assert cli.main(["audit-calibration", "--input", str(ambig_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 3. Non-contiguous indexed probability columns (prob_0, prob_2) -> 4
    gap_csv = tmp_path / "gap_cal.csv"
    gap_csv.write_text("y_true,prob_0,prob_2\n0,0.8,0.2\n", encoding="utf-8")
    assert cli.main(["audit-calibration", "--input", str(gap_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 4. --val-input missing logits -> 4
    val_no_logits = tmp_path / "val_probs_only.npz"
    np.savez(val_no_logits, y_true=np.array([0, 1]), probs=np.array([[0.8, 0.2], [0.3, 0.7]]))
    assert cli.main(
        ["audit-calibration", "--input", str(cal_json), "--val-input", str(val_no_logits)]
    ) == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # 5. Unsupported extension, duplicate CSV headers, empty CSV -> 4
    bad_ext = tmp_path / "splits.txt"
    bad_ext.write_text("split\ntrain\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(bad_ext)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("split,split\ntrain,test\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(dup_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("split,subject\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(empty_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 6. Non-finite CLI option (--min-temporal-gap nan) -> 4
    ok_csv = tmp_path / "ok.csv"
    ok_csv.write_text("split,subject\ntrain,s1\ntest,s2\n", encoding="utf-8")
    assert cli.main(
        ["audit-splits", "--input", str(ok_csv), "--min-temporal-gap", "nan"]
    ) == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # 7. Negative guard-band curve value -> 4
    ov_csv = tmp_path / "ov.csv"
    ov_csv.write_text("split,start,end\ntrain,0.0,1.0\ntest,2.0,3.0\n", encoding="utf-8")
    assert cli.main(
        ["audit-overlap", "--metadata", str(ov_csv), "--guard-band-curve", "0,-1,2"]
    ) == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()

    # 8. OOD non-npz and mismatched y_train length -> 4
    assert cli.main(["audit-ood", "--input", str(ok_csv)]) == int(ExitCode.INPUT_VALIDATION_ERROR)
    capsys.readouterr()
    bad_ood = tmp_path / "bad_ood.npz"
    np.savez(
        bad_ood,
        X_train=np.ones((4, 2)),
        y_train=np.array([0, 1]),
        X_id_test=np.ones((2, 2)),
        X_ood_test=np.ones((2, 2)),
    )
    assert cli.main(["audit-ood", "--input", str(bad_ood)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 9. audit-all strict=true in config + conflicting split config options
    cfg_strict = tmp_path / "strict_cfg.json"
    cfg_strict.write_text(
        json.dumps(
            {
                "strict": True,
                "splits": {
                    "input": ok_csv.name,
                    "allow_subject_overlap": True,
                    "require_subject_disjoint": True,
                },
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["audit-all", "--config", str(cfg_strict)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # 10. Writing --out to a directory triggers OSError -> RUNTIME_ERROR (1) + JSON on stdout
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    rc_io = cli.main(["audit-splits", "--input", str(ok_csv), "--out", str(out_dir)])
    assert rc_io == int(ExitCode.RUNTIME_ERROR)
    rep_io = _parse_strict_report(capsys.readouterr().out)
    assert any(f.code == "CLI_OUTPUT_WRITE_ERROR" for f in rep_io.findings)

