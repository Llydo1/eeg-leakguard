"""Comprehensive tests for eeg_leakguard.schema, import hygiene, and Stage 0 contracts."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import eeg_leakguard
from eeg_leakguard.cli import build_parser
from eeg_leakguard.schema import (
    PACKAGE_VERSION,
    SCHEMA_VERSION,
    AuditReport,
    AuditStatus,
    CalibrationAuditResult,
    ExitCode,
    Finding,
    InputFingerprint,
    OODAuditResult,
    OverlapAuditResult,
    Severity,
    SplitAuditResult,
    TemperatureScalingResult,
    fingerprint_array,
    fingerprint_file,
    fingerprint_mapping,
    get_audit_report_json_schema,
    sanitize_for_json,
)


def _sample_full_report() -> AuditReport:
    """Construct a populated AuditReport covering all four modules."""
    fp_arr = fingerprint_array(np.arange(12, dtype=np.float64).reshape(3, 4), name="features")
    fp_cfg = fingerprint_mapping({"seed": 42, "guard_band": 2.0}, name="config")

    splits = SplitAuditResult(
        status=AuditStatus.PASS,
        n_samples=100,
        split_counts={"train": 70, "val": 15, "test": 15},
        n_folds=None,
        subject_overlaps={},
        session_overlaps={},
        block_overlaps={},
        temporal_gap_violations=[],
        min_temporal_gap_observed=10.5,
        per_fold_summary=[],
        single_class_splits=[],
        class_imbalance_warnings=[],
        findings=[],
        summary={"leakage_detected": False},
    )
    overlap = OverlapAuditResult(
        status=AuditStatus.PASS,
        n_windows=100,
        cross_split_interval_overlaps=0,
        max_overlap_duration=0.0,
        guard_band=2.0,
        guard_band_violations=0,
        exact_duplicate_pairs=0,
        near_duplicate_metric="cosine",
        near_duplicate_threshold=0.99,
        near_duplicate_pairs=0,
        max_cross_split_similarity=0.72,
        guard_band_curve=[
            {
                "guard_band": 0.0,
                "n_violating_pairs": 0,
                "n_affected_eval_windows": 0,
                "fraction_affected_eval_windows": 0.0,
                "n_surviving_eval_windows": 15,
                "surviving_accuracy": 0.8,
            }
        ],
        findings=[],
        summary={"clean": True},
    )
    calibration = CalibrationAuditResult(
        status=AuditStatus.PASS,
        n_samples=15,
        n_classes=3,
        n_subjects=3,
        pooled_ece=0.04,
        subject_macro_ece=0.05,
        subject_ece_std=0.01,
        subject_ece_min=0.04,
        subject_ece_max=0.06,
        pooled_vs_macro_gap=0.01,
        brier_score=0.22,
        nll=0.45,
        n_bins=10,
        binning_strategy="uniform",
        reliability_bins=[
            {
                "bin_index": 0,
                "lower": 0.0,
                "upper": 0.1,
                "count": 0,
                "avg_confidence": None,
                "avg_accuracy": None,
                "gap": 0.0,
            }
        ],
        per_subject_ece={"sub-01": {"ece": 0.04, "n_samples": 5}},
        temperature_scaling=TemperatureScalingResult(
            temperature=1.35,
            val_nll_before=0.52,
            val_nll_after=0.44,
            test_ece_before=0.04,
            test_ece_after=0.02,
            test_subject_macro_ece_before=0.05,
            test_subject_macro_ece_after=0.03,
            test_nll_before=0.45,
            test_nll_after=0.41,
            test_brier_before=0.22,
            test_brier_after=0.20,
            converged=True,
        ),
        findings=[],
        summary={"gap_flagged": False},
    )
    ood = OODAuditResult(
        status=AuditStatus.PASS,
        method="mahalanobis",
        covariance_method="ledoit_wolf",
        shrinkage_alpha=0.18,
        feature_dim=64,
        n_train=70,
        n_id_test=15,
        n_ood_test=15,
        auroc=0.96,
        auprc=0.95,
        fpr_at_95_tpr=0.07,
        threshold_at_95_tpr=4.25,
        id_score_stats={"mean": 2.1, "std": 0.6, "median": 2.0, "p95": 4.25},
        ood_score_stats={"mean": 7.5, "std": 1.1, "median": 7.4, "p95": 9.1},
        findings=[],
        summary={"strong_separation": True},
    )

    return AuditReport(
        timestamp_utc="2026-01-15T12:00:00Z",
        input_fingerprints=[fp_arr, fp_cfg],
        config={"strict": False},
        splits=splits,
        overlap=overlap,
        calibration=calibration,
        ood=ood,
    ).finalize()


def test_full_report_dict_and_json_roundtrip(tmp_path: Path) -> None:
    """AuditReport survives to_dict/from_dict, to_json/from_json, and disk I/O identically."""
    report = _sample_full_report()
    assert report.schema_version == SCHEMA_VERSION
    assert report.package_version == PACKAGE_VERSION
    assert report.status == AuditStatus.PASS
    assert report.exit_code == ExitCode.OK

    as_dict = report.to_dict()
    rebuilt_from_dict = AuditReport.from_dict(as_dict)
    assert rebuilt_from_dict == report

    raw_json = report.to_json(indent=2)
    rebuilt_from_json = AuditReport.from_json(raw_json)
    assert rebuilt_from_json == report

    out_file = tmp_path / "nested" / "audit_report.json"
    written = report.write_json(out_file)
    assert written == out_file
    assert AuditReport.read_json(out_file) == report


def test_strict_rfc8259_json_no_nan_or_inf() -> None:
    """to_json() never emits NaN/Infinity tokens and converts them cleanly to null (or raises)."""
    ood = OODAuditResult(
        status=AuditStatus.WARN,
        method="mahalanobis",
        auroc=float("nan"),
        auprc=float("inf"),
        fpr_at_95_tpr=float("-inf"),
        id_score_stats={"mean": float("nan"), "std": np.float64("inf")},
        findings=[
            Finding(
                code="OOD_DEGENERATE",
                module="ood",
                severity=Severity.WARNING,
                category="quality",
                message="Degenerate scores encountered.",
                details={"raw_metric": float("nan"), "arr": np.array([1.0, np.inf, -np.inf])},
            )
        ],
    )
    report = AuditReport(ood=ood, config={"threshold": float("nan")}).finalize()

    # Default mode: converts non-finite floats to JSON null cleanly with allow_nan=False
    serialized = report.to_json()
    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    parsed = json.loads(serialized)
    assert parsed["ood"]["auroc"] is None
    assert parsed["ood"]["auprc"] is None
    assert parsed["ood"]["fpr_at_95_tpr"] is None
    assert parsed["ood"]["id_score_stats"]["mean"] is None
    assert parsed["ood"]["id_score_stats"]["std"] is None
    assert parsed["ood"]["findings"][0]["details"]["arr"] == [1.0, None, None]
    assert parsed["config"]["threshold"] is None

    # strict_finite=True must raise ValueError explicitly
    with pytest.raises(ValueError, match="Non-finite float"):
        report.to_json(strict_finite=True)

    # from_json() must reject non-RFC-8259 JSON payloads containing bare NaN / Infinity
    bad_payload = serialized.replace('"auroc": null', '"auroc": NaN')
    with pytest.raises(ValueError, match="Non-RFC-8259"):
        AuditReport.from_json(bad_payload)


def test_deterministic_fingerprinting(tmp_path: Path) -> None:
    """SHA-256 helpers are deterministic across layouts, key orders, and file reads."""
    # Array layout invariance (C-order vs Fortran-order vs non-contiguous slice)
    base = np.arange(24, dtype=np.float64).reshape(4, 6)
    f_order = np.asfortranarray(base)
    big_endian = base.astype(">f8")
    fp_c = fingerprint_array(base, name="x")
    fp_f = fingerprint_array(f_order, name="x")
    fp_be = fingerprint_array(big_endian, name="x")
    assert len(fp_c.sha256) == 64
    assert fp_c.sha256 == fp_f.sha256 == fp_be.sha256
    assert fp_c.shape == [4, 6]

    # Different shape or value changes digest
    assert fingerprint_array(base.reshape(6, 4)).sha256 != fp_c.sha256
    modified = base.copy()
    modified[0, 0] = 999.0
    assert fingerprint_array(modified).sha256 != fp_c.sha256

    # String / object arrays fingerprint deterministically without hash-seed dependence
    fp_s1 = fingerprint_array(["sub-01", "sub-02", "sub-03"], name="subjects")
    fp_s2 = fingerprint_array(np.array(["sub-01", "sub-02", "sub-03"], dtype=object), name="subjects")
    assert fp_s1.sha256 == fp_s2.sha256

    # Mapping key-order invariance
    fp_m1 = fingerprint_mapping({"b": 2, "a": [1, {"y": 3, "x": 4}]}, name="cfg")
    fp_m2 = fingerprint_mapping({"a": [1, {"x": 4, "y": 3}], "b": 2}, name="cfg")
    assert fp_m1.sha256 == fp_m2.sha256
    assert fp_m1.metadata["keys"] == ["a", "b"]

    # File fingerprinting stores basename only (never absolute path)
    sample_file = tmp_path / "epochs_meta.csv"
    sample_file.write_text("split,subject\ntrain,sub-01\n", encoding="utf-8")
    fp_file1 = fingerprint_file(sample_file)
    fp_file2 = fingerprint_file(sample_file, chunk_size=4)
    assert fp_file1.sha256 == fp_file2.sha256
    assert fp_file1.metadata == {"filename": "epochs_meta.csv"}
    assert str(tmp_path) not in json.dumps(fp_file1.to_dict())

    with pytest.raises(FileNotFoundError):
        fingerprint_file(tmp_path / "missing.csv")


def test_exit_code_precedence_and_strict_mode() -> None:
    """Exit code resolution follows exact documented precedence in normal and strict modes."""
    # 1. Clean PASS -> OK (0)
    r_ok = AuditReport(splits=SplitAuditResult(status=AuditStatus.PASS, n_samples=10)).finalize()
    assert r_ok.status == AuditStatus.PASS
    assert r_ok.exit_code == ExitCode.OK

    # 2. Warning only -> WARN / OK (0) in normal mode; FAIL / non-zero in --strict
    warn_cal = CalibrationAuditResult(
        status=AuditStatus.WARN,
        n_samples=20,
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
    r_warn = AuditReport(calibration=warn_cal)
    assert r_warn.resolve_status(strict=False) == AuditStatus.WARN
    assert r_warn.resolve_exit_code(strict=False) == ExitCode.OK
    assert r_warn.resolve_status(strict=True) == AuditStatus.FAIL
    assert r_warn.resolve_exit_code(strict=True) == ExitCode.QUALITY_THRESHOLD_FAILED

    # 3. Leakage warning in --strict -> LEAKAGE_DETECTED (2)
    warn_split = SplitAuditResult(
        status=AuditStatus.WARN,
        n_samples=20,
        findings=[
            Finding(
                code="SPLIT_SUBJECT_OVERLAP_ALLOWED",
                module="splits",
                severity=Severity.WARNING,
                category="leakage",
                message="Within-subject overlap present.",
            )
        ],
    )
    r_warn_split = AuditReport(splits=warn_split)
    assert r_warn_split.resolve_exit_code(strict=False) == ExitCode.OK
    assert r_warn_split.resolve_exit_code(strict=True) == ExitCode.LEAKAGE_DETECTED

    # 4. Quality failure only -> QUALITY_THRESHOLD_FAILED (3)
    fail_ood = OODAuditResult(
        status=AuditStatus.FAIL,
        method="msp",
        findings=[
            Finding(
                code="OOD_AUROC_BELOW_MIN",
                module="ood",
                severity=Severity.ERROR,
                category="quality",
                message="AUROC below minimum.",
            )
        ],
    )
    r_qual = AuditReport(ood=fail_ood).finalize()
    assert r_qual.exit_code == ExitCode.QUALITY_THRESHOLD_FAILED

    # 5. Leakage + Quality failure -> LEAKAGE_DETECTED (2) outranks QUALITY (3)
    fail_overlap = OverlapAuditResult(
        status=AuditStatus.FAIL,
        n_windows=50,
        cross_split_interval_overlaps=3,
        findings=[
            Finding(
                code="WINDOW_INTERVAL_OVERLAP",
                module="overlap",
                severity=Severity.ERROR,
                category="leakage",
                message="3 overlapping windows across splits.",
            )
        ],
    )
    r_leak_and_qual = AuditReport(overlap=fail_overlap, ood=fail_ood).finalize()
    assert r_leak_and_qual.exit_code == ExitCode.LEAKAGE_DETECTED

    # 6. Validation error outranks Leakage (4 > 2 > 3 > 1 > 0)
    r_val = AuditReport(
        overlap=fail_overlap,
        ood=fail_ood,
        findings=[
            Finding(
                code="INPUT_NAN_DETECTED",
                module="input",
                severity=Severity.ERROR,
                category="validation",
                message="NaN found in timestamps.",
            )
        ],
    ).finalize()
    assert r_val.exit_code == ExitCode.INPUT_VALIDATION_ERROR

    # 7. Runtime error when no validation/leakage/quality error present -> RUNTIME_ERROR (1)
    r_rt = AuditReport(
        findings=[
            Finding(
                code="RUNTIME_IO_FAILURE",
                module="report",
                severity=Severity.ERROR,
                category="runtime",
                message="Unexpected I/O failure.",
            )
        ]
    ).finalize()
    assert r_rt.exit_code == ExitCode.RUNTIME_ERROR


def test_invariant_guards_on_scientific_contracts() -> None:
    """Schema dataclasses reject violations of fit_split and OOD direction invariants."""
    with pytest.raises(ValueError, match="fit_split='val'"):
        TemperatureScalingResult(
            temperature=1.2, val_nll_before=0.5, val_nll_after=0.4, fit_split="test"
        )

    with pytest.raises(ValueError, match="higher_is_ood"):
        OODAuditResult(status=AuditStatus.PASS, method="msp", score_direction="higher_is_id")

    with pytest.raises(ValueError, match="fpr_ood_at_95_tpr_id"):
        OODAuditResult(status=AuditStatus.PASS, method="msp", fpr95_definition="other")

    with pytest.raises(ValueError, match="fit_split='train'"):
        OODAuditResult(status=AuditStatus.PASS, method="msp", fit_split="test")

    with pytest.raises(ValueError, match="Unsupported schema major version"):
        AuditReport(schema_version="2.0.0")


def _validate_against_schema_node(value: Any, node: dict[str, Any], defs: dict[str, Any]) -> None:
    """Lightweight recursive validator for the subset of JSON Schema Draft 2020-12 used."""
    if "$ref" in node:
        ref_name = node["$ref"].split("/")[-1]
        _validate_against_schema_node(value, defs[ref_name], defs)
        return
    if "anyOf" in node:
        errors = []
        for branch in node["anyOf"]:
            try:
                _validate_against_schema_node(value, branch, defs)
                return
            except AssertionError as exc:
                errors.append(str(exc))
        raise AssertionError(f"Value {value!r} matched no anyOf branch: {errors}")

    if "const" in node:
        assert value == node["const"], f"Expected const {node['const']!r}, got {value!r}"
    if "enum" in node:
        assert value in node["enum"], f"Expected one of {node['enum']!r}, got {value!r}"

    expected_type = node.get("type")
    if expected_type is not None:
        types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        matched = False
        for t in types:
            if t == "null" and value is None:
                matched = True
            elif t == "boolean" and isinstance(value, bool):
                matched = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                matched = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                matched = math.isfinite(float(value))
            elif t == "string" and isinstance(value, str):
                matched = True
            elif t == "array" and isinstance(value, list):
                matched = True
            elif t == "object" and isinstance(value, dict):
                matched = True
        assert matched, f"Value {value!r} does not match JSON Schema type(s) {types}"

    if isinstance(value, dict):
        for req in node.get("required", []):
            assert req in value, f"Missing required key {req!r}"
        props = node.get("properties", {})
        addl = node.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                _validate_against_schema_node(v, props[k], defs)
            elif addl is False:
                raise AssertionError(f"Unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                _validate_against_schema_node(v, addl, defs)
    elif isinstance(value, list) and "items" in node:
        for elem in value:
            _validate_against_schema_node(elem, node["items"], defs)


def test_json_schema_structure_and_report_conformance() -> None:
    """get_audit_report_json_schema() is valid JSON and validates serialized AuditReport payloads."""
    schema = get_audit_report_json_schema()
    # Schema itself must serialize cleanly as strict RFC-8259 JSON
    dumped = json.dumps(schema, allow_nan=False)
    assert SCHEMA_VERSION in dumped
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"

    report = _sample_full_report()
    payload = json.loads(report.to_json())
    _validate_against_schema_node(payload, schema, schema["$defs"])

    # Also validate minimal report with all sub-modules None
    minimal_payload = json.loads(AuditReport().finalize().to_json())
    _validate_against_schema_node(minimal_payload, schema, schema["$defs"])


def test_cli_parser_exposes_all_stage0_subcommands() -> None:
    """CLI parser exposes all five documented subcommands and --strict/--out options."""
    parser = build_parser()
    for argv in (
        ["audit-splits", "--input", "meta.csv", "--strict", "--out", "r.json"],
        ["audit-overlap", "--metadata", "win.csv", "--guard-band", "2.0"],
        ["audit-calibration", "--input", "preds.npz", "--val-input", "val.npz"],
        ["audit-ood", "--input", "emb.npz", "--method", "mahalanobis"],
        ["audit-all", "--config", "cfg.json", "--strict"],
    ):
        ns = parser.parse_args(argv)
        assert ns.command == argv[0]


def test_core_import_hygiene_subprocess() -> None:
    """Importing eeg_leakguard in a clean Python process loads zero optional heavy frameworks."""
    src_dir = str(Path(eeg_leakguard.__file__).resolve().parents[1])
    code = (
        "import sys, json; "
        f"sys.path.insert(0, {src_dir!r}); "
        "import eeg_leakguard; "
        "forbidden = ['sklearn', 'mne', 'torch', 'pydantic']; "
        "loaded = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "print(json.dumps({'version': eeg_leakguard.__version__, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
    )
    result = json.loads(proc.stdout.strip())
    assert result["version"] == PACKAGE_VERSION
    assert result["loaded"] == []


def test_sanitize_for_json_rejects_unknown_types() -> None:
    """sanitize_for_json raises TypeError on non-serializable custom objects."""

    class _Opaque:
        pass

    with pytest.raises(TypeError, match="not JSON serializable"):
        sanitize_for_json(_Opaque())
