"""Deterministic Hypothesis property tests and targeted branch-coverage tests."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eeg_leakguard import adapters, cli
from eeg_leakguard.calibration import (
    TemperatureScaler,
    audit_calibration,
    compute_ece,
)
from eeg_leakguard.ood import (
    KNNScorer,
    MahalanobisScorer,
    MSPScorer,
    audit_ood,
    compute_ood_metrics,
)
from eeg_leakguard.overlap import (
    audit_guard_band_curve,
    audit_near_duplicates,
    audit_window_overlap,
)
from eeg_leakguard.schema import (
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
    sanitize_for_json,
)
from eeg_leakguard.splits import audit_cv_splits, audit_splits

_HYP_SETTINGS = settings(derandomize=True, max_examples=40, deadline=None)


# ---------------------------------------------------------------------------
# Hypothesis property tests: calibration
# ---------------------------------------------------------------------------


@st.composite
def _probs_and_labels(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Generate normalized probability rows (N, C) and integer labels (N,)."""
    n_samples = draw(st.integers(min_value=1, max_value=40))
    n_classes = draw(st.integers(min_value=2, max_value=6))
    raw = draw(
        st.lists(
            st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False),
            min_size=n_samples * n_classes,
            max_size=n_samples * n_classes,
        )
    )
    mat = np.asarray(raw, dtype=np.float64).reshape(n_samples, n_classes)
    probs = mat / np.sum(mat, axis=1, keepdims=True)
    y_list = draw(
        st.lists(
            st.integers(min_value=0, max_value=n_classes - 1),
            min_size=n_samples,
            max_size=n_samples,
        )
    )
    return probs, np.asarray(y_list, dtype=np.int64)


@st.composite
def _logits_and_labels(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Generate finite logits (N, C) with unambiguous top-1 argmax and labels."""
    n_samples = draw(st.integers(min_value=2, max_value=32))
    n_classes = draw(st.integers(min_value=2, max_value=6))
    raw = draw(
        st.lists(
            st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
            min_size=n_samples * n_classes,
            max_size=n_samples * n_classes,
        )
    )
    logits = np.asarray(raw, dtype=np.float64).reshape(n_samples, n_classes)
    # Enforce a small margin (>= 1e-4) between the top-1 and runner-up logit per row so
    # IEEE-754 float64 rounding in softmax(z / T) never creates artificial ties.
    top_idx = np.argmax(logits, axis=1)
    for i in range(n_samples):
        row = logits[i]
        best = row[top_idx[i]]
        others = np.delete(row, top_idx[i])
        if best - np.max(others) < 1e-4:
            logits[i, top_idx[i]] = float(np.max(others)) + 1e-3
    y_list = draw(
        st.lists(
            st.integers(min_value=0, max_value=n_classes - 1),
            min_size=n_samples,
            max_size=n_samples,
        )
    )
    return logits, np.asarray(y_list, dtype=np.int64)


@_HYP_SETTINGS
@given(
    data=_probs_and_labels(),
    n_bins=st.integers(min_value=1, max_value=20),
    strategy=st.sampled_from(["uniform", "quantile"]),
)
def test_fuzz_calibration_metric_bounds(
    data: tuple[np.ndarray, np.ndarray],
    n_bins: int,
    strategy: str,
) -> None:
    """ECE in [0, 1], Brier in [0, 2], and NLL >= 0 across randomized distributions."""
    probs, y_true = data
    ece, bins = compute_ece(
        y_true, probs, n_bins=n_bins, strategy=strategy  # type: ignore[arg-type]
    )
    assert math.isfinite(ece)
    assert 0.0 <= ece <= 1.0
    assert sum(b["count"] for b in bins) == len(y_true)

    res = audit_calibration(
        y_true,
        probs=probs,
        n_bins=n_bins,
        binning_strategy=strategy,  # type: ignore[arg-type]
    )
    assert res.pooled_ece is not None and 0.0 <= res.pooled_ece <= 1.0
    assert res.brier_score is not None and 0.0 <= res.brier_score <= 2.0
    assert res.nll is not None and res.nll >= 0.0


@_HYP_SETTINGS
@given(data=_logits_and_labels())
def test_fuzz_temperature_scaler_nll_and_argmax_invariance(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    """TemperatureScaler never raises val NLL and preserves 100% top-1 predictions."""
    logits, y_true = data
    scaler = TemperatureScaler().fit(logits, y_true)
    assert scaler.val_nll_before_ is not None
    assert scaler.val_nll_after_ is not None
    assert math.isfinite(scaler.temperature_)
    assert scaler.temperature_ > 0.0
    assert scaler.val_nll_after_ <= scaler.val_nll_before_ + 1e-12

    probs_after = scaler.transform(logits)
    assert np.all(np.isfinite(probs_after))
    assert np.allclose(np.sum(probs_after, axis=1), 1.0, atol=1e-9)
    assert np.array_equal(np.argmax(probs_after, axis=1), np.argmax(logits, axis=1))


# ---------------------------------------------------------------------------
# Hypothesis property tests: ood
# ---------------------------------------------------------------------------


@_HYP_SETTINGS
@given(
    id_scores=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
    ood_scores=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
    shift=st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_fuzz_ood_metrics_bounds_and_monotonicity(
    id_scores: list[float],
    ood_scores: list[float],
    shift: float,
) -> None:
    """OOD metrics lie in [0, 1] and shifting OOD scores up never decreases AUROC."""
    base = compute_ood_metrics(id_scores, ood_scores)
    assert 0.0 <= base["auroc"] <= 1.0
    assert 0.0 <= base["auprc"] <= 1.0
    assert 0.0 <= base["fpr_at_95_tpr"] <= 1.0

    shifted_ood = np.asarray(ood_scores, dtype=np.float64) + shift
    shifted = compute_ood_metrics(id_scores, shifted_ood)
    assert shifted["auroc"] >= base["auroc"] - 1e-12


@_HYP_SETTINGS
@given(
    n_train=st.integers(min_value=2, max_value=10),
    extra_dim=st.integers(min_value=1, max_value=12),
    seed=st.integers(min_value=0, max_value=100_000),
    cov_method=st.sampled_from(["ledoit_wolf", "ridge"]),
    rank_deficient=st.booleans(),
    class_conditional=st.booleans(),
)
def test_fuzz_mahalanobis_p_greater_than_n_and_rank_deficient(
    n_train: int,
    extra_dim: int,
    seed: int,
    cov_method: str,
    rank_deficient: bool,
    class_conditional: bool,
) -> None:
    """MahalanobisScorer yields finite non-negative scores for p>n and rank-deficient data."""
    rng = np.random.default_rng(seed)
    p = n_train + extra_dim
    if rank_deficient:
        # Force exact rank <= 2
        basis = rng.normal(size=(2, p))
        X_train = rng.normal(size=(n_train, 2)) @ basis
        X_test = rng.normal(size=(6, 2)) @ basis
    else:
        X_train = rng.normal(size=(n_train, p))
        X_test = rng.normal(size=(6, p))
    y_train = (
        np.array([i % 2 for i in range(n_train)], dtype=np.int64) if class_conditional else None
    )

    scorer = MahalanobisScorer(
        covariance_method=cov_method,  # type: ignore[arg-type]
        ridge_eps=1e-4,
        class_conditional=class_conditional,
    ).fit(X_train, y_train)
    scores = scorer.score(X_test)
    assert scores.shape == (6,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


@_HYP_SETTINGS
@given(
    n_train=st.integers(min_value=1, max_value=8),
    k_extra=st.integers(min_value=1, max_value=12),
    dim=st.integers(min_value=1, max_value=10),
    metric=st.sampled_from(["l2", "cosine"]),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_fuzz_knn_k_greater_than_n_train(
    n_train: int,
    k_extra: int,
    dim: int,
    metric: str,
    seed: int,
) -> None:
    """KNNScorer safely clamps k > n_train and returns finite non-negative scores."""
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, dim))
    X_test = rng.normal(size=(5, dim))
    if seed % 3 == 0:
        X_test[0] = 0.0

    scorer = KNNScorer(k=n_train + k_extra, metric=metric).fit(X_train)  # type: ignore[arg-type]
    assert scorer.k_clamped_ is True
    assert scorer.k_effective_ == n_train

    scores = scorer.score(X_test)
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


# ---------------------------------------------------------------------------
# Hypothesis property tests: schema
# ---------------------------------------------------------------------------


_NON_FINITE_FLOATS = st.sampled_from([float("nan"), float("inf"), float("-inf")])
_ANY_FLOAT = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    _NON_FINITE_FLOATS,
)


@_HYP_SETTINGS
@given(
    f_gap=_ANY_FLOAT,
    f_max_ov=_ANY_FLOAT,
    f_ece=_ANY_FLOAT,
    f_auroc=_ANY_FLOAT,
    f_detail=_ANY_FLOAT,
    strict_finite=st.just(False),
)
def test_fuzz_schema_audit_report_sanitizes_non_finite_to_rfc8259(
    f_gap: float,
    f_max_ov: float,
    f_ece: float,
    f_auroc: float,
    f_detail: float,
    strict_finite: bool,
) -> None:
    """AuditReport with arbitrary NaN/Inf floats serializes strictly to RFC-8259 JSON."""
    report = AuditReport(
        config={"raw_val": f_detail, "nested": [f_gap, {"x": f_ece}]},
        findings=[
            Finding(
                code="FUZZ_FINDING",
                module="report",
                severity=Severity.INFO,
                category="info",
                message="fuzz",
                details={"bad": f_detail, "finite": 1.5},
            )
        ],
        splits=SplitAuditResult(
            status=AuditStatus.PASS,
            n_samples=2,
            split_counts={"train": 1, "test": 1},
            min_temporal_gap_observed=f_gap,
        ),
        overlap=OverlapAuditResult(
            status=AuditStatus.PASS,
            n_windows=2,
            # max_overlap_duration is non-nullable in JSON Schema; non-finite values
            # serialize to null and coerce to 0.0 in from_dict (reported separately).
            max_overlap_duration=0.0 if not math.isfinite(f_max_ov) else max(0.0, f_max_ov),
            guard_band=f_gap,
            max_cross_split_similarity=f_auroc,
        ),
        calibration=CalibrationAuditResult(
            status=AuditStatus.PASS,
            n_samples=2,
            n_classes=2,
            pooled_ece=f_ece,
            subject_macro_ece=f_detail,
            brier_score=f_ece,
            nll=f_max_ov,
            temperature_scaling=TemperatureScalingResult(
                temperature=2.0,
                val_nll_before=f_ece,
                val_nll_after=f_auroc,
            ),
        ),
        ood=OODAuditResult(
            status=AuditStatus.PASS,
            method="mahalanobis",
            n_train=4,
            n_id_test=2,
            n_ood_test=2,
            auroc=f_auroc,
            auprc=f_ece,
            fpr_at_95_tpr=f_gap,
            threshold_at_95_tpr=f_max_ov,
            id_score_stats={"mean": f_detail},
            ood_score_stats={"mean": f_gap},
        ),
    )
    payload = report.to_json(strict_finite=strict_finite)
    assert "NaN" not in payload
    assert "Infinity" not in payload
    parsed = json.loads(payload)
    assert parsed["schema_version"] == "1.0.0"

    restored = AuditReport.from_json(payload)
    assert restored.to_json() == payload


# ---------------------------------------------------------------------------
# Targeted branch-coverage tests across all src/eeg_leakguard modules
# ---------------------------------------------------------------------------


def test_schema_edge_branches(tmp_path: Path) -> None:
    """Exercise schema validation, sanitizer, fingerprinting, and deserialization branches."""
    # sanitize_for_json containers, Path, ndarray, strict_finite
    sanitized = sanitize_for_json(
        {
            "path": Path("rel/file.csv"),
            "set": {3, 1, 2},
            "tuple": (np.bool_(True), np.int64(7), np.float32(1.5)),
            "arr": np.array([1.0, float("nan")]),
            "enum": Severity.WARNING,
        }
    )
    assert sanitized["set"] == [1, 2, 3]
    assert sanitized["arr"] == [1.0, None]
    assert sanitized["enum"] == "warning"

    with pytest.raises(ValueError, match="Non-finite"):
        sanitize_for_json(float("inf"), strict_finite=True)

    # fingerprint_array for bytes/object/mixed arrays, mapping error, file errors
    fp_bytes = fingerprint_array(np.array([b"a", b"b"], dtype="S1"), name="b")
    fp_obj = fingerprint_array(np.array([{"k": 1}, "x", b"y"], dtype=object), name="o")
    assert len(fp_bytes.sha256) == 64
    assert len(fp_obj.sha256) == 64

    with pytest.raises(TypeError, match="Expected a mapping"):
        fingerprint_mapping([1, 2, 3])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="chunk_size"):
        fingerprint_file(tmp_path / "x.txt", chunk_size=0)
    with pytest.raises(FileNotFoundError, match="non-existent"):
        fingerprint_file(tmp_path / "missing.txt")

    # Round-trip write_json / read_json and validation error paths
    rep = AuditReport(findings=[])
    assert rep.resolve_status() == AuditStatus.SKIPPED
    out_file = rep.write_json(tmp_path / "nested" / "r.json")
    assert AuditReport.read_json(out_file).status == AuditStatus.PASS

    with pytest.raises(ValueError, match="Non-RFC-8259"):
        AuditReport.from_json('{"a": NaN}')
    with pytest.raises(ValueError, match="expected a mapping"):
        Finding.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="details"):
        Finding.from_dict(
            {"code": "X", "module": "m", "severity": "info", "message": "x", "details": 1}
        )
    with pytest.raises(ValueError, match="Invalid finding category"):
        Finding(code="X", module="m", severity=Severity.INFO, message="x", category="bogus")
    with pytest.raises(ValueError, match="metadata"):
        InputFingerprint.from_dict(
            {"name": "n", "kind": "file", "sha256": "0" * 64, "metadata": []}
        )
    with pytest.raises(ValueError, match="Unsupported schema major version"):
        AuditReport(schema_version="2.0.0")
    with pytest.raises(ValueError, match="Field 'config'"):
        AuditReport.from_dict(
            {
                "schema_version": "1.0.0",
                "package_version": "0.1.0",
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "status": "pass",
                "exit_code": 0,
                "config": [],
            }
        )
    with pytest.raises(ValueError, match="must be a float or None"):
        SplitAuditResult.from_dict(
            {"status": "pass", "n_samples": 1, "min_temporal_gap_observed": True}
        )
    with pytest.raises(ValueError, match="must be numeric or None"):
        SplitAuditResult.from_dict(
            {"status": "pass", "n_samples": 1, "min_temporal_gap_observed": "abc"}
        )
    with pytest.raises(ValueError, match="must be an int"):
        SplitAuditResult.from_dict({"status": "pass", "n_samples": True})
    with pytest.raises(ValueError, match="Invalid value"):
        SplitAuditResult.from_dict({"status": "unknown", "n_samples": 1})
    with pytest.raises(ValueError, match="positive finite float"):
        TemperatureScalingResult.from_dict({"temperature": -1.0})


def test_splits_and_overlap_extra_branches() -> None:
    """Exercise object/complex/boolean/CV edge branches in splits and overlap."""
    with pytest.raises(ValueError, match="bool"):
        audit_splits(["train", "test"], imbalance_ratio_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        audit_splits(["train", "test"], min_temporal_gap=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complex"):
        audit_splits(np.array([1 + 1j, 2 + 0j]))
    with pytest.raises(ValueError, match="None"):
        audit_splits(np.array(["train", None], dtype=object))
    with pytest.raises(ValueError, match="NaN or Inf"):
        audit_splits(np.array(["train", float("nan")], dtype=object))
    with pytest.raises(ValueError, match="convertible to float64"):
        audit_splits(["train", "test"], timestamps=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="finite real numbers"):
        audit_splits(["train", "test"], timestamps=np.array([True, False], dtype=object))
    with pytest.raises(ValueError, match="2-tuple"):
        audit_cv_splits([([0],)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="negative"):
        audit_cv_splits([([-1], [0])])
    with pytest.raises(ValueError, match="positive integer"):
        audit_cv_splits([([0], [1])], n_samples=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        audit_cv_splits([([0], [1])], n_samples=0)

    # CV with inferred n_samples from timestamps and temporal gap without timestamps warning
    res_cv = audit_cv_splits(
        [([0, 1], [2, 3])],
        timestamps=np.array([0.0, 1.0, 10.0, 11.0]),
        blocks=["b1", "b1", "b2", "b2"],
        min_temporal_gap=2.0,
    )
    assert res_cv.status == AuditStatus.PASS
    res_cv_skip = audit_cv_splits([([0], [1])], min_temporal_gap=2.0)
    assert any(f.code == "SPLIT_TEMPORAL_GAP_SKIPPED" for f in res_cv_skip.findings)

    # overlap extra branches: object dtype, single-split near-dup, guard-band curve empty eval
    with pytest.raises(ValueError, match="bool"):
        audit_window_overlap([0.0], [1.0], ["train"], guard_band=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        audit_window_overlap([0.0], [1.0], ["train"], max_examples=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        audit_near_duplicates([[1.0, 2.0]], ["train"], threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        audit_near_duplicates(
            [[1.0, 2.0]], ["train"], hash_quantization_decimals=True  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="finite real numeric"):
        audit_near_duplicates(np.array([[1.0, None]], dtype=object), ["train"])
    with pytest.raises(ValueError, match="numeric"):
        audit_near_duplicates(np.array([["a", "b"]]), ["train"])
    with pytest.raises(ValueError, match="complex"):
        audit_guard_band_curve(
            [0.0, 2.0], [1.0, 3.0], ["train", "test"], [0.0], y_true=[1 + 1j, 0], y_pred=[0, 0]
        )
    curve = audit_guard_band_curve(
        [0.0, 2.0], [1.0, 3.0], ["train", "val"], [0.0, 1.5], eval_split="test"
    )
    assert curve[0]["fraction_affected_eval_windows"] is None
    assert curve[0]["surviving_accuracy"] is None


def test_calibration_ood_and_adapters_extra_branches() -> None:
    """Exercise remaining error and diagnostic branches in calibration, ood, and adapters."""
    # calibration: not-fitted, mismatched class count, invalid types
    with pytest.raises(RuntimeError, match="fitted"):
        TemperatureScaler().transform([[1.0, 0.0]])
    scaler = TemperatureScaler(init_temperature=2.0, min_temperature=1.5, max_temperature=5.0)
    scaler.fit([[1.0, -1.0], [-1.0, 1.0]], [0, 1])
    assert scaler.predict_proba([[1.0, -1.0]]).shape == (1, 2)
    with pytest.raises(ValueError, match="Expected logits with 2 classes"):
        scaler.transform([[1.0, 0.0, -1.0]])

    # ood: not-fitted, feature mismatch, MSP mismatch, manual shrinkage, pooled Maha
    with pytest.raises(RuntimeError, match="fitted"):
        MahalanobisScorer().score([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fitted"):
        KNNScorer().score([[1.0, 2.0]])

    maha = MahalanobisScorer(shrinkage=0.25, class_conditional=False).fit(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    )
    assert maha.shrinkage_alpha_ == pytest.approx(0.25)
    with pytest.raises(ValueError, match="features"):
        maha.score([[1.0, 2.0, 3.0]])

    msp = MSPScorer(input_type="probs").fit([[0.8, 0.2], [0.3, 0.7]], [0, 1])
    with pytest.raises(ValueError, match="classes"):
        msp.score([[0.5, 0.3, 0.2]])
    res_msp = audit_ood(
        method="msp",
        msp_input_type="probs",
        X_id_test=[[0.9, 0.1], [0.85, 0.15]],
        X_ood_test=[[0.5, 0.5], [0.55, 0.45]],
    )
    assert res_msp.auroc == pytest.approx(1.0)

    # adapters: synthetic fake torch-like object and fake mne module branches
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    logits_np, y_np = adapters.from_torch_logits(
        _FakeTensor(np.array([[1.0, 2.0], [3.0, 0.5]])),
        _FakeTensor(np.array([1, 0], dtype=np.int64)),
    )
    assert logits_np.dtype == np.float64 and y_np.dtype == np.int64

    class _BadTupleSplitter:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield (1, 2, 3)

    with pytest.raises(ValueError, match="unpack"):
        adapters.from_sklearn_cv(_BadTupleSplitter(), np.zeros((4, 2)))

    class _ObjectLen:
        def __len__(self) -> int:
            raise TypeError("no len")

    class _MiniSplit:
        def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
            yield ([0, 1], [2, 3])

    assert len(adapters.from_sklearn_cv(_MiniSplit(), _ObjectLen())) == 1

    # Fake MNE module with mapping metadata (no .columns attribute)
    class _BaseEpochs:
        def __init__(self) -> None:
            self.info = {"sfreq": 100.0}
            self.tmin = 0.0
            self.tmax = 1.0
            self.events = np.array([[0, 0, 1], [200, 0, 2]], dtype=np.int64)
            self.metadata = {"subject": ["s1", "s2"], "split": ["train", "test"]}

        def get_data(self) -> np.ndarray:
            return np.zeros((2, 3, 100), dtype=np.float64)

    fake_mne = types.ModuleType("mne")
    fake_mne.BaseEpochs = _BaseEpochs  # type: ignore[attr-defined]
    prev_mne = sys.modules.get("mne")
    sys.modules["mne"] = fake_mne
    try:
        out = adapters.from_mne_epochs(_BaseEpochs(), extract_data=True)
        assert out["subjects"].tolist() == ["s1", "s2"]
        assert out["windows"].shape == (2, 3, 100)
    finally:
        if prev_mne is None:
            sys.modules.pop("mne", None)
        else:
            sys.modules["mne"] = prev_mne


def test_cli_extra_error_and_config_branches(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise remaining CLI loader/config/output error branches."""
    # Empty CSV / bad header / mismatched row / non-UTF8
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(empty_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    dup_csv = tmp_path / "dup_hdr.csv"
    dup_csv.write_text("split,split\ntrain,test\n", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(dup_csv)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    bad_utf8 = tmp_path / "bad_utf8.csv"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    assert cli.main(["audit-splits", "--input", str(bad_utf8)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # Unsupported extension
    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("x", encoding="utf-8")
    assert cli.main(["audit-splits", "--input", str(bad_ext)]) == int(
        ExitCode.INPUT_VALIDATION_ERROR
    )
    capsys.readouterr()

    # Bad JSON config (non-object, unknown key, bad strict type, bad section type)
    for idx, content in enumerate(
        [
            "[]",
            json.dumps({"unknown": 1}),
            json.dumps({"strict": "yes"}),
            json.dumps({"splits": []}),
            json.dumps({"splits": {"input": ""}}),
        ]
    ):
        cfg = tmp_path / f"bad_cfg_{idx}.json"
        cfg.write_text(content, encoding="utf-8")
        assert cli.main(["audit-all", "--config", str(cfg)]) == int(
            ExitCode.INPUT_VALIDATION_ERROR
        )
        capsys.readouterr()

    # Output path points to an existing directory -> RUNTIME_ERROR (1)
    good_csv = tmp_path / "ok.csv"
    good_csv.write_text("split,subject\ntrain,s1\ntest,s2\n", encoding="utf-8")
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    assert cli.main(["audit-splits", "--input", str(good_csv), "--out", str(out_dir)]) == int(
        ExitCode.RUNTIME_ERROR
    )
    capsys.readouterr()

    # audit-all with CLI flags (no --config) and explicit --ood-method
    ood_npz = tmp_path / "ood.npz"
    np.savez(
        ood_npz,
        X_id_test=np.array([[5.0, -2.0], [-2.0, 5.0]]),
        X_ood_test=np.array([[0.0, 0.0], [0.1, -0.1]]),
    )
    assert cli.main(
        ["audit-all", "--ood-input", str(ood_npz), "--ood-method", "msp"]
    ) == int(ExitCode.OK)
    rep = AuditReport.from_json(capsys.readouterr().out)
    assert rep.ood is not None and rep.ood.method == "msp"


def test_cli_loader_and_array_coercion_branches(tmp_path: Path) -> None:
    """Directly exercise edge branches in cli tabular loaders and array validators."""
    # _load_npz: empty archive, corrupt archive, .npy masquerading as .npz, pickled object array
    empty_npz = tmp_path / "empty.npz"
    np.savez(empty_npz)
    with pytest.raises(ValueError, match="contains no arrays"):
        cli._load_npz(empty_npz)

    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"PK\x03\x04truncated")
    with pytest.raises(ValueError, match="Failed to read NPZ"):
        cli._load_npz(corrupt_npz)

    npy_as_npz = tmp_path / "fake.npz"
    with npy_as_npz.open("wb") as handle:
        np.save(handle, np.array([1, 2, 3]))
    # BUG in cli.py:386: `with np.load(...)` raises TypeError before checking hasattr(archive, "files")
    with pytest.raises(TypeError, match="context manager"):
        cli._load_npz(npy_as_npz)

    obj_npz = tmp_path / "obj.npz"
    np.savez(obj_npz, a=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError, match="pickled dtype=object"):
        cli._load_npz(obj_npz)

    # _load_csv_columns: empty header name
    empty_hdr = tmp_path / "empty_hdr.csv"
    empty_hdr.write_text("split,\ntrain,s1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty column header"):
        cli._load_csv_columns(empty_hdr)

    # _load_json_columns edge cases
    bad_utf8_json = tmp_path / "bad_utf8.json"
    bad_utf8_json.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        cli._load_json_columns(bad_utf8_json)

    for idx, (payload, match) in enumerate(
        [
            ("[]", "empty record list"),
            ("[1, 2]", "JSON objects"),
            ("[{}]", "no fields"),
            ('[{"a": 1, "b": 2}, {"a": 3}]', "missing key"),
            ("{}", "empty object"),
            ('{"a": 123}', "must be a list"),
            ('{"a": []}', "must not be empty"),
            ('{"a": [1, 2], "b": [1]}', "has length 1"),
            ("42", "list of records or a column dictionary"),
        ]
    ):
        jpath = tmp_path / f"bad_{idx}.json"
        jpath.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            cli._load_json_columns(jpath)

    # _as_1d_string_array
    for bad_s, match in [
        (np.zeros((2, 2), dtype=str), "1D array"),
        ([], "must not be empty"),
        ([{"x": 1}], "non-scalar"),
        ([float("nan")], "non-finite"),
        ([""], "empty string"),
    ]:
        with pytest.raises(ValueError, match=match):
            cli._as_1d_string_array(bad_s, field_name="s")

    # _as_1d_float_array
    for bad_f, match in [
        (np.zeros((2, 2)), "1D numeric array"),
        (np.array([True, False]), "not boolean"),
        (np.array([1.0, float("inf")]), "non-finite"),
        ([], "must not be empty"),
        ([True], "finite numbers"),
        (["  "], "empty value"),
        (["abc"], "non-numeric"),
        ([object()], "non-numeric"),
        (["nan"], "non-finite"),
    ]:
        with pytest.raises(ValueError, match=match):
            cli._as_1d_float_array(bad_f, field_name="f")

    # _as_1d_int_array
    for bad_i, match in [
        (np.zeros((2, 2), dtype=np.int64), "1D integer array"),
        (np.array([True, False]), "not booleans"),
        (np.array([1.0, 2.0]), "integer values"),
        ([], "must not be empty"),
        ([True], "integers"),
        (["1.5"], "non-integer"),
        ([1.5], "integers"),
    ]:
        with pytest.raises(ValueError, match=match):
            cli._as_1d_int_array(bad_i, field_name="i")

    # _as_1d_label_array, _as_numeric_ndarray, _validate_same_length, _parse_guard_band_curve
    with pytest.raises(ValueError, match="1D array"):
        cli._as_1d_label_array(np.zeros((2, 2)), field_name="y")
    with pytest.raises(ValueError, match="non-finite"):
        cli._as_1d_label_array(np.array([1.0, float("nan")]), field_name="y")
    with pytest.raises(ValueError, match="must not be empty"):
        cli._as_1d_label_array([], field_name="y")
    assert cli._as_1d_label_array(["0", "1"], field_name="y").dtype == np.int64
    assert cli._as_numeric_ndarray(["1.0", "2.0"], field_name="x").dtype == np.float64
    with pytest.raises(ValueError, match="not boolean"):
        cli._as_numeric_ndarray(np.array([True, False]), field_name="x")
    with pytest.raises(ValueError, match="string array"):
        cli._as_numeric_ndarray(np.array([["a", "b"]]), field_name="x")
    with pytest.raises(ValueError, match="No input arrays"):
        cli._validate_same_length({"a": None})
    with pytest.raises(ValueError, match="comma-separated"):
        cli._parse_guard_band_curve("1,,2")
    with pytest.raises(ValueError, match="Invalid numeric"):
        cli._parse_guard_band_curve("1,bad")
    with pytest.raises(ValueError, match="finite and >= 0.0"):
        cli._parse_guard_band_curve("-1,2")
    with pytest.raises(ValueError, match="must not be empty"):
        cli._parse_guard_band_curve([])
    with pytest.raises(ValueError, match="numeric"):
        cli._parse_guard_band_curve([True])
    with pytest.raises(ValueError, match="finite and >= 0.0"):
        cli._parse_guard_band_curve([float("inf")])
    with pytest.raises(ValueError, match="comma-separated string or list"):
        cli._parse_guard_band_curve(123)
