"""Comprehensive unit, planted-leakage, edge-case, and property tests for eeg_leakguard.splits."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eeg_leakguard.schema import (
    AuditReport,
    AuditStatus,
    ExitCode,
    Severity,
    get_audit_report_json_schema,
)
from eeg_leakguard.splits import audit_cv_splits, audit_splits


def _brute_force_temporal_oracle(
    timestamps: list[float],
    splits: list[str],
    groups: list[str],
    min_gap: float | None,
) -> tuple[float | None, int]:
    """Independent O(N^2) oracle for exact min temporal gap and violation count."""
    n = len(timestamps)
    min_obs: float | None = None
    violations = 0
    for i in range(n):
        for j in range(i + 1, n):
            if groups[i] == groups[j] and splits[i] != splits[j]:
                gap = abs(timestamps[i] - timestamps[j])
                if min_obs is None or gap < min_obs:
                    min_obs = gap
                if min_gap is not None and min_gap > 0.0 and gap < min_gap:
                    violations += 1
    return min_obs, violations


def test_clean_bids_hierarchical_splits_zero_false_positives() -> None:
    """Distinct subjects sharing 'ses-01' and 'run-01' produce 0% false positives."""
    splits = ["train", "train", "train", "train", "val", "val", "test", "test"]
    subjects = ["sub-01", "sub-01", "sub-02", "sub-02", "sub-03", "sub-03", "sub-04", "sub-04"]
    # Every subject uses identical BIDS session and block labels
    sessions = ["ses-01", "ses-02", "ses-01", "ses-02", "ses-01", "ses-01", "ses-01", "ses-02"]
    blocks = ["run-01", "run-01", "run-01", "run-01", "run-01", "run-02", "run-01", "run-01"]
    # Every subject starts at timestamp 0.0 — temporally independent across subjects
    timestamps = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]

    res = audit_splits(
        splits,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        timestamps=timestamps,
        labels=labels,
        min_temporal_gap=5.0,
    )

    assert res.status == AuditStatus.PASS
    assert res.n_samples == 8
    assert res.n_folds is None
    assert res.split_counts == {"train": 4, "val": 2, "test": 2}
    assert res.subject_overlaps == {}
    assert res.session_overlaps == {}
    assert res.block_overlaps == {}
    assert res.temporal_gap_violations == []
    assert res.min_temporal_gap_observed is None
    assert res.single_class_splits == []
    assert res.class_imbalance_warnings == []
    assert res.findings == []
    assert res.summary["leakage_detected"] is False

    report = AuditReport(splits=res).finalize()
    assert report.status == AuditStatus.PASS
    assert report.exit_code == ExitCode.OK


def test_bids_scoping_without_subjects_and_delimiter_collision_safety() -> None:
    """Blocks scope by session without subjects, and slash characters cannot collide."""
    # Blocks scoped by session when subjects=None
    res_blocks = audit_splits(
        ["train", "test"],
        sessions=["ses-01", "ses-02"],
        blocks=["run-01", "run-01"],
    )
    assert res_blocks.status == AuditStatus.PASS
    assert res_blocks.session_overlaps == {}
    assert res_blocks.block_overlaps == {}

    # Slash delimiter collision test: ("a/b", "c") vs ("a", "b/c") must NOT collide
    res_delim = audit_splits(
        ["train", "test"],
        subjects=["a/b", "a"],
        sessions=["c", "b/c"],
    )
    assert res_delim.status == AuditStatus.PASS
    assert res_delim.subject_overlaps == {}
    assert res_delim.session_overlaps == {}


def test_planted_subject_session_block_leakage_100_percent_detection() -> None:
    """Planted subject, session, and block overlaps are all detected with exact keys."""
    splits = ["train", "train", "val", "test", "test"]
    subjects = ["sub-01", "sub-02", "sub-02", "sub-01", "sub-03"]
    sessions = ["ses-01", "ses-01", "ses-02", "ses-01", "ses-01"]
    blocks = ["run-01", "run-01", "run-01", "run-01", "run-01"]

    res = audit_splits(splits, subjects=subjects, sessions=sessions, blocks=blocks)

    assert res.status == AuditStatus.FAIL
    assert res.subject_overlaps == {
        "train__val": ["sub-02"],
        "train__test": ["sub-01"],
    }
    # sub-02 has ses-01 in train and ses-02 in val -> NO session overlap for train__val
    # sub-01 shares ses-01 across train and test -> session & block overlap for train__test
    assert res.session_overlaps == {"train__test": ["sub-01/ses-01"]}
    assert res.block_overlaps == {"train__test": ["sub-01/ses-01/run-01"]}

    codes = {f.code for f in res.findings}
    assert codes == {"SPLIT_SUBJECT_LEAKAGE", "SPLIT_SESSION_LEAKAGE", "SPLIT_BLOCK_LEAKAGE"}
    assert all(f.severity == Severity.ERROR and f.category == "leakage" for f in res.findings)
    assert res.summary["leakage_detected"] is True
    assert res.summary["total_subject_overlap_pairs"] == 2
    assert res.summary["total_session_overlap_pairs"] == 1
    assert res.summary["total_block_overlap_pairs"] == 1

    report = AuditReport(splits=res).finalize()
    assert report.exit_code == ExitCode.LEAKAGE_DETECTED


def test_session_and_block_leakage_without_parent_ids() -> None:
    """Unscoped sessions/blocks still catch cross-split overlap when parents are omitted."""
    res_ses = audit_splits(["train", "test"], sessions=["ses-01", "ses-01"])
    assert res_ses.status == AuditStatus.FAIL
    assert res_ses.session_overlaps == {"train__test": ["ses-01"]}

    res_blk = audit_splits(["train", "test"], blocks=["run-07", "run-07"])
    assert res_blk.status == AuditStatus.FAIL
    assert res_blk.block_overlaps == {"train__test": ["run-07"]}

    res_subj_blk = audit_splits(
        ["train", "test"],
        subjects=["sub-01", "sub-01"],
        blocks=["run-02", "run-02"],
        require_subject_disjoint=False,
    )
    assert res_subj_blk.status == AuditStatus.FAIL
    assert res_subj_blk.block_overlaps == {"train__test": ["sub-01/run-02"]}


def test_relaxed_disjoint_flags_downgrade_to_warning() -> None:
    """require_*_disjoint=False downgrades overlap to WARNING (OK normal, LEAKAGE in strict)."""
    res = audit_splits(
        ["train", "test"],
        subjects=["sub-01", "sub-01"],
        sessions=["ses-01", "ses-01"],
        blocks=["run-01", "run-01"],
        require_subject_disjoint=False,
        require_session_disjoint=False,
        require_block_disjoint=False,
    )
    assert res.status == AuditStatus.WARN
    assert res.subject_overlaps == {"train__test": ["sub-01"]}
    assert res.session_overlaps == {"train__test": ["sub-01/ses-01"]}
    assert res.block_overlaps == {"train__test": ["sub-01/ses-01/run-01"]}
    assert res.summary["leakage_detected"] is False
    assert res.summary["any_overlap_detected"] is True
    assert all(f.severity == Severity.WARNING and f.category == "leakage" for f in res.findings)
    assert {f.code for f in res.findings} == {
        "SPLIT_SUBJECT_OVERLAP_ALLOWED",
        "SPLIT_SESSION_OVERLAP_ALLOWED",
        "SPLIT_BLOCK_OVERLAP_ALLOWED",
    }

    report = AuditReport(splits=res)
    assert report.resolve_exit_code(strict=False) == ExitCode.OK
    assert report.resolve_exit_code(strict=True) == ExitCode.LEAKAGE_DETECTED


def test_temporal_gap_unsorted_exact_count_and_boundary() -> None:
    """Unsorted timestamps detect exact temporal violations and respect exact boundary."""
    # Unsorted timestamps within a single recording
    splits = ["test", "train", "train", "test", "train"]
    timestamps = [10.0, 2.0, 0.0, 5.0, 20.0]

    # Exact cross-split gaps:
    # (0.0 tr, 5.0 te)=5.0, (2.0 tr, 5.0 te)=3.0, (0.0, 10.0)=10.0, (2.0, 10.0)=8.0,
    # (5.0 te, 20.0 tr)=15.0, (10.0 te, 20.0 tr)=10.0
    # Min gap = 3.0.
    # At min_temporal_gap=3.0 (exact boundary): 0 violations!
    res_clean = audit_splits(splits, timestamps=timestamps, min_temporal_gap=3.0)
    assert res_clean.status == AuditStatus.PASS
    assert res_clean.min_temporal_gap_observed == pytest.approx(3.0)
    assert res_clean.temporal_gap_violations == []
    assert res_clean.summary["total_temporal_gap_violations"] == 0

    # At min_temporal_gap=5.1: pairs (2.0, 5.0) [gap=3.0] and (0.0, 5.0) [gap=5.0] violate!
    res_leak = audit_splits(splits, timestamps=timestamps, min_temporal_gap=5.1)
    assert res_leak.status == AuditStatus.FAIL
    assert res_leak.min_temporal_gap_observed == pytest.approx(3.0)
    assert res_leak.summary["total_temporal_gap_violations"] == 2
    assert len(res_leak.temporal_gap_violations) == 2
    gaps = sorted(v["gap"] for v in res_leak.temporal_gap_violations)
    assert gaps == pytest.approx([3.0, 5.0])
    assert any(f.code == "SPLIT_TEMPORAL_GAP_VIOLATION" for f in res_leak.findings)

    # At min_temporal_gap=0.0 with identical timestamps: 0 violations, min_gap=0.0
    res_zero = audit_splits(["train", "test"], timestamps=[5.0, 5.0], min_temporal_gap=0.0)
    assert res_zero.status == AuditStatus.PASS
    assert res_zero.min_temporal_gap_observed == 0.0
    assert res_zero.temporal_gap_violations == []


def test_temporal_gap_explicit_group_keys_and_payload_truncation() -> None:
    """Explicit temporal_group_keys override defaults, and huge violations cap payload cleanly."""
    # Override subject grouping with a shared recording key
    res_override = audit_splits(
        ["train", "test"],
        subjects=["sub-01", "sub-02"],
        timestamps=[10.0, 11.0],
        min_temporal_gap=5.0,
        temporal_group_keys=["rec-shared", "rec-shared"],
    )
    assert res_override.status == AuditStatus.FAIL
    assert res_override.subject_overlaps == {}
    assert res_override.min_temporal_gap_observed == pytest.approx(1.0)
    assert res_override.summary["total_temporal_gap_violations"] == 1

    # Payload truncation with exact total violation count preserved:
    # 25 train and 25 test samples all at t=0.0 => 25 * 25 = 625 cross-split violations
    n_each = 25
    res_huge = audit_splits(
        ["train"] * n_each + ["test"] * n_each,
        timestamps=[0.0] * (2 * n_each),
        min_temporal_gap=1.0,
    )
    assert res_huge.status == AuditStatus.FAIL
    assert res_huge.min_temporal_gap_observed == 0.0
    assert res_huge.summary["total_temporal_gap_violations"] == n_each * n_each
    assert len(res_huge.temporal_gap_violations) == 100
    assert res_huge.summary["temporal_gap_violations_truncated"] is True


def test_min_temporal_gap_without_timestamps_emits_warning() -> None:
    """Specifying min_temporal_gap without timestamps emits a WARNING instead of crashing."""
    res = audit_splits(["train", "test"], min_temporal_gap=5.0)
    assert res.status == AuditStatus.WARN
    assert any(f.code == "SPLIT_TEMPORAL_GAP_SKIPPED" for f in res.findings)


def test_single_split_single_class_and_imbalance_diagnostics() -> None:
    """Single-split, single-class, and class imbalance diagnostics behave cleanly."""
    # Single split, balanced classes -> INFO finding, status PASS
    res_single = audit_splits(["train", "train", "train", "train"], labels=[0, 1, 0, 1])
    assert res_single.status == AuditStatus.PASS
    assert any(
        f.code == "SPLIT_SINGLE_PARTITION" and f.severity == Severity.INFO
        for f in res_single.findings
    )

    # Single-class test split + imbalanced train split (11:1 > 10.0)
    splits = ["train"] * 12 + ["val"] * 11 + ["test"] * 3
    labels = [0] * 11 + [1] * 1 + [0] * 10 + [1] * 1 + [0] * 3
    res_cls = audit_splits(splits, labels=labels, imbalance_ratio_threshold=10.0)
    assert res_cls.status == AuditStatus.WARN
    assert res_cls.single_class_splits == ["test"]
    # val has ratio 10/1 == 10.0 (not strictly > 10.0), train has 11/1 == 11.0 (> 10.0)
    assert len(res_cls.class_imbalance_warnings) == 1
    assert res_cls.class_imbalance_warnings[0]["split"] == "train"
    assert res_cls.class_imbalance_warnings[0]["imbalance_ratio"] == pytest.approx(11.0)
    codes = [f.code for f in res_cls.findings]
    assert "SPLIT_SINGLE_CLASS" in codes
    assert "SPLIT_CLASS_IMBALANCE" in codes


def test_audit_cv_splits_clean_and_planted_leakages() -> None:
    """audit_cv_splits detects CV index overlap, group overlaps, temporal gaps, and class issues."""
    # 1. Clean 3-fold subject-grouped CV (distinct subjects share 'ses-01')
    subjects = ["s1", "s1", "s2", "s2", "s3", "s3"]
    sessions = ["ses-01"] * 6
    blocks = ["run-01"] * 6
    timestamps = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    labels = [0, 1, 0, 1, 0, 1]
    clean_folds = [
        ([2, 3, 4, 5], [0, 1]),
        ([0, 1, 4, 5], [2, 3]),
        ([0, 1, 2, 3], [4, 5]),
    ]
    res_clean = audit_cv_splits(
        clean_folds,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        timestamps=timestamps,
        labels=labels,
        min_temporal_gap=5.0,
    )
    assert res_clean.status == AuditStatus.PASS
    assert res_clean.n_folds == 3
    assert res_clean.n_samples == 6
    assert len(res_clean.per_fold_summary) == 3
    assert all(not pf["leakage_detected"] for pf in res_clean.per_fold_summary)
    assert res_clean.summary["leakage_detected"] is False

    # 2. Planted CV index overlap in fold 1, subject/session/block + temporal overlap in fold 0
    leaky_folds = [
        ([0, 2, 3], [1, 4, 5]),  # s1 split across train(0) and val(1) with |1.0 - 0.0| = 1.0 < 5.0
        ([0, 1, 2, 3], [3, 4, 5]),  # direct index overlap on index 3 (s2)!
    ]
    res_leaky = audit_cv_splits(
        leaky_folds,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        timestamps=timestamps,
        labels=[0, 0, 0, 1, 1, 1],
        min_temporal_gap=5.0,
    )
    assert res_leaky.status == AuditStatus.FAIL
    assert res_leaky.n_folds == 2
    assert res_leaky.subject_overlaps == {
        "fold_0:train__val": ["s1"],
        "fold_1:train__val": ["s2"],
    }
    assert res_leaky.session_overlaps == {
        "fold_0:train__val": ["s1/ses-01"],
        "fold_1:train__val": ["s2/ses-01"],
    }
    assert res_leaky.block_overlaps == {
        "fold_0:train__val": ["s1/ses-01/run-01"],
        "fold_1:train__val": ["s2/ses-01/run-01"],
    }
    assert res_leaky.min_temporal_gap_observed == pytest.approx(0.0)
    assert res_leaky.summary["total_cv_index_overlap_folds"] == 1
    assert res_leaky.summary["total_cv_index_overlaps"] == 1
    assert res_leaky.per_fold_summary[0]["n_index_overlaps"] == 0
    assert res_leaky.per_fold_summary[1]["n_index_overlaps"] == 1
    assert any(f.code == "CV_INDEX_OVERLAP" for f in res_leaky.findings)
    assert any(f.code == "SPLIT_TEMPORAL_GAP_VIOLATION" for f in res_leaky.findings)
    assert "fold_1:val" in res_leaky.single_class_splits
    assert any(f.code == "SPLIT_SINGLE_CLASS" for f in res_leaky.findings)


def test_audit_cv_splits_single_class_imbalance_and_inferred_n() -> None:
    """CV folds infer n_samples without metadata and catch single-class / imbalanced folds."""
    # No metadata at all: infer n_samples = max_idx + 1
    res_bare = audit_cv_splits([([0, 1, 2], [3, 4])])
    assert res_bare.status == AuditStatus.PASS
    assert res_bare.n_samples == 5
    assert res_bare.n_folds == 1

    # Single-class val fold and imbalanced train fold
    labels = [0] * 12 + [1] * 1 + [0] * 3
    res_diag = audit_cv_splits(
        [(list(range(13)), [13, 14, 15])],
        labels=labels,
        imbalance_ratio_threshold=10.0,
    )
    assert res_diag.status == AuditStatus.WARN
    assert res_diag.single_class_splits == ["fold_0:val"]
    assert len(res_diag.class_imbalance_warnings) == 1
    assert res_diag.class_imbalance_warnings[0]["fold"] == 0
    assert res_diag.per_fold_summary[0]["single_class_partitions"] == ["fold_0:val"]
    assert res_diag.per_fold_summary[0]["n_class_imbalance_warnings"] == 1

    # min_temporal_gap without timestamps in CV emits warning
    res_skip = audit_cv_splits([([0, 1], [2, 3])], min_temporal_gap=2.0)
    assert res_skip.status == AuditStatus.WARN
    assert any(f.code == "SPLIT_TEMPORAL_GAP_SKIPPED" for f in res_skip.findings)


def test_splits_input_validation_errors() -> None:
    """All malformed inputs raise ValueError cleanly."""
    with pytest.raises(ValueError, match="empty"):
        audit_splits([])
    with pytest.raises(ValueError, match="1D"):
        audit_splits([["train", "test"]])
    with pytest.raises(ValueError, match="length"):
        audit_splits(["train", "test"], subjects=["s1"])
    with pytest.raises(ValueError, match="length"):
        audit_splits(["train", "test"], timestamps=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        audit_splits(["train", "test"], timestamps=[0.0, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        audit_splits(["train", "test"], timestamps=[0.0, float("inf")])
    with pytest.raises(ValueError, match="numeric"):
        audit_splits(["train", "test"], timestamps=[True, False])
    with pytest.raises(ValueError, match="non-negative"):
        audit_splits(["train", "test"], timestamps=[0.0, 1.0], min_temporal_gap=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        audit_splits(["train", "test"], min_temporal_gap=float("nan"))
    with pytest.raises(ValueError, match="bool"):
        audit_splits(["train", "test"], min_temporal_gap=True)
    with pytest.raises(ValueError, match="strictly positive"):
        audit_splits(["train", "test"], imbalance_ratio_threshold=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        audit_splits(["train", "test"], imbalance_ratio_threshold=-2.0)
    with pytest.raises(ValueError, match="NaN"):
        audit_splits(["train", "test"], labels=[0.0, float("nan")])
    with pytest.raises(ValueError, match="None"):
        audit_splits(np.array(["train", None], dtype=object))

    # CV validations
    with pytest.raises(ValueError, match="empty"):
        audit_cv_splits([])
    with pytest.raises(ValueError, match="empty"):
        audit_cv_splits([([], [0, 1])])
    with pytest.raises(ValueError, match="empty"):
        audit_cv_splits([([0, 1], [])])
    with pytest.raises(ValueError, match="integer"):
        audit_cv_splits([([0.0, 1.0], [2.0])])
    with pytest.raises(ValueError, match="integer"):
        audit_cv_splits([([True, False], [True])])
    with pytest.raises(ValueError, match="negative"):
        audit_cv_splits([([-1, 0], [1])])
    with pytest.raises(ValueError, match="out of bounds"):
        audit_cv_splits([([0, 1], [5])], n_samples=4)
    with pytest.raises(ValueError, match="out of bounds"):
        audit_cv_splits([([5, 1], [0])], n_samples=4)
    with pytest.raises(ValueError, match="1D"):
        audit_cv_splits([([[0, 1]], [2])])
    with pytest.raises(ValueError, match="positive integer"):
        audit_cv_splits([([0], [1])], n_samples=True)
    with pytest.raises(ValueError, match="length"):
        audit_cv_splits([([0, 1], [2])], n_samples=3, subjects=["s1", "s2"])
    with pytest.raises(ValueError, match="positive"):
        audit_cv_splits([([0], [1])], n_samples=0)
    with pytest.raises(ValueError, match="2-tuple"):
        audit_cv_splits([([0],)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty sequence"):
        audit_cv_splits("not-folds")  # type: ignore[arg-type]


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=35),
    min_gap=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_temporal_gap_matches_brute_force_oracle(n: int, min_gap: float, seed: int) -> None:
    """O(N log N + V) temporal-gap audit matches O(N^2) brute-force oracle identically."""
    rng = np.random.default_rng(seed)
    timestamps = rng.uniform(-20.0, 20.0, size=n)
    # Deliberately introduce occasional exact ties
    if n >= 4:
        timestamps[1] = timestamps[0]
    splits = rng.choice(["train", "val", "test"], size=n).tolist()
    groups = rng.choice(["g0", "g1", "g2"], size=n).tolist()

    oracle_min, oracle_count = _brute_force_temporal_oracle(
        timestamps.tolist(), splits, groups, min_gap
    )
    res = audit_splits(
        splits,
        timestamps=timestamps,
        temporal_group_keys=groups,
        min_temporal_gap=min_gap,
    )

    assert res.summary["total_temporal_gap_violations"] == oracle_count
    if oracle_min is None:
        assert res.min_temporal_gap_observed is None
    else:
        assert res.min_temporal_gap_observed == pytest.approx(oracle_min, abs=1e-12)


def test_splits_report_serialization_strict_finite_and_schema() -> None:
    """SplitAuditResult from both functions serializes cleanly under strict_finite=True."""
    res_flat = audit_splits(
        ["train", "train", "test", "test"],
        subjects=["s1", "s2", "s2", "s3"],
        sessions=["ses-01", "ses-01", "ses-01", "ses-01"],
        timestamps=[0.0, 1.0, 1.5, 10.0],
        labels=[0, 1, 0, 0],
        min_temporal_gap=2.0,
    )
    rep_flat = AuditReport(splits=res_flat).finalize()
    raw_flat = rep_flat.to_json(strict_finite=True)
    assert AuditReport.from_json(raw_flat) == rep_flat

    res_cv = audit_cv_splits(
        [([0, 1], [1, 2]), ([1, 2], [0, 3])],
        subjects=["s1", "s2", "s2", "s3"],
        timestamps=[0.0, 1.0, 2.0, 10.0],
        labels=[0, 1, 0, 1],
        min_temporal_gap=2.0,
    )
    rep_cv = AuditReport(splits=res_cv).finalize()
    raw_cv = rep_cv.to_json(strict_finite=True)
    assert AuditReport.from_json(raw_cv) == rep_cv

    # Verify required keys against JSON Schema
    schema = get_audit_report_json_schema()
    split_schema = schema["$defs"]["SplitAuditResult"]
    parsed: dict[str, Any] = json.loads(raw_cv)["splits"]
    assert set(parsed.keys()) == set(split_schema["required"])
