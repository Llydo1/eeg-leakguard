"""Comprehensive unit, planted-leakage, edge-case, and property tests for eeg_leakguard.overlap."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eeg_leakguard.overlap import (
    audit_guard_band_curve,
    audit_near_duplicates,
    audit_overlap,
    audit_window_overlap,
)
from eeg_leakguard.schema import (
    AuditReport,
    AuditStatus,
    ExitCode,
    Severity,
    get_audit_report_json_schema,
)
from eeg_leakguard.splits import audit_splits


def _brute_force_interval_oracle(
    starts: list[float],
    ends: list[float],
    splits: list[str],
    groups: list[str],
    guard_band: float,
    eval_split: str = "test",
) -> dict[str, Any]:
    """Independent O(N^2) oracle for window overlap, guard-band violations, and min signed gap."""
    n = len(starts)
    overlaps = 0
    guard_violations = 0
    max_ov = 0.0
    min_gap: float | None = None
    contaminated_eval: set[int] = set()

    for i in range(n):
        for j in range(i + 1, n):
            if groups[i] != groups[j] or splits[i] == splits[j]:
                continue
            d = max(starts[i], starts[j]) - min(ends[i], ends[j])
            if min_gap is None or d < min_gap:
                min_gap = d
            if d < 0.0:
                overlaps += 1
                max_ov = max(max_ov, -d)
                if splits[i] == eval_split:
                    contaminated_eval.add(i)
                if splits[j] == eval_split:
                    contaminated_eval.add(j)
            elif guard_band > 0.0 and d < guard_band:
                guard_violations += 1
                if splits[i] == eval_split:
                    contaminated_eval.add(i)
                if splits[j] == eval_split:
                    contaminated_eval.add(j)

    return {
        "overlaps": overlaps,
        "guard_violations": guard_violations,
        "max_overlap_duration": max_ov,
        "min_signed_gap": min_gap,
        "contaminated_eval": contaminated_eval,
    }


def test_clean_windows_within_split_overlap_and_cross_group_zero_false_positives() -> None:
    """Within-split overlaps and distinct-group overlapping times yield 0% false positives."""
    # Group rec-1: train has heavy 50% sliding-window overlap [0,4],[2,6],[4,8]; test is [15,19]
    # Group rec-2: test has [0,4] (same clock time as rec-1 train, but different recording!)
    starts = [0.0, 2.0, 4.0, 15.0, 0.0]
    ends = [4.0, 6.0, 8.0, 19.0, 4.0]
    splits = ["train", "train", "train", "test", "test"]
    groups = ["rec-1", "rec-1", "rec-1", "rec-1", "rec-2"]

    res = audit_window_overlap(starts, ends, splits, groups=groups, guard_band=5.0)
    assert res.status == AuditStatus.PASS
    assert res.n_windows == 5
    assert res.cross_split_interval_overlaps == 0
    assert res.guard_band_violations == 0
    assert res.max_overlap_duration == 0.0
    assert res.guard_band == pytest.approx(5.0)
    assert res.summary["min_signed_gap_observed"] == pytest.approx(7.0)
    assert res.summary["leakage_detected"] is False
    assert res.findings == []


def test_boundary_touching_windows_guard_band_zero_vs_positive() -> None:
    """Boundary-touching windows (d == 0) are clean at guard_band=0 and violate guard_band>0."""
    starts = [0.0, 4.0]
    ends = [4.0, 8.0]
    splits = ["train", "test"]

    res_zero = audit_window_overlap(starts, ends, splits, guard_band=0.0)
    assert res_zero.status == AuditStatus.PASS
    assert res_zero.cross_split_interval_overlaps == 0
    assert res_zero.guard_band_violations == 0
    assert res_zero.summary["min_signed_gap_observed"] == 0.0

    res_pos = audit_window_overlap(starts, ends, splits, guard_band=1.0)
    assert res_pos.status == AuditStatus.FAIL
    assert res_pos.cross_split_interval_overlaps == 0
    assert res_pos.guard_band_violations == 1
    assert res_pos.guard_band_violation_pairs[0]["gap"] == 0.0
    assert any(f.code == "WINDOW_GUARD_BAND_VIOLATION" for f in res_pos.findings)

    # Exact gap == guard_band is clean (strict inequality 0 <= d < guard_band)
    res_exact = audit_window_overlap([0.0, 5.0], [4.0, 9.0], ["train", "test"], guard_band=1.0)
    assert res_exact.status == AuditStatus.PASS
    assert res_exact.guard_band_violations == 0
    assert res_exact.summary["min_signed_gap_observed"] == pytest.approx(1.0)


def test_planted_interval_overlap_and_guard_band_no_double_counting() -> None:
    """Overlapping windows (d < 0) are NOT double-counted as guard-band violations."""
    # Unsorted intervals in one group:
    # idx 0: train [0, 10]
    # idx 1: test  [2, 5]   -> nested overlap with idx 0: d = -3.0, ov = 3.0, iou = 3/10 = 0.3
    # idx 2: test  [12, 16] -> non-overlapping with idx 0: d = +2.0 < guard_band=3.0 (guard violation)
    # idx 3: test  [20, 24] -> clean: d = +10.0 >= 3.0
    starts = [20.0, 2.0, 0.0, 12.0]
    ends = [24.0, 5.0, 10.0, 16.0]
    splits = ["test", "test", "train", "test"]

    res = audit_window_overlap(starts, ends, splits, guard_band=3.0, max_examples=10)
    assert res.status == AuditStatus.FAIL
    assert res.cross_split_interval_overlaps == 1
    assert res.guard_band_violations == 1
    assert res.summary["total_proximity_violations"] == 2
    assert res.max_overlap_duration == pytest.approx(3.0)
    assert res.summary["min_signed_gap_observed"] == pytest.approx(-3.0)

    ov = res.overlap_pairs[0]
    assert ov["overlap_duration"] == pytest.approx(3.0)
    assert ov["iou"] == pytest.approx(0.3)
    assert ov["signed_gap"] == pytest.approx(-3.0)

    gb = res.guard_band_violation_pairs[0]
    assert gb["gap"] == pytest.approx(2.0)

    codes = {f.code for f in res.findings}
    assert codes == {"WINDOW_INTERVAL_OVERLAP", "WINDOW_GUARD_BAND_VIOLATION"}


def test_window_overlap_single_split_and_max_examples_cap() -> None:
    """Single-split emits INFO (PASS); max_examples caps payload while keeping exact counts."""
    res_single = audit_window_overlap([0.0, 1.0], [3.0, 4.0], ["train", "train"])
    assert res_single.status == AuditStatus.PASS
    assert res_single.cross_split_interval_overlaps == 0
    assert any(
        f.code == "OVERLAP_SINGLE_PARTITION" and f.severity == Severity.INFO
        for f in res_single.findings
    )

    # 10 train and 10 test identical intervals [0, 5] => 100 overlapping pairs, cap examples at 5
    res_cap = audit_window_overlap(
        [0.0] * 20, [5.0] * 20, ["train"] * 10 + ["test"] * 10, max_examples=5
    )
    assert res_cap.cross_split_interval_overlaps == 100
    assert len(res_cap.overlap_pairs) == 5
    assert res_cap.summary["overlap_pairs_truncated"] is True


def test_near_duplicates_clean_exact_hash_no_double_count_and_minus_zero() -> None:
    """Exact hashes detect -0.0 == +0.0 without double-counting in near_duplicate_pairs."""
    # Orthogonal clean signals across splits, plus within-split exact duplicate (must NOT trigger)
    w_clean = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # train 0
            [1.0, 0.0, 0.0, 0.0],  # train 1 (within-split exact dup -> clean!)
            [0.0, 1.0, 0.0, 0.0],  # test 2
            [0.0, 0.0, 1.0, 0.0],  # test 3
        ],
        dtype=np.float64,
    )
    res_clean = audit_near_duplicates(w_clean, ["train", "train", "test", "test"])
    assert res_clean.status == AuditStatus.PASS
    assert res_clean.exact_duplicate_pairs == 0
    assert res_clean.near_duplicate_pairs == 0
    assert res_clean.max_cross_split_similarity == pytest.approx(0.0)

    # Cross-split exact duplicate differing only by -0.0 vs +0.0
    w_exact = np.array(
        [
            [1.5, -0.0, -2.25, 0.0],  # train
            [1.5, +0.0, -2.25, -0.0],  # test (same canonical bytes!)
            [0.0, 1.0, 0.0, 1.0],  # test (clean)
        ],
        dtype=np.float64,
    )
    res_exact = audit_near_duplicates(w_exact, ["train", "test", "test"], check_exact_hash=True)
    assert res_exact.status == AuditStatus.FAIL
    assert res_exact.exact_duplicate_pairs == 1
    assert res_exact.near_duplicate_pairs == 0  # Not double-counted!
    assert res_exact.max_cross_split_similarity == pytest.approx(1.0)
    assert len(res_exact.exact_duplicate_examples) == 1
    assert any(f.code == "WINDOW_EXACT_DUPLICATE" for f in res_exact.findings)
    assert not any(f.code == "WINDOW_NEAR_DUPLICATE" for f in res_exact.findings)

    # With check_exact_hash=False, the same pair is caught by near-duplicate similarity
    res_no_hash = audit_near_duplicates(w_exact, ["train", "test", "test"], check_exact_hash=False)
    assert res_no_hash.status == AuditStatus.FAIL
    assert res_no_hash.exact_duplicate_pairs == 0
    assert res_no_hash.near_duplicate_pairs == 1
    assert res_no_hash.max_cross_split_similarity == pytest.approx(1.0)
    assert any(f.code == "WINDOW_NEAR_DUPLICATE" for f in res_no_hash.findings)


def test_hash_quantization_decimals_and_3d_eeg_epochs() -> None:
    """hash_quantization_decimals catches tiny float jitter and handles 3D (N, C, T) epochs."""
    rng = np.random.default_rng(7)
    epoch = rng.normal(size=(4, 32))
    # Tiny perturbation 1e-7 plus negative near-zero rounding to -0.0
    epoch_jitter = epoch.copy()
    epoch_jitter[0, 0] += 1e-7
    epoch_jitter[0, 1] = -1e-9
    epoch[0, 1] = 0.0

    # Non-contiguous Fortran-ordered 3D array
    windows = np.asfortranarray(np.stack([epoch, epoch_jitter, rng.normal(size=(4, 32))], axis=0))
    splits = ["train", "test", "test"]

    res_quant = audit_near_duplicates(
        windows, splits, check_exact_hash=True, hash_quantization_decimals=5
    )
    assert res_quant.exact_duplicate_pairs == 1
    assert res_quant.near_duplicate_pairs == 0

    res_raw = audit_near_duplicates(
        windows, splits, check_exact_hash=True, hash_quantization_decimals=None
    )
    assert res_raw.exact_duplicate_pairs == 0
    assert res_raw.near_duplicate_pairs == 1
    assert res_raw.max_cross_split_similarity == pytest.approx(1.0, abs=1e-6)


def test_cosine_vs_pearson_scaled_shifted_and_microvolt_eeg() -> None:
    """Cosine catches scaled signals; Pearson catches affine (scaled + DC shifted) & microvolt signals."""
    t = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    base = 1e-6 * np.sin(t)  # Realistic microvolt-scale EEG signal
    scaled = 3.5 * base  # Cosine == 1.0, Pearson == 1.0
    affine = 2.0 * base + 50.0  # DC shifted: Cosine != 1.0, Pearson == 1.0
    inverted = -1.0 * base  # Opposite sign: Cosine == -1.0, Pearson == -1.0

    windows = np.vstack([base, scaled, affine, inverted])
    splits = ["train", "test", "test", "test"]

    res_cos = audit_near_duplicates(windows, splits, metric="cosine", threshold=0.99)
    assert res_cos.status == AuditStatus.FAIL
    assert res_cos.exact_duplicate_pairs == 0
    assert res_cos.near_duplicate_pairs == 1  # Only scaled matches cosine >= 0.99
    assert res_cos.near_duplicate_examples[0]["index_b"] == 1
    assert res_cos.max_cross_split_similarity == pytest.approx(1.0)

    res_pear = audit_near_duplicates(windows, splits, metric="pearson", threshold=0.99)
    assert res_pear.status == AuditStatus.FAIL
    assert res_pear.exact_duplicate_pairs == 0
    assert res_pear.near_duplicate_pairs == 2  # Both scaled AND affine match Pearson >= 0.99
    matched_b = {ex["index_b"] for ex in res_pear.near_duplicate_examples}
    assert matched_b == {1, 2}
    assert res_pear.max_cross_split_similarity == pytest.approx(1.0)


def test_zero_norm_and_constant_windows_warning_and_exact_hash() -> None:
    """Zero-norm/constant windows emit WARNING, avoid NaN, and remain checked by exact hash."""
    # Cosine: identical all-zero windows across splits -> exact hash catches them + zero-norm WARNING
    w_zero = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # train zero
            [0.0, 0.0, 0.0, 0.0],  # test zero (exact dup!)
            [1.0, 0.0, 0.0, 0.0],  # train valid
            [0.0, 1.0, 0.0, 0.0],  # test valid
        ],
        dtype=np.float64,
    )
    res_cos = audit_near_duplicates(w_zero, ["train", "test", "train", "test"], metric="cosine")
    assert res_cos.status == AuditStatus.FAIL
    assert res_cos.exact_duplicate_pairs == 1
    assert res_cos.near_duplicate_pairs == 0
    assert res_cos.max_cross_split_similarity == pytest.approx(0.0)
    assert res_cos.summary["n_excluded_degenerate_windows"] == 2
    assert any(
        f.code == "OVERLAP_ZERO_NORM_WINDOWS" and f.severity == Severity.WARNING
        for f in res_cos.findings
    )

    # Pearson: constant float rows (0.3 has non-zero mean roundoff in float64!) & 1D feature column
    w_const = np.full((2, 50), 0.3, dtype=np.float64)
    res_pear = audit_near_duplicates(w_const, ["train", "test"], metric="pearson", check_exact_hash=False)
    assert res_pear.status == AuditStatus.WARN
    assert res_pear.near_duplicate_pairs == 0
    assert res_pear.max_cross_split_similarity is None
    assert res_pear.summary["n_excluded_degenerate_windows"] == 2
    assert any(
        f.code == "OVERLAP_ZERO_VARIANCE_WINDOWS" and f.severity == Severity.WARNING
        for f in res_pear.findings
    )

    # Pearson on D=1 features -> all rows zero-variance, never crashes
    res_d1 = audit_near_duplicates(
        np.array([[1.0], [2.0]]), ["train", "test"], metric="pearson"
    )
    assert res_d1.status == AuditStatus.WARN
    assert res_d1.max_cross_split_similarity is None


def test_block_size_invariance() -> None:
    """Bounded-memory tiling produces identical counts and max similarity across block sizes."""
    rng = np.random.default_rng(123)
    base = rng.normal(size=(17, 12))
    # Plant 1 exact dup and 2 near-dups across splits
    base[10] = base[0]
    base[11] = base[1] + 1e-4 * rng.normal(size=12)
    base[15] = 2.0 * base[3]
    splits = ["train"] * 9 + ["val"] * 4 + ["test"] * 4

    ref = audit_near_duplicates(base, splits, metric="cosine", threshold=0.99, block_size=1024)
    assert ref.exact_duplicate_pairs == 1
    assert ref.near_duplicate_pairs == 2

    for bs in (1, 2, 3, 5, 16):
        res = audit_near_duplicates(base, splits, metric="cosine", threshold=0.99, block_size=bs)
        assert res.exact_duplicate_pairs == ref.exact_duplicate_pairs
        assert res.near_duplicate_pairs == ref.near_duplicate_pairs
        assert res.max_cross_split_similarity == pytest.approx(ref.max_cross_split_similarity)

    # Exact & near duplicate example truncation preserves exact total counts
    # 3 train, 3 val, 3 test identical windows => C(9,2) - 3*C(3,2) = 36 - 9 = 27 cross-split exact pairs
    w_exact_many = np.ones((9, 4), dtype=np.float64)
    sp_many = ["train"] * 3 + ["val"] * 3 + ["test"] * 3
    res_ex_cap = audit_near_duplicates(w_exact_many, sp_many, max_examples=2)
    assert res_ex_cap.exact_duplicate_pairs == 27
    assert len(res_ex_cap.exact_duplicate_examples) == 2
    assert res_ex_cap.summary["exact_duplicate_examples_truncated"] is True

    # Near duplicate truncation with check_exact_hash=False
    res_nd_cap = audit_near_duplicates(w_exact_many, sp_many, check_exact_hash=False, max_examples=2)
    assert res_nd_cap.near_duplicate_pairs == 27
    assert len(res_nd_cap.near_duplicate_examples) == 2
    assert res_nd_cap.summary["near_duplicate_examples_truncated"] is True


def test_audit_overlap_unified_modes() -> None:
    """audit_overlap supports interval-only, windows-only, and combined merging cleanly."""
    splits = ["train", "test", "test"]
    starts = [0.0, 2.0, 20.0]
    ends = [4.0, 6.0, 24.0]
    windows = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 2.0]])

    # Interval only
    r_int = audit_overlap(splits, starts=starts, ends=ends, guard_band=1.0)
    assert r_int.cross_split_interval_overlaps == 1
    assert r_int.near_duplicate_metric is None

    # Windows only
    r_win = audit_overlap(splits, windows=windows, metric="cosine")
    assert r_win.exact_duplicate_pairs == 1
    assert r_win.guard_band is None

    # Combined: both interval overlap (idx 0 & 1) and exact duplicate (idx 0 & 2) merged
    r_both = audit_overlap(splits, starts=starts, ends=ends, guard_band=1.0, windows=windows)
    assert r_both.status == AuditStatus.FAIL
    assert r_both.cross_split_interval_overlaps == 1
    assert r_both.exact_duplicate_pairs == 1
    codes = {f.code for f in r_both.findings}
    assert {"WINDOW_INTERVAL_OVERLAP", "WINDOW_EXACT_DUPLICATE"}.issubset(codes)

    # Single-split combined mode deduplicates OVERLAP_SINGLE_PARTITION
    r_single = audit_overlap(
        ["train", "train"],
        starts=[0.0, 1.0],
        ends=[2.0, 3.0],
        windows=np.array([[1.0, 0.0], [0.0, 1.0]]),
    )
    single_findings = [f for f in r_single.findings if f.code == "OVERLAP_SINGLE_PARTITION"]
    assert len(single_findings) == 1


def test_audit_guard_band_curve_accuracy_drop_and_edge_cases() -> None:
    """Increasing guard_band drops contaminated near-boundary test windows and reveals true accuracy."""
    # Train window: [0, 4]
    # Test windows:
    #   idx 1: [3, 7]   (d = -1.0 overlap, predicted CORRECT due to leakage)
    #   idx 2: [5, 9]   (d = +1.0 close,   predicted CORRECT due to autocorrelation)
    #   idx 3: [10, 14] (d = +6.0 far,     predicted CORRECT)
    #   idx 4: [14, 18] (d = +10.0 far,    predicted WRONG)
    starts = [0.0, 3.0, 5.0, 10.0, 14.0]
    ends = [4.0, 7.0, 9.0, 14.0, 18.0]
    splits = ["train", "test", "test", "test", "test"]
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 1, 0, 0]  # test correctness: [T, T, T, F]

    guard_bands = [0.0, 2.0, 8.0, 20.0]
    curve = audit_guard_band_curve(
        starts, ends, splits, guard_bands, eval_split="test", y_true=y_true, y_pred=y_pred
    )
    assert len(curve) == 4

    # gb=0.0: only idx 1 (d=-1.0 < 0) affected -> surviving [idx 2,3,4] -> 2/3 correct
    assert curve[0]["guard_band"] == 0.0
    assert curve[0]["n_violating_pairs"] == 1
    assert curve[0]["n_affected_eval_windows"] == 1
    assert curve[0]["fraction_affected_eval_windows"] == pytest.approx(0.25)
    assert curve[0]["n_surviving_eval_windows"] == 3
    assert curve[0]["surviving_accuracy"] == pytest.approx(2.0 / 3.0)

    # gb=2.0: idx 1 & 2 affected -> surviving [idx 3,4] -> 1/2 = 0.50 correct (accuracy drops!)
    assert curve[1]["n_violating_pairs"] == 2
    assert curve[1]["n_affected_eval_windows"] == 2
    assert curve[1]["fraction_affected_eval_windows"] == pytest.approx(0.5)
    assert curve[1]["n_surviving_eval_windows"] == 2
    assert curve[1]["surviving_accuracy"] == pytest.approx(0.5)

    # gb=8.0: idx 1, 2, 3 affected -> surviving [idx 4] -> 0/1 = 0.0
    assert curve[2]["n_affected_eval_windows"] == 3
    assert curve[2]["n_surviving_eval_windows"] == 1
    assert curve[2]["surviving_accuracy"] == pytest.approx(0.0)

    # gb=20.0: all 4 test windows contaminated -> surviving_accuracy is None (never NaN)
    assert curve[3]["n_affected_eval_windows"] == 4
    assert curve[3]["fraction_affected_eval_windows"] == pytest.approx(1.0)
    assert curve[3]["n_surviving_eval_windows"] == 0
    assert curve[3]["surviving_accuracy"] is None

    # Without y_true/y_pred, surviving_accuracy is None
    curve_no_y = audit_guard_band_curve(starts, ends, splits, [0.0, 2.0])
    assert all(pt["surviving_accuracy"] is None for pt in curve_no_y)

    # Missing eval_split -> 0 eval windows, fraction & accuracy are None
    curve_missing = audit_guard_band_curve(starts, ends, splits, [0.0], eval_split="val")
    assert curve_missing[0]["n_affected_eval_windows"] == 0
    assert curve_missing[0]["n_surviving_eval_windows"] == 0
    assert curve_missing[0]["fraction_affected_eval_windows"] is None
    assert curve_missing[0]["surviving_accuracy"] is None


def test_overlap_input_validation_errors() -> None:
    """All invalid inputs across overlap functions raise ValueError."""
    # audit_window_overlap validations
    with pytest.raises(ValueError, match="empty"):
        audit_window_overlap([], [], [])
    with pytest.raises(ValueError, match="1D"):
        audit_window_overlap([[0.0]], [[1.0]], ["train"])
    with pytest.raises(ValueError, match="length"):
        audit_window_overlap([0.0, 1.0], [2.0], ["train", "test"])
    with pytest.raises(ValueError, match="finite"):
        audit_window_overlap([0.0, float("nan")], [1.0, 2.0], ["train", "test"])
    with pytest.raises(ValueError, match="finite"):
        audit_window_overlap([0.0, 1.0], [1.0, float("inf")], ["train", "test"])
    with pytest.raises(ValueError, match="ends\\[i\\] > starts\\[i\\]"):
        audit_window_overlap([0.0, 2.0], [1.0, 2.0], ["train", "test"])
    with pytest.raises(ValueError, match="ends\\[i\\] > starts\\[i\\]"):
        audit_window_overlap([0.0, 5.0], [1.0, 3.0], ["train", "test"])
    with pytest.raises(ValueError, match="non-negative"):
        audit_window_overlap([0.0, 2.0], [1.0, 3.0], ["train", "test"], guard_band=-0.5)
    with pytest.raises(ValueError, match="bool"):
        audit_window_overlap([0.0, 2.0], [1.0, 3.0], ["train", "test"], guard_band=True)
    with pytest.raises(ValueError, match=">= 0"):
        audit_window_overlap([0.0, 2.0], [1.0, 3.0], ["train", "test"], max_examples=-1)

    # audit_near_duplicates validations
    with pytest.raises(ValueError, match="metric"):
        audit_near_duplicates(np.ones((2, 3)), ["train", "test"], metric="euclidean")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threshold"):
        audit_near_duplicates(np.ones((2, 3)), ["train", "test"], threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        audit_near_duplicates(np.ones((2, 3)), ["train", "test"], threshold=float("nan"))
    with pytest.raises(ValueError, match="block_size"):
        audit_near_duplicates(np.ones((2, 3)), ["train", "test"], block_size=0)
    with pytest.raises(ValueError, match="2 dimensions"):
        audit_near_duplicates(np.ones(4), ["train", "test", "train", "test"])
    with pytest.raises(ValueError, match="non-empty"):
        audit_near_duplicates(np.empty((2, 0)), ["train", "test"])
    with pytest.raises(ValueError, match="finite"):
        audit_near_duplicates(np.array([[1.0, np.nan], [1.0, 2.0]]), ["train", "test"])
    with pytest.raises(ValueError, match="length"):
        audit_near_duplicates(np.ones((3, 2)), ["train", "test"])
    with pytest.raises(ValueError, match="hash_quantization_decimals"):
        audit_near_duplicates(
            np.ones((2, 3)), ["train", "test"], hash_quantization_decimals=True
        )
    with pytest.raises(ValueError, match="real numeric"):
        audit_near_duplicates(np.array([["a", "b"], ["c", "d"]]), ["train", "test"])

    # audit_overlap validations
    with pytest.raises(ValueError, match="At least one"):
        audit_overlap(["train", "test"])
    with pytest.raises(ValueError, match="together"):
        audit_overlap(["train", "test"], starts=[0.0, 1.0])
    with pytest.raises(ValueError, match="together"):
        audit_overlap(["train", "test"], ends=[1.0, 2.0])

    # audit_guard_band_curve validations
    with pytest.raises(ValueError, match="empty"):
        audit_guard_band_curve([0.0, 2.0], [1.0, 3.0], ["train", "test"], [])
    with pytest.raises(ValueError, match="non-negative"):
        audit_guard_band_curve([0.0, 2.0], [1.0, 3.0], ["train", "test"], [0.0, -1.0])
    with pytest.raises(ValueError, match="together"):
        audit_guard_band_curve([0.0, 2.0], [1.0, 3.0], ["train", "test"], [0.0], y_true=[0, 1])


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=35),
    guard_band=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_window_overlap_and_curve_match_brute_force_oracle(
    n: int, guard_band: float, seed: int
) -> None:
    """Sweep-line interval overlap & guard-band curve match O(N^2) brute-force oracle identically."""
    rng = np.random.default_rng(seed)
    starts = rng.uniform(-15.0, 15.0, size=n)
    durations = rng.uniform(0.1, 8.0, size=n)
    ends = starts + durations
    # Deliberately introduce occasional exact boundary touching & tied starts
    if n >= 3:
        starts[1] = ends[0]
        ends[1] = starts[1] + 1.5
        starts[2] = starts[0]
        ends[2] = starts[2] + 0.5
    splits = rng.choice(["train", "val", "test"], size=n).tolist()
    groups = rng.choice(["g0", "g1"], size=n).tolist()

    oracle = _brute_force_interval_oracle(
        starts.tolist(), ends.tolist(), splits, groups, guard_band, eval_split="test"
    )
    res = audit_window_overlap(starts, ends, splits, groups=groups, guard_band=guard_band)

    assert res.cross_split_interval_overlaps == oracle["overlaps"]
    assert res.guard_band_violations == oracle["guard_violations"]
    assert res.max_overlap_duration == pytest.approx(oracle["max_overlap_duration"], abs=1e-12)
    if oracle["min_signed_gap"] is None:
        assert res.summary["min_signed_gap_observed"] is None
    else:
        assert res.summary["min_signed_gap_observed"] == pytest.approx(
            oracle["min_signed_gap"], abs=1e-12
        )

    # Guard-band curve consistency & monotonicity
    gbs = sorted([0.0, guard_band, guard_band + 3.0])
    curve = audit_guard_band_curve(starts, ends, splits, gbs, groups=groups, eval_split="test")
    # Point matching guard_band must match oracle exactly
    mid = curve[1]
    assert mid["n_violating_pairs"] == oracle["overlaps"] + oracle["guard_violations"]
    assert mid["n_affected_eval_windows"] == len(oracle["contaminated_eval"])
    # Monotonicity across non-decreasing guard bands
    assert curve[0]["n_violating_pairs"] <= curve[1]["n_violating_pairs"] <= curve[2]["n_violating_pairs"]
    assert (
        curve[0]["n_affected_eval_windows"]
        <= curve[1]["n_affected_eval_windows"]
        <= curve[2]["n_affected_eval_windows"]
    )


def test_combined_splits_and_overlap_audit_report_strict_json_roundtrip() -> None:
    """AuditReport(splits=..., overlap=...).to_json(strict_finite=True) round-trips and matches schema."""
    splits_arr = ["train", "train", "test", "test"]
    split_res = audit_splits(
        splits_arr,
        subjects=["sub-01", "sub-02", "sub-02", "sub-03"],
        sessions=["ses-01", "ses-01", "ses-01", "ses-01"],
        timestamps=[0.0, 2.0, 3.0, 20.0],
        labels=[0, 1, 0, 1],
        min_temporal_gap=5.0,
    )
    overlap_res = audit_overlap(
        splits_arr,
        starts=[0.0, 2.0, 3.0, 20.0],
        ends=[4.0, 6.0, 7.0, 24.0],
        groups=["g1", "g1", "g1", "g1"],
        guard_band=2.0,
        windows=np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    )
    overlap_res.guard_band_curve = audit_guard_band_curve(
        [0.0, 2.0, 3.0, 20.0],
        [4.0, 6.0, 7.0, 24.0],
        splits_arr,
        [0.0, 2.0, 5.0],
        groups=["g1", "g1", "g1", "g1"],
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 0],
    )

    report = AuditReport(splits=split_res, overlap=overlap_res).finalize()
    assert report.status == AuditStatus.FAIL
    assert report.exit_code == ExitCode.LEAKAGE_DETECTED

    raw = report.to_json(strict_finite=True)
    assert "NaN" not in raw
    assert "Infinity" not in raw
    assert AuditReport.from_json(raw) == report

    # Confirm exact top-level and OverlapAuditResult keys match JSON Schema
    schema = get_audit_report_json_schema()
    parsed = json.loads(raw)
    assert set(parsed["overlap"].keys()) == set(schema["$defs"]["OverlapAuditResult"]["required"])
    assert set(parsed["splits"].keys()) == set(schema["$defs"]["SplitAuditResult"]["required"])
