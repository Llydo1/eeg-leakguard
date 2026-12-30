"""Reproducible synthetic EEG audit benchmark demo for ``eeg-leakguard``.

Demonstrates all four core audit failure modes and their mitigations using ONLY
``numpy``, ``scipy``, and ``eeg_leakguard`` (zero required ``sklearn``, ``mne``,
or ``torch`` dependencies):

1. Naive random split of 50%-overlapping 4 s sliding windows vs clean
   subject-grouped split (``ExitCode.LEAKAGE_DETECTED = 2`` vs ``ExitCode.OK = 0``).
2. Guard-band sensitivity curve across ``[0, 2, 5, 10, 20, 30]`` seconds via
   :func:`eeg_leakguard.audit_guard_band_curve`.
3. Dominant-subject calibration masking (2 well-calibrated subjects contributing
   ~70% of test epochs vs 10 poorly calibrated minority subjects) plus strictly
   validation-only :class:`eeg_leakguard.TemperatureScaler`.
4. High-dimensional (``p > n``) train-only OOD detection comparing
   :class:`eeg_leakguard.MSPScorer`, Ledoit-Wolf
   :class:`eeg_leakguard.MahalanobisScorer`, and :class:`eeg_leakguard.KNNScorer`
   (``l2`` and ``cosine``).

The default mode runs strictly on deterministic synthetic EEG data tagged as
``SYNTHETIC_EEG_BENCHMARK_DEMO``. Optionally, pass ``--bids-metadata <path>``
to audit a BIDS-derived CSV/TSV metadata table (e.g., from OpenNeuro
``ds003969`` or ``ds004504``) containing ``split``, ``subject``, ``session``,
``block``, ``start``, ``end``, and optional ``label`` columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

import eeg_leakguard as lg

DATA_SOURCE_SYNTHETIC = "SYNTHETIC_EEG_BENCHMARK_DEMO"
DEFAULT_GUARD_BANDS = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)


def _generate_colored_eeg_recording(
    rng: np.random.Generator,
    *,
    n_channels: int,
    n_samples: int,
    sfreq: float,
    subject_phase_offset: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic multi-channel 1/f + alpha/beta EEG recording.

    Returns
    -------
    signal : np.ndarray
        Array of shape ``(n_channels, n_samples)`` containing 1/f background
        activity plus rhythmic alpha (10 Hz) and beta (18 Hz) bursts.
    labels : np.ndarray
        Binary state label at each sample (0 = resting alpha-dominant,
        1 = task beta-dominant), alternating in 20 s contiguous blocks.
    """
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    block_len = int(20.0 * sfreq)
    labels = ((np.arange(n_samples) // block_len) % 2).astype(np.int64)

    # Generate 1/f pink-ish background noise via FFT amplitude scaling.
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    amp = np.where(freqs > 0.0, 1.0 / np.sqrt(np.maximum(freqs, 0.5)), 0.0)
    white = rng.standard_normal((n_channels, n_samples))
    pink_spec = np.fft.rfft(white, axis=1) * amp[None, :]
    signal = np.fft.irfft(pink_spec, n=n_samples, axis=1)
    signal /= np.maximum(np.std(signal, axis=1, keepdims=True), 1e-6)

    # Add class-modulated alpha (10 Hz) and beta (18 Hz) rhythms with channel weights.
    ch_weights = np.linspace(0.7, 1.3, n_channels)[:, None]
    alpha_env = np.where(labels == 0, 1.3, 0.35)[None, :]
    beta_env = np.where(labels == 1, 1.25, 0.35)[None, :]
    alpha = alpha_env * ch_weights * np.sin(2.0 * np.pi * 10.0 * t[None, :] + subject_phase_offset)
    beta = beta_env * ch_weights * np.sin(
        2.0 * np.pi * 18.0 * t[None, :] + 1.7 * subject_phase_offset
    )
    signal = 0.65 * signal + alpha + beta
    return signal.astype(np.float64), labels


def _extract_sliding_windows(
    rng: np.random.Generator,
    *,
    n_subjects: int = 12,
    n_channels: int = 8,
    sfreq: float = 32.0,
    recording_sec: float = 80.0,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
) -> dict[str, np.ndarray]:
    """Create 12-subject 50%-overlapping sliding windows and spectral features."""
    n_samples = int(recording_sec * sfreq)
    win_samples = int(window_sec * sfreq)
    stride_samples = int(stride_sec * sfreq)

    windows_list: list[np.ndarray] = []
    features_list: list[np.ndarray] = []
    starts_list: list[float] = []
    ends_list: list[float] = []
    timestamps_list: list[float] = []
    subjects_list: list[str] = []
    sessions_list: list[str] = []
    blocks_list: list[str] = []
    groups_list: list[str] = []
    labels_list: list[int] = []

    for s_idx in range(n_subjects):
        subj = f"sub-{s_idx + 1:02d}"
        ses = "ses-01"
        blk = "run-01"
        grp = f"{subj}_{ses}_{blk}"
        phase = float(s_idx) * 0.43 + float(rng.uniform(-0.1, 0.1))
        sig, sample_labels = _generate_colored_eeg_recording(
            rng,
            n_channels=n_channels,
            n_samples=n_samples,
            sfreq=sfreq,
            subject_phase_offset=phase,
        )

        # Extract compact channel-averaged spectral summary per window for hashing/similarity.
        for start_idx in range(0, n_samples - win_samples + 1, stride_samples):
            end_idx = start_idx + win_samples
            w = sig[:, start_idx:end_idx]
            y_win = int(np.round(np.mean(sample_labels[start_idx:end_idx])))
            # Keep compact waveform vector (2 channels x 16 subsampled pts) for fast demo audits.
            compact_w = w[:2, ::8].ravel()
            spec = np.abs(np.fft.rfft(w, axis=1))
            alpha_p = np.mean(spec[:, 8:13], axis=1)
            beta_p = np.mean(spec[:, 15:22], axis=1)
            windows_list.append(compact_w)
            features_list.append(np.concatenate([alpha_p, beta_p]))
            starts_list.append(start_idx / sfreq)
            ends_list.append(end_idx / sfreq)
            timestamps_list.append(start_idx / sfreq)
            subjects_list.append(subj)
            sessions_list.append(ses)
            blocks_list.append(blk)
            groups_list.append(grp)
            labels_list.append(y_win)

    return {
        "windows": np.asarray(windows_list, dtype=np.float64),
        "features": np.asarray(features_list, dtype=np.float64),
        "starts": np.asarray(starts_list, dtype=np.float64),
        "ends": np.asarray(ends_list, dtype=np.float64),
        "timestamps": np.asarray(timestamps_list, dtype=np.float64),
        "subjects": np.asarray(subjects_list, dtype=object),
        "sessions": np.asarray(sessions_list, dtype=object),
        "blocks": np.asarray(blocks_list, dtype=object),
        "groups": np.asarray(groups_list, dtype=object),
        "labels": np.asarray(labels_list, dtype=np.int64),
    }


def _make_splits(
    rng: np.random.Generator,
    subjects: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return naive random epoch split and clean subject-grouped split."""
    n = len(subjects)
    perm = rng.permutation(n)
    naive = np.empty(n, dtype=object)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    naive[perm[:n_train]] = "train"
    naive[perm[n_train : n_train + n_val]] = "val"
    naive[perm[n_train + n_val :]] = "test"

    unique_subjs = sorted(set(str(s) for s in subjects))
    train_subjs = set(unique_subjs[:8])
    val_subjs = set(unique_subjs[8:10])
    clean = np.empty(n, dtype=object)
    for i, s in enumerate(subjects):
        s_str = str(s)
        if s_str in train_subjs:
            clean[i] = "train"
        elif s_str in val_subjs:
            clean[i] = "val"
        else:
            clean[i] = "test"
    return naive, clean


def _simulate_calibration_cohort(
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Simulate dominant well-calibrated subjects masking poorly calibrated minority subjects.

    Two dominant subjects contribute 280 epochs each (560 / 800 = 70%), while
    ten minority subjects contribute 24 epochs each (240 / 800 = 30%).
    """
    n_classes = 3

    def _sample_group(
        n_rows: int, *, logit_scale: float, correct_bias: float
    ) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n_rows, dtype=np.int64)
        logits = rng.normal(0.0, 0.75, size=(n_rows, n_classes))
        # Assign signal to true class; tune accuracy via correct_bias.
        logits[np.arange(n_rows), y] += correct_bias
        logits *= logit_scale
        return logits.astype(np.float64), y

    # Dominant subjects: reasonably well calibrated (moderate logit scale).
    test_logits_parts: list[np.ndarray] = []
    test_y_parts: list[np.ndarray] = []
    test_subj_parts: list[np.ndarray] = []

    for i in range(2):
        lgts, y = _sample_group(280, logit_scale=1.15, correct_bias=1.45)
        test_logits_parts.append(lgts)
        test_y_parts.append(y)
        test_subj_parts.append(np.full(280, f"sub-dom-{i + 1:02d}", dtype=object))

    # Minority subjects: strongly overconfident with lower accuracy.
    for i in range(10):
        lgts, y = _sample_group(24, logit_scale=4.2, correct_bias=0.35)
        test_logits_parts.append(lgts)
        test_y_parts.append(y)
        test_subj_parts.append(np.full(24, f"sub-min-{i + 1:02d}", dtype=object))

    # Validation split mirrors the cohort mixture for strictly val-only temperature scaling.
    val_dom_l, val_dom_y = _sample_group(120, logit_scale=1.15, correct_bias=1.45)
    val_min_l, val_min_y = _sample_group(160, logit_scale=4.2, correct_bias=0.35)

    return {
        "val_logits": np.vstack([val_dom_l, val_min_l]),
        "val_y_true": np.concatenate([val_dom_y, val_min_y]),
        "test_logits": np.vstack(test_logits_parts),
        "test_y_true": np.concatenate(test_y_parts),
        "test_subjects": np.concatenate(test_subj_parts),
    }


def _simulate_high_dim_ood(
    rng: np.random.Generator,
    *,
    n_train: int = 120,
    n_id_test: int = 120,
    n_ood_test: int = 120,
    n_features: int = 192,
) -> dict[str, np.ndarray]:
    """Simulate a p > n biosignal embedding space (p=192, n_train=120).

    ID classes live along a low-rank correlated manifold; OOD samples simulate
    electrode-pop / movement-artifact shifts along orthogonal high-frequency
    directions that preserve moderate softmax confidence while inflating
    Mahalanobis and kNN distances.
    """
    rank = 16
    basis, _ = np.linalg.qr(rng.standard_normal((n_features, rank + 4)))
    id_basis = basis[:, :rank]
    ood_dirs = basis[:, rank : rank + 4]

    class_shift = np.zeros((2, n_features), dtype=np.float64)
    class_shift[0] = id_basis[:, 0] * 1.4
    class_shift[1] = -id_basis[:, 0] * 1.4

    def _sample_id(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n, dtype=np.int64) % 2
        z = rng.standard_normal((n, rank)) * np.linspace(1.3, 0.4, rank)[None, :]
        noise = rng.standard_normal((n, n_features)) * 0.25
        X = z @ id_basis.T + class_shift[y] + noise
        return X.astype(np.float64), y

    X_train, y_train = _sample_id(n_train)
    X_id_test, y_id_test = _sample_id(n_id_test)

    # OOD artifact samples: shifted in orthogonal directions + boosted ID axis variance.
    y_ood_latent = rng.integers(0, 2, size=n_ood_test)
    z_ood = rng.standard_normal((n_ood_test, rank)) * np.linspace(1.3, 0.4, rank)[None, :]
    artifact = rng.normal(loc=1.15, scale=0.35, size=(n_ood_test, 4)) @ ood_dirs.T
    X_ood_test = (
        z_ood @ id_basis.T
        + class_shift[y_ood_latent]
        + artifact
        + rng.standard_normal((n_ood_test, n_features)) * 0.25
    ).astype(np.float64)

    # Train-only ridge linear classifier to produce honest logits for MSPScorer.
    Y_oh = np.eye(2, dtype=np.float64)[y_train]
    reg = 10.0 * np.eye(n_features, dtype=np.float64)
    W = np.linalg.solve(X_train.T @ X_train + reg, X_train.T @ (Y_oh - 0.5))
    scale = 2.8
    id_logits = scale * (X_id_test @ W)
    ood_logits = scale * (X_ood_test @ W)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_id_test": X_id_test,
        "y_id_test": y_id_test,
        "X_ood_test": X_ood_test,
        "id_logits": id_logits.astype(np.float64),
        "ood_logits": ood_logits.astype(np.float64),
    }


def _audit_bids_metadata(path: Path, *, guard_band: float, min_temporal_gap: float) -> lg.AuditReport:
    """Audit a BIDS-derived CSV/TSV metadata table (e.g., from ds003969 / ds004504)."""
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"Metadata file contains no rows: {path.name}")

    splits = [r["split"] for r in rows]
    subjects = [r["subject"] for r in rows] if "subject" in rows[0] else None
    sessions = [r["session"] for r in rows] if "session" in rows[0] else None
    blocks = [r["block"] for r in rows] if "block" in rows[0] else None
    labels = [r["label"] for r in rows] if "label" in rows[0] else None
    starts = [float(r["start"]) for r in rows] if "start" in rows[0] else None
    ends = [float(r["end"]) for r in rows] if "end" in rows[0] else None
    timestamps = starts

    split_res = lg.audit_splits(
        splits=splits,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        timestamps=timestamps,
        labels=labels,
        min_temporal_gap=min_temporal_gap,
    )
    overlap_res = None
    if starts is not None and ends is not None:
        groups = [
            f"{r.get('subject', '')}_{r.get('session', '')}_{r.get('block', '')}" for r in rows
        ]
        overlap_res = lg.audit_overlap(
            splits=splits,
            starts=starts,
            ends=ends,
            groups=groups,
            guard_band=guard_band,
            max_examples=5,
        )

    return lg.AuditReport(
        input_fingerprints=[lg.fingerprint_file(path, name="bids_metadata")],
        config={
            "data_source": "USER_BIDS_METADATA",
            "filename": path.name,
            "guard_band": guard_band,
            "min_temporal_gap": min_temporal_gap,
        },
        splits=split_res,
        overlap=overlap_res,
    ).finalize()


def run_demo(*, seed: int = 42, guard_bands: tuple[float, ...] = DEFAULT_GUARD_BANDS) -> lg.AuditReport:
    """Run the full deterministic synthetic EEG benchmark and return an AuditReport."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Synthetic 12-subject EEG sliding-window dataset & naive vs clean splits.
    data = _extract_sliding_windows(rng)
    naive_splits, clean_splits = _make_splits(rng, data["subjects"])

    naive_split_res = lg.audit_splits(
        splits=naive_splits,
        subjects=data["subjects"],
        sessions=data["sessions"],
        blocks=data["blocks"],
        timestamps=data["timestamps"],
        labels=data["labels"],
        min_temporal_gap=5.0,
    )
    naive_overlap_res = lg.audit_overlap(
        splits=naive_splits,
        starts=data["starts"],
        ends=data["ends"],
        groups=data["groups"],
        guard_band=2.0,
        windows=data["windows"],
        metric="cosine",
        threshold=0.99,
        max_examples=5,
    )

    # 2. Guard-band sensitivity curve on a contiguous within-subject temporal split
    #    (first 60% train, last 40% test per recording) so surviving test windows
    #    decay smoothly as guard band increases from 0 s to 30 s.
    temporal_splits = np.where(data["starts"] < 44.0, "train", "test").astype(object)
    y_true = data["labels"]
    y_pred = y_true.copy()
    flip_mask = rng.random(len(y_true)) < 0.12
    y_pred[flip_mask] = 1 - y_pred[flip_mask]
    curve = lg.audit_guard_band_curve(
        starts=data["starts"],
        ends=data["ends"],
        splits=temporal_splits,
        guard_bands=list(guard_bands),
        groups=data["groups"],
        eval_split="test",
        y_true=y_true,
        y_pred=y_pred,
    )
    naive_overlap_res.guard_band_curve = curve

    clean_split_res = lg.audit_splits(
        splits=clean_splits,
        subjects=data["subjects"],
        sessions=data["sessions"],
        blocks=data["blocks"],
        timestamps=data["timestamps"],
        labels=data["labels"],
        min_temporal_gap=5.0,
    )
    clean_overlap_res = lg.audit_overlap(
        splits=clean_splits,
        starts=data["starts"],
        ends=data["ends"],
        groups=data["groups"],
        guard_band=2.0,
        windows=data["windows"],
        metric="cosine",
        threshold=0.99,
        max_examples=5,
    )
    clean_report = lg.AuditReport(
        splits=clean_split_res,
        overlap=clean_overlap_res,
    ).finalize()

    # 3. Dominant-subject calibration masking + validation-only TemperatureScaler.
    cal = _simulate_calibration_cohort(rng)
    cal_res = lg.audit_calibration(
        y_true=cal["test_y_true"],
        logits=cal["test_logits"],
        subjects=cal["test_subjects"],
        val_logits=cal["val_logits"],
        val_y_true=cal["val_y_true"],
        n_bins=15,
        binning_strategy="uniform",
        max_pooled_macro_gap=0.05,
        fail_on_pooled_macro_gap=False,
    )
    scaler = lg.TemperatureScaler().fit(cal["val_logits"], cal["val_y_true"])
    probs_before = softmax(cal["test_logits"], axis=1)
    probs_after = scaler.transform(cal["test_logits"])
    acc_before = float(np.mean(np.argmax(probs_before, axis=1) == cal["test_y_true"]))
    acc_after = float(np.mean(np.argmax(probs_after, axis=1) == cal["test_y_true"]))

    # 4. High-dimensional (p > n) train-only OOD detection comparison.
    ood_data = _simulate_high_dim_ood(rng)
    ood_maha = lg.audit_ood(
        method="mahalanobis",
        X_train=ood_data["X_train"],
        y_train=ood_data["y_train"],
        X_id_test=ood_data["X_id_test"],
        X_ood_test=ood_data["X_ood_test"],
        covariance_method="ledoit_wolf",
        class_conditional=True,
    )
    ood_msp = lg.audit_ood(
        method="msp",
        X_id_test=ood_data["id_logits"],
        X_ood_test=ood_data["ood_logits"],
        msp_input_type="logits",
    )
    ood_knn_l2 = lg.audit_ood(
        method="knn",
        X_train=ood_data["X_train"],
        X_id_test=ood_data["X_id_test"],
        X_ood_test=ood_data["X_ood_test"],
        k=10,
        knn_metric="l2",
        knn_normalize=False,
    )
    ood_knn_cos = lg.audit_ood(
        method="knn",
        X_train=ood_data["X_train"],
        X_id_test=ood_data["X_id_test"],
        X_ood_test=ood_data["X_ood_test"],
        k=10,
        knn_metric="cosine",
        knn_normalize=True,
    )

    def _summarize_ood(res: lg.OODAuditResult, label: str) -> dict[str, Any]:
        return {
            "label": label,
            "method": res.method,
            "covariance_method": res.covariance_method,
            "shrinkage_alpha": None
            if res.shrinkage_alpha is None
            else round(float(res.shrinkage_alpha), 6),
            "feature_dim": res.feature_dim,
            "n_train": res.n_train,
            "n_id_test": res.n_id_test,
            "n_ood_test": res.n_ood_test,
            "auroc": round(float(res.auroc), 6) if res.auroc is not None else None,
            "auprc": round(float(res.auprc), 6) if res.auprc is not None else None,
            "fpr_at_95_tpr": (
                round(float(res.fpr_at_95_tpr), 6) if res.fpr_at_95_tpr is not None else None
            ),
        }

    elapsed = round(time.perf_counter() - t0, 4)
    fingerprints = [
        lg.fingerprint_array(data["windows"], name="synthetic_eeg_windows"),
        lg.fingerprint_array(cal["test_logits"], name="synthetic_cal_test_logits"),
        lg.fingerprint_array(ood_data["X_train"], name="synthetic_ood_train_embeddings"),
    ]

    report = lg.AuditReport(
        input_fingerprints=fingerprints,
        config={
            "data_source": DATA_SOURCE_SYNTHETIC,
            "seed": seed,
            "runtime_seconds": elapsed,
            "synthetic_eeg_setup": {
                "n_subjects": 12,
                "n_channels": 8,
                "sfreq_hz": 32.0,
                "recording_sec": 80.0,
                "window_sec": 4.0,
                "stride_sec": 2.0,
                "overlap_fraction": 0.5,
                "n_windows": int(len(data["windows"])),
                "min_temporal_gap_sec": 5.0,
                "guard_band_sec": 2.0,
                "guard_band_curve_split": "contiguous_within_subject_temporal (start < 44.0 s train, >= 44.0 s test)",
            },
            "clean_subject_split_comparison": {
                "status": clean_report.status.value,
                "exit_code": int(clean_report.exit_code),
                "subject_overlaps": clean_split_res.subject_overlaps,
                "session_overlaps": clean_split_res.session_overlaps,
                "block_overlaps": clean_split_res.block_overlaps,
                "temporal_gap_violations": len(clean_split_res.temporal_gap_violations),
                "cross_split_interval_overlaps": clean_overlap_res.cross_split_interval_overlaps,
                "guard_band_violations": clean_overlap_res.guard_band_violations,
                "exact_duplicate_pairs": clean_overlap_res.exact_duplicate_pairs,
                "near_duplicate_pairs": clean_overlap_res.near_duplicate_pairs,
                "split_counts": clean_split_res.split_counts,
            },
            "calibration_cohort_summary": {
                "n_dominant_subjects": 2,
                "epochs_per_dominant_subject": 280,
                "n_minority_subjects": 10,
                "epochs_per_minority_subject": 24,
                "dominant_epoch_fraction": round(560.0 / 800.0, 4),
                "test_top1_accuracy_before": round(acc_before, 6),
                "test_top1_accuracy_after": round(acc_after, 6),
                "top1_accuracy_unchanged": bool(abs(acc_before - acc_after) < 1e-12),
                "val_nll_non_increasing": bool(
                    cal_res.temperature_scaling is not None
                    and cal_res.temperature_scaling.val_nll_after is not None
                    and cal_res.temperature_scaling.val_nll_before is not None
                    and cal_res.temperature_scaling.val_nll_after
                    <= cal_res.temperature_scaling.val_nll_before + 1e-12
                ),
            },
            "ood_method_comparison": [
                _summarize_ood(ood_msp, "MSP (logits)"),
                _summarize_ood(ood_maha, "Mahalanobis (Ledoit-Wolf)"),
                _summarize_ood(ood_knn_l2, "kNN (L2, unnormalized, k=10)"),
                _summarize_ood(ood_knn_cos, "kNN (cosine, k=10)"),
            ],
            "reference_openneuro_cc0_datasets": [
                "ds003969 (doi:10.18112/openneuro.ds003969.v1.0.0)",
                "ds004504 (doi:10.18112/openneuro.ds004504.v1.0.8)",
            ],
        },
        splits=naive_split_res,
        overlap=naive_overlap_res,
        calibration=cal_res,
        ood=ood_maha,
    ).finalize()

    # Keep the serialized sample report strictly compact and verify round-trip integrity.
    roundtrip = lg.AuditReport.from_json(report.to_json(indent=2, strict_finite=True))
    if roundtrip.exit_code != lg.ExitCode.LEAKAGE_DETECTED:
        raise RuntimeError(
            f"Expected naive split exit code 2 (LEAKAGE_DETECTED), got {roundtrip.exit_code}."
        )
    if clean_report.exit_code != lg.ExitCode.OK:
        raise RuntimeError(
            f"Expected clean subject-grouped exit code 0 (OK), got {clean_report.exit_code}."
        )
    if not report.config["calibration_cohort_summary"]["val_nll_non_increasing"]:
        raise RuntimeError("Temperature scaling increased validation NLL.")
    if not report.config["calibration_cohort_summary"]["top1_accuracy_unchanged"]:
        raise RuntimeError("Temperature scaling changed test top-1 accuracy.")
    return roundtrip


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reproducible eeg-leakguard biosignal audit demo."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the RFC-8259 JSON AuditReport.",
    )
    parser.add_argument(
        "--bids-metadata",
        type=Path,
        default=None,
        help="Optional BIDS-derived CSV/TSV metadata file to audit instead of synthetic data.",
    )
    parser.add_argument("--guard-band", type=float, default=2.0, help="Guard band in seconds.")
    parser.add_argument(
        "--min-temporal-gap", type=float, default=5.0, help="Minimum temporal gap in seconds."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.bids_metadata is not None:
        report = _audit_bids_metadata(
            args.bids_metadata,
            guard_band=args.guard_band,
            min_temporal_gap=args.min_temporal_gap,
        )
    else:
        report = run_demo(seed=args.seed)

    # Confirm optional heavy libraries were never imported.
    leaked = {"sklearn", "mne", "torch"} & set(sys.modules)
    if leaked:
        raise RuntimeError(f"Unexpected optional dependency imported: {sorted(leaked)}")

    if args.out is not None:
        report.write_json(args.out, indent=None, strict_finite=True)
        size_bytes = args.out.stat().st_size
        print(
            f"Wrote {args.out.name} ({size_bytes} bytes) | "
            f"exit_code={int(report.exit_code)} | "
            f"data_source={report.config.get('data_source')}"
        )
    else:
        print(report.to_json(indent=2, strict_finite=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
