"""Reproducible synthetic EEG audit benchmark demo for ``eeg-leakguard``.

Demonstrates all four core audit failure modes and their mitigations using ONLY
``numpy``, ``scipy``, and ``eeg_leakguard`` (zero required ``sklearn``, ``mne``,
or ``torch`` dependencies):

1. Naive random split of 50%-overlapping 4 s sliding windows vs clean
   subject-grouped split (``ExitCode.LEAKAGE_DETECTED = 2`` vs ``ExitCode.OK = 0``)
   using 128 Hz synthetic multi-channel EEG and real ``rfftfreq`` bandpower
   features (delta, theta, alpha, beta, gamma).
2. Guard-band sensitivity curve across ``[0, 2, 5, 10, 20, 30]`` seconds via
   :func:`eeg_leakguard.audit_guard_band_curve`, evaluated with a real
   closed-form ridge linear classifier (fit strictly on training windows) on an
   exact 60%/40% contiguous within-subject temporal split of stationary
   AR(1)-correlated synthetic EEG with balanced classes.
3. Dominant-subject calibration masking (2 genuinely well-calibrated dominant
   subjects contributing 70% of epochs vs 6 overconfident minority subjects
   contributing 30%, ``n_bins=10``) plus strictly validation-only
   :class:`eeg_leakguard.TemperatureScaler` whose validation set mirrors the
   exact 70%/30% cohort ratio.
4. High-dimensional (``p > n``, ``p=140, n_train=100``) train-only OOD detection
   comparing four distinct scorers: Ledoit-Wolf
   :class:`eeg_leakguard.MahalanobisScorer`, unit-norm
   :class:`eeg_leakguard.KNNScorer` (L2/cosine equivalent on unit sphere;
   Sun et al., 2022), unnormalized L2 :class:`eeg_leakguard.KNNScorer`, and
   :class:`eeg_leakguard.MSPScorer` (3-class logits, no fit).

The default mode runs strictly on deterministic synthetic EEG data tagged as
``SYNTHETIC_EEG_BENCHMARK_DEMO``. Optionally, pass ``--bids-metadata <path>``
to audit a BIDS-derived CSV/TSV metadata table (e.g., from OpenNeuro
``ds003969`` or ``ds004504``) containing ``split``, ``subject``, ``session``,
``block``, ``start``, ``end``, and optional ``label`` columns.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

import eeg_leakguard as lg

DATA_SOURCE_SYNTHETIC = "SYNTHETIC_EEG_BENCHMARK_DEMO"
DEFAULT_GUARD_BANDS = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)
SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("beta", 15.0, 28.0),
    ("gamma", 30.0, 45.0),
)


def _generate_colored_eeg_recording(
    rng: np.random.Generator,
    *,
    n_channels: int,
    n_samples: int,
    sfreq: float,
    subject_phase_offset: float,
    subject_alpha_scale: float,
    block_phase: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate stationary 128 Hz AR(1)-correlated multi-channel synthetic EEG.

    Returns
    -------
    signal : np.ndarray
        Array of shape ``(n_channels, n_samples)`` containing stationary 1/f
        background activity, an AR(1)-correlated slow spectral-amplitude
        nuisance process (shared across adjacent epochs without any boundary
        step-drift), and rhythmic alpha (10 Hz), beta (18 Hz), and gamma (36 Hz)
        oscillations.
    labels : np.ndarray
        Class-balanced binary state label at each sample (0 = resting
        alpha-dominant, 1 = task beta-dominant), alternating in 10 s contiguous
        blocks with per-subject ``block_phase`` so every guard band remains
        class-balanced across the cohort.
    """
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    block_len = int(10.0 * sfreq)
    labels = (((np.arange(n_samples) // block_len) + block_phase) % 2).astype(np.int64)

    # Generate stationary 1/f pink-like background noise via exact rfftfreq scaling.
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    amp = np.where(freqs > 0.0, 1.0 / np.sqrt(np.maximum(freqs, 0.5)), 0.0)
    white = rng.standard_normal((n_channels, n_samples))
    pink_spec = np.fft.rfft(white, axis=1) * amp[None, :]
    background = np.fft.irfft(pink_spec, n=n_samples, axis=1)
    background /= np.maximum(np.std(background, axis=1, keepdims=True), 1e-6)

    # Stationary AR(1) slow gain modulation (tau ~ 12 s) creating realistic
    # temporal autocorrelation in bandpower across consecutive windows.
    n_steps = max(1, int(round(n_samples / sfreq)))
    phi = float(np.exp(-1.0 / 12.0))
    innov_sd = float(np.sqrt(1.0 - phi * phi))
    ar_1hz = np.zeros(n_steps, dtype=np.float64)
    ar_1hz[0] = rng.standard_normal()
    for idx_t in range(1, n_steps):
        ar_1hz[idx_t] = phi * ar_1hz[idx_t - 1] + innov_sd * rng.standard_normal()
    t_1hz = np.arange(n_steps, dtype=np.float64)
    ar_slow = np.interp(t, t_1hz, ar_1hz)
    ar_gain = np.exp(0.55 * np.clip(ar_slow, -2.5, 2.5))

    # Spatial weights mimic posterior alpha / central beta topography.
    ch_alpha_w = np.linspace(1.25, 0.70, n_channels)[:, None]
    ch_beta_w = np.linspace(0.75, 1.30, n_channels)[:, None]

    # Balanced, stationary state-modulated oscillatory amplitudes (unaliased at 128 Hz).
    alpha_env = subject_alpha_scale * np.where(labels == 0, 0.72, 0.50)
    beta_env = np.where(labels == 1, 0.72, 0.50)
    gamma_env = 0.20 + 0.05 * np.where(labels == 1, 1.0, 0.0)

    alpha = ch_alpha_w * alpha_env[None, :] * np.sin(
        2.0 * np.pi * 10.0 * t[None, :] + subject_phase_offset
    )
    beta = ch_beta_w * beta_env[None, :] * np.sin(
        2.0 * np.pi * 18.0 * t[None, :] + 1.7 * subject_phase_offset
    )
    gamma = gamma_env[None, :] * np.sin(
        2.0 * np.pi * 36.0 * t[None, :] + 0.9 * subject_phase_offset
    )
    signal = 2.50 * ar_gain[None, :] * background + alpha + beta + gamma
    return signal.astype(np.float64), labels


def _compute_bandpower_features(
    window: np.ndarray,
    *,
    sfreq: float,
    hann: np.ndarray,
    band_masks: list[np.ndarray],
) -> np.ndarray:
    """Compute Hann-windowed log bandpower features per channel via ``rfftfreq``."""
    tapered = window * hann[None, :]
    psd = (np.abs(np.fft.rfft(tapered, axis=1)) ** 2) / (sfreq * np.sum(hann**2))
    # Double interior bins for single-sided PSD conservation (exclude DC & Nyquist).
    if psd.shape[1] > 2:
        psd[:, 1:-1] *= 2.0
    parts = [np.log(np.maximum(np.mean(psd[:, mask], axis=1), 1e-12)) for mask in band_masks]
    return np.concatenate(parts, axis=0)


def _extract_sliding_windows(
    rng: np.random.Generator,
    *,
    n_subjects: int = 12,
    n_channels: int = 8,
    sfreq: float = 128.0,
    recording_sec: float = 102.0,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
) -> dict[str, np.ndarray]:
    """Create 12-subject 50%-overlapping sliding windows and unaliased PSD features.

    With ``recording_sec=102.0``, ``window_sec=4.0``, and ``stride_sec=2.0``,
    each recording yields exactly 50 windows (``starts`` in ``[0, 98]`` s),
    enabling an exact 60% / 40% contiguous temporal split (30 train / 20 test).
    """
    n_samples = int(round(recording_sec * sfreq))
    win_samples = int(round(window_sec * sfreq))
    stride_samples = int(round(stride_sec * sfreq))

    freqs = np.fft.rfftfreq(win_samples, d=1.0 / sfreq)
    hann = np.hanning(win_samples)
    band_masks = [(freqs >= lo) & (freqs < hi) for _, lo, hi in SPECTRAL_BANDS]
    if any(not np.any(m) for m in band_masks):
        raise ValueError("One or more spectral bands contain zero FFT bins.")

    features_list: list[np.ndarray] = []
    starts_list: list[float] = []
    ends_list: list[float] = []
    timestamps_list: list[float] = []
    subjects_list: list[str] = []
    sessions_list: list[str] = []
    blocks_list: list[str] = []
    groups_list: list[str] = []
    labels_list: list[int] = []
    win_idx_list: list[int] = []

    for s_idx in range(n_subjects):
        subj = f"sub-{s_idx + 1:02d}"
        ses = "ses-01"
        blk = "run-01"
        grp = f"{subj}/{ses}/{blk}"
        phase = float(s_idx) * 0.43 + float(rng.uniform(-0.1, 0.1))
        alpha_scale = float(rng.uniform(0.85, 1.20))
        sig, sample_labels = _generate_colored_eeg_recording(
            rng,
            n_channels=n_channels,
            n_samples=n_samples,
            sfreq=sfreq,
            subject_phase_offset=phase,
            subject_alpha_scale=alpha_scale,
            block_phase=s_idx % 2,
        )

        for w_idx, start_idx in enumerate(
            range(0, n_samples - win_samples + 1, stride_samples)
        ):
            end_idx = start_idx + win_samples
            w = sig[:, start_idx:end_idx]
            y_win = int(np.round(np.mean(sample_labels[start_idx:end_idx])))
            feat = _compute_bandpower_features(
                w, sfreq=sfreq, hann=hann, band_masks=band_masks
            )
            features_list.append(feat)
            starts_list.append(start_idx / sfreq)
            ends_list.append(end_idx / sfreq)
            timestamps_list.append(start_idx / sfreq)
            subjects_list.append(subj)
            sessions_list.append(ses)
            blocks_list.append(blk)
            groups_list.append(grp)
            labels_list.append(y_win)
            win_idx_list.append(w_idx)

    return {
        "features": np.asarray(features_list, dtype=np.float64),
        "starts": np.asarray(starts_list, dtype=np.float64),
        "ends": np.asarray(ends_list, dtype=np.float64),
        "timestamps": np.asarray(timestamps_list, dtype=np.float64),
        "subjects": np.asarray(subjects_list, dtype=object),
        "sessions": np.asarray(sessions_list, dtype=object),
        "blocks": np.asarray(blocks_list, dtype=object),
        "groups": np.asarray(groups_list, dtype=object),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "win_idx": np.asarray(win_idx_list, dtype=np.int64),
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

    unique_subjs = sorted({str(s) for s in subjects})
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


def _fit_predict_ridge_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_all: np.ndarray,
    *,
    lam: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a closed-form ridge linear classifier strictly on training windows.

    Standardization statistics (mean and std) are computed exclusively on
    ``X_train`` and applied to ``X_all``.
    """
    mu = np.mean(X_train, axis=0, keepdims=True)
    sd = np.maximum(np.std(X_train, axis=0, keepdims=True), 1e-6)
    X_tr_z = (X_train - mu) / sd
    X_all_z = (X_all - mu) / sd

    n_classes = int(np.max(y_train)) + 1
    y_oh = np.eye(n_classes, dtype=np.float64)[y_train]
    y_center = np.mean(y_oh, axis=0, keepdims=True)

    p = X_tr_z.shape[1]
    reg = lam * np.eye(p, dtype=np.float64)
    W = np.linalg.solve(X_tr_z.T @ X_tr_z + reg, X_tr_z.T @ (y_oh - y_center))
    scores = X_all_z @ W + y_center
    y_pred = np.argmax(scores, axis=1).astype(np.int64)
    return y_pred, scores


def _simulate_calibration_cohort(
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Simulate dominant well-calibrated subjects masking overconfident minority subjects.

    Two dominant subjects contribute 420 epochs each (840 / 1200 = 70.0%) and are
    genuinely well-calibrated (Bayes-consistent labels sampled from true softmax
    probabilities). Six minority subjects contribute 60 epochs each
    (360 / 1200 = 30.0%) and emit overconfident logits (same label-generation
    process with inflated logit temperature scale).

    The validation split mirrors the exact 70% / 30% dominant/minority ratio
    (280 dominant / 120 minority = 400 validation epochs).
    """
    n_classes = 3

    def _sample_group(
        n_rows: int, *, logit_sd: float, overconfidence_scale: float
    ) -> tuple[np.ndarray, np.ndarray]:
        latent_logits = rng.normal(0.0, logit_sd, size=(n_rows, n_classes))
        true_probs = softmax(latent_logits, axis=1)
        u = rng.random(n_rows)
        cdf = np.cumsum(true_probs, axis=1)
        y = (u[:, None] > cdf).sum(axis=1).astype(np.int64)
        y = np.clip(y, 0, n_classes - 1)
        reported_logits = latent_logits * overconfidence_scale
        return reported_logits.astype(np.float64), y

    test_logits_parts: list[np.ndarray] = []
    test_y_parts: list[np.ndarray] = []
    test_subj_parts: list[np.ndarray] = []

    # Dominant subjects (70% of test epochs): genuinely well-calibrated.
    n_dom, epochs_dom = 2, 420
    for i in range(n_dom):
        lgts, y = _sample_group(epochs_dom, logit_sd=1.45, overconfidence_scale=1.0)
        test_logits_parts.append(lgts)
        test_y_parts.append(y)
        test_subj_parts.append(np.full(epochs_dom, f"sub-dom-{i + 1:02d}", dtype=object))

    # Minority subjects (30% of test epochs): genuinely overconfident.
    n_min, epochs_min = 6, 60
    for i in range(n_min):
        lgts, y = _sample_group(epochs_min, logit_sd=0.35, overconfidence_scale=6.5)
        test_logits_parts.append(lgts)
        test_y_parts.append(y)
        test_subj_parts.append(np.full(epochs_min, f"sub-min-{i + 1:02d}", dtype=object))

    # Validation split mirrors the exact 70% / 30% dominant/minority cohort ratio.
    val_dom_l, val_dom_y = _sample_group(280, logit_sd=1.45, overconfidence_scale=1.0)
    val_min_l, val_min_y = _sample_group(120, logit_sd=0.35, overconfidence_scale=6.5)

    return {
        "n_dom": n_dom,
        "epochs_dom": epochs_dom,
        "n_min": n_min,
        "epochs_min": epochs_min,
        "val_dom_n": 280,
        "val_min_n": 120,
        "val_logits": np.vstack([val_dom_l, val_min_l]),
        "val_y_true": np.concatenate([val_dom_y, val_min_y]),
        "test_logits": np.vstack(test_logits_parts),
        "test_y_true": np.concatenate(test_y_parts),
        "test_subjects": np.concatenate(test_subj_parts),
    }


def _simulate_high_dim_ood(
    rng: np.random.Generator,
    *,
    n_train: int = 100,
    n_id_test: int = 120,
    n_ood_test: int = 120,
    n_features: int = 140,
    n_classes: int = 3,
) -> dict[str, np.ndarray]:
    """Simulate a correlated p > n EEG spectral-covariance embedding space.

    Uses ``n_train=100, p=140`` (strictly singular MLE covariance) across 3
    classes sharing a correlated Toeplitz-like covariance matrix plus class
    means. OOD samples represent realistic broadband / high-frequency artifact
    shifts that alter variance and cross-channel correlation without forcing
    exact orthogonality to the MSP classifier weights.
    """
    idx = np.arange(n_features, dtype=np.float64)
    # Correlated spectral-channel covariance matrix (Toeplitz decay + mild floor).
    base_cov = 0.72 ** np.abs(idx[:, None] - idx[None, :])
    spec_scale = np.linspace(1.25, 0.55, n_features)
    sigma_id = (spec_scale[:, None] * base_cov) * spec_scale[None, :] + 0.08 * np.eye(n_features)
    chol_id = np.linalg.cholesky(sigma_id)

    # Smooth 3-class spectral templates across correlated feature coordinates.
    class_means = np.zeros((n_classes, n_features), dtype=np.float64)
    for c in range(n_classes):
        phase = 2.0 * np.pi * c / n_classes
        template = np.sin(2.0 * np.pi * idx / 28.0 + phase)
        class_means[c] = 0.42 * template

    def _sample_id(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n, dtype=np.int64) % n_classes
        X = rng.standard_normal((n, n_features)) @ chol_id.T + class_means[y]
        return X.astype(np.float64), y

    X_train, y_train = _sample_id(n_train)
    X_id_test, y_id_test = _sample_id(n_id_test)

    # Realistic OOD artifact: mild decorrelated broadband EMG / impedance shift
    # altering feature covariance and adding a modest high-frequency tilt.
    hf_mask = np.linspace(0.15, 1.0, n_features)
    ood_cov = 0.42 ** np.abs(idx[:, None] - idx[None, :])
    ood_scale = 0.98 * np.linspace(1.10, 0.92, n_features)
    sigma_ood = (ood_scale[:, None] * ood_cov) * ood_scale[None, :] + 0.12 * np.eye(n_features)
    chol_ood = np.linalg.cholesky(sigma_ood)
    y_ood_latent = rng.integers(0, n_classes, size=n_ood_test)
    hf_shift = 0.22 * hf_mask[None, :]
    X_ood_test = (
        rng.standard_normal((n_ood_test, n_features)) @ chol_ood.T
        + 0.80 * class_means[y_ood_latent]
        + hf_shift
    ).astype(np.float64)

    # Train-only ridge linear classifier produces honest logits for MSPScorer.
    mu = np.mean(X_train, axis=0, keepdims=True)
    X_tr_c = X_train - mu
    y_oh = np.eye(n_classes, dtype=np.float64)[y_train]
    reg = 25.0 * np.eye(n_features, dtype=np.float64)
    W = np.linalg.solve(X_tr_c.T @ X_tr_c + reg, X_tr_c.T @ (y_oh - 1.0 / n_classes))
    scale = 3.2
    id_logits = scale * ((X_id_test - mu) @ W)
    ood_logits = scale * ((X_ood_test - mu) @ W)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_id_test": X_id_test,
        "y_id_test": y_id_test,
        "X_ood_test": X_ood_test,
        "id_logits": id_logits.astype(np.float64),
        "ood_logits": ood_logits.astype(np.float64),
    }


def _audit_bids_metadata(
    path: Path, *, guard_band: float, min_temporal_gap: float
) -> lg.AuditReport:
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
            f"{r.get('subject', '')}/{r.get('session', '')}/{r.get('block', '')}" for r in rows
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


def run_demo(
    *, seed: int = 42, guard_bands: tuple[float, ...] = DEFAULT_GUARD_BANDS
) -> lg.AuditReport:
    """Run the full deterministic synthetic EEG benchmark and return an AuditReport."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Synthetic 12-subject 128 Hz EEG sliding-window dataset & naive vs clean splits.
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
        windows=data["features"],
        metric="pearson",
        threshold=0.99,
        max_examples=5,
    )

    # 2. Guard-band sensitivity curve on an exact 60% / 40% contiguous within-subject
    #    temporal split (30 train / 20 test windows per recording), using a real
    #    per-subject closed-form ridge linear classifier fit strictly on training windows.
    n_per_subj = int(np.max(data["win_idx"])) + 1
    n_train_per_subj = int(round(0.60 * n_per_subj))
    if n_train_per_subj * 5 != n_per_subj * 3:
        raise RuntimeError(f"Expected exact 60/40 split, got {n_train_per_subj}/{n_per_subj}.")
    train_mask = data["win_idx"] < n_train_per_subj
    temporal_splits = np.where(train_mask, "train", "test").astype(object)
    y_true = data["labels"]
    y_pred = np.empty_like(y_true)
    for subj in sorted({str(s) for s in data["subjects"]}):
        subj_mask = data["subjects"] == subj
        subj_train = subj_mask & train_mask
        subj_pred, _ = _fit_predict_ridge_classifier(
            data["features"][subj_train],
            y_true[subj_train],
            data["features"][subj_mask],
            lam=2.0,
        )
        y_pred[subj_mask] = subj_pred
    ridge_train_acc = float(np.mean(y_pred[train_mask] == y_true[train_mask]))
    ridge_test_acc_all = float(np.mean(y_pred[~train_mask] == y_true[~train_mask]))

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
        windows=data["features"],
        metric="pearson",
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
        n_bins=10,
        binning_strategy="uniform",
        max_pooled_macro_gap=0.05,
        fail_on_pooled_macro_gap=False,
    )
    dom_eces = [
        float(v["ece"])
        for k, v in sorted(cal_res.per_subject_ece.items())
        if k.startswith("sub-dom-")
    ]
    min_eces = [
        float(v["ece"])
        for k, v in sorted(cal_res.per_subject_ece.items())
        if k.startswith("sub-min-")
    ]

    scaler = lg.TemperatureScaler().fit(cal["val_logits"], cal["val_y_true"])
    probs_before = softmax(cal["test_logits"], axis=1)
    probs_after = scaler.transform(cal["test_logits"])
    acc_before = float(np.mean(np.argmax(probs_before, axis=1) == cal["test_y_true"]))
    acc_after = float(np.mean(np.argmax(probs_after, axis=1) == cal["test_y_true"]))
    post_subject_cal = lg.compute_subject_ece(
        cal["test_y_true"], probs_after, cal["test_subjects"], n_bins=10, strategy="uniform"
    )
    per_subject_ece_after = {
        str(k): round(float(v["ece"]), 6)
        for k, v in sorted(post_subject_cal["per_subject_ece"].items())
    }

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
    ood_knn_norm = lg.audit_ood(
        method="knn",
        X_train=ood_data["X_train"],
        X_id_test=ood_data["X_id_test"],
        X_ood_test=ood_data["X_ood_test"],
        k=10,
        knn_metric="cosine",
        knn_normalize=True,
    )
    ood_knn_raw_l2 = lg.audit_ood(
        method="knn",
        X_train=ood_data["X_train"],
        X_id_test=ood_data["X_id_test"],
        X_ood_test=ood_data["X_ood_test"],
        k=10,
        knn_metric="l2",
        knn_normalize=False,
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
        lg.fingerprint_array(data["features"], name="synthetic_eeg_bandpower_features"),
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
                "sfreq_hz": 128.0,
                "nyquist_hz": 64.0,
                "recording_sec": 102.0,
                "window_sec": 4.0,
                "stride_sec": 2.0,
                "overlap_fraction": 0.5,
                "n_windows": int(len(data["features"])),
                "feature_type": "hann_rfftfreq_log_bandpower",
                "bands_hz": {name: [lo, hi] for name, lo, hi in SPECTRAL_BANDS},
                "group_delimiter": "/",
                "min_temporal_gap_sec": 5.0,
                "guard_band_sec": 2.0,
                "guard_band_curve_split": (
                    f"exact_60_40_contiguous_within_subject ({n_train_per_subj} train / "
                    f"{n_per_subj - n_train_per_subj} test windows per recording)"
                ),
                "guard_band_classifier": (
                    "per_subject_closed_form_ridge_linear (lambda=2.0, train_only_zscore)"
                ),
                "ridge_train_accuracy": round(ridge_train_acc, 6),
                "ridge_test_accuracy_all": round(ridge_test_acc_all, 6),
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
                "n_dominant_subjects": cal["n_dom"],
                "epochs_per_dominant_subject": cal["epochs_dom"],
                "n_minority_subjects": cal["n_min"],
                "epochs_per_minority_subject": cal["epochs_min"],
                "n_bins": 10,
                "dominant_epoch_fraction": round(
                    (cal["n_dom"] * cal["epochs_dom"]) / len(cal["test_y_true"]), 4
                ),
                "val_dominant_epochs": cal["val_dom_n"],
                "val_minority_epochs": cal["val_min_n"],
                "val_dominant_fraction": round(
                    cal["val_dom_n"] / (cal["val_dom_n"] + cal["val_min_n"]), 4
                ),
                "dominant_ece_max_before": round(max(dom_eces), 6),
                "minority_ece_min_before": round(min(min_eces), 6),
                "per_subject_ece_after": per_subject_ece_after,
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
                _summarize_ood(ood_maha, "Mahalanobis (Ledoit-Wolf)"),
                _summarize_ood(ood_knn_norm, "kNN (unit-norm L2/Cosine, k=10)"),
                _summarize_ood(ood_knn_raw_l2, "kNN (unnormalized L2, k=10)"),
                _summarize_ood(ood_msp, "MSP (3-class logits, no fit)"),
            ],
            "reference_openneuro_cc0_datasets": [
                "ds003969 (https://doi.org/10.18112/openneuro.ds003969.v1.0.0)",
                "ds004504 v1.0.9 (https://openneuro.org/datasets/ds004504/versions/1.0.9; "
                "latest resolving DOI: 10.18112/openneuro.ds004504.v1.0.8)",
            ],
        },
        splits=naive_split_res,
        overlap=naive_overlap_res,
        calibration=cal_res,
        ood=ood_maha,
    ).finalize()

    # Keep the serialized sample report strictly valid JSON (no NaN/Inf) and verify round-trip.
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


def _format_summary_markdown(report: lg.AuditReport) -> str:
    """Render a compact (~30-line) human-readable Markdown summary of an AuditReport."""
    cfg = report.config
    sp = report.splits
    ov = report.overlap
    cal = report.calibration
    ts = cal.temperature_scaling if cal is not None else None
    clean = cfg.get("clean_subject_split_comparison", {})
    ood_rows = cfg.get("ood_method_comparison", [])
    eeg = cfg.get("synthetic_eeg_setup", {})

    lines = [
        "# Sample Audit Summary (`SYNTHETIC_EEG_BENCHMARK_DEMO`)",
        "",
        f"- **Data source**: `{cfg.get('data_source')}` (seed `{cfg.get('seed')}`, "
        f"`{eeg.get('sfreq_hz', 'n/a')} Hz`, `{eeg.get('n_windows', 'n/a')}` windows)",
        f"- **Schema / Package**: `{report.schema_version}` / `{report.package_version}` | "
        f"Naive split status: `{report.status.value}` (exit `{int(report.exit_code)}`) | "
        f"Clean split: `{clean.get('status')}` (exit `{clean.get('exit_code')}`)",
        "",
        "## Splits & Window Overlap",
        "| Protocol | Status | Exit | Temporal-Gap Viol. | Interval Overlaps | Guard-Band Viol. |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    if sp is not None and ov is not None:
        total_gap_viol = sp.summary.get(
            "total_temporal_gap_violations", len(sp.temporal_gap_violations)
        )
        lines.append(
            f"| Naive random | `{sp.status.value}` | `{int(report.exit_code)}` | "
            f"{total_gap_viol} | {ov.cross_split_interval_overlaps} | "
            f"{ov.guard_band_violations} |"
        )
    lines.append(
        f"| Subject-grouped | `{clean.get('status')}` | `{clean.get('exit_code')}` | "
        f"{clean.get('temporal_gap_violations')} | {clean.get('cross_split_interval_overlaps')} | "
        f"{clean.get('guard_band_violations')} |"
    )

    if ov is not None and ov.guard_band_curve:
        lines += [
            "",
            "## Guard-Band Sensitivity (Real Ridge Classifier, 60/40 Split)",
            "| Guard (s) | Affected (%) | Surviving | Surviving Acc. |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for pt in ov.guard_band_curve:
            acc = pt.get("surviving_accuracy")
            acc_str = f"{acc:.4f}" if acc is not None else "n/a"
            lines.append(
                f"| {pt['guard_band']:.1f} | {100.0 * pt['fraction_affected_eval_windows']:.1f}% | "
                f"{pt['n_surviving_eval_windows']} | {acc_str} |"
            )

    if cal is not None and ts is not None:
        lines += [
            "",
            "## Subject-Aware Calibration (`n_bins=10`, 70/30 Cohort Ratio)",
            f"- Before scaling: `pooled_ece={cal.pooled_ece:.4f}`, "
            f"`subject_macro_ece={cal.subject_macro_ece:.4f}`, "
            f"`gap={cal.pooled_vs_macro_gap:.4f}`",
            f"- Val-only temperature scaling (`T*={ts.temperature:.4f}`): "
            f"`val_nll {ts.val_nll_before:.4f} -> {ts.val_nll_after:.4f}`, "
            f"`test_pooled_ece {ts.test_ece_before:.4f} -> {ts.test_ece_after:.4f}`, "
            f"`test_macro_ece {ts.test_subject_macro_ece_before:.4f} -> "
            f"{ts.test_subject_macro_ece_after:.4f}`",
        ]

    if ood_rows:
        lines += [
            "",
            "## High-Dimensional OOD (`p=140 > n_train=100`)",
            "| Scorer | AUROC | AUPRC | FPR@95TPR |",
            "| --- | :---: | :---: | :---: |",
        ]
        for row in ood_rows:
            lines.append(
                f"| {row['label']} | {row['auroc']:.4f} | "
                f"{row['auprc']:.4f} | {row['fpr_at_95_tpr']:.4f} |"
            )

    return "\n".join(lines) + "\n"


def _print_stdout_summary(report: lg.AuditReport) -> None:
    """Print a compact human-readable summary table to stdout."""
    print(_format_summary_markdown(report), end="")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reproducible eeg-leakguard biosignal audit demo."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the pretty-printed strict JSON AuditReport.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional output path for the compact Markdown audit summary.",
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
        report.write_json(args.out, indent=2, strict_finite=True)
        size_bytes = args.out.stat().st_size
        print(
            f"Wrote {args.out.name} ({size_bytes} bytes) | "
            f"exit_code={int(report.exit_code)} | "
            f"data_source={report.config.get('data_source')}"
        )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(_format_summary_markdown(report), encoding="utf-8")
        print(f"Wrote {args.summary_out.name}")

    if args.out is not None:
        print()
        _print_stdout_summary(report)
    else:
        print(report.to_json(indent=2, strict_finite=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
