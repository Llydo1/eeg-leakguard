"""Generate compact real-EEG audit summary JSON and 3-panel overview figure.

By default, renders ``docs/assets/audit_overview.png`` directly from the
committed derived summary ``experiments/real_openneuro_audit_summary.json``
(no raw EEG data or external paths required).

To rebuild ``experiments/real_openneuro_audit_summary.json`` from the full
benchmark result JSONs produced by ``openneuro-eeg-benchmark``, pass
``--build-summary-from <results_dir>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_SLATE = "#334155"
OI_MUTED = "#64748B"
OI_GRID = "#E2E8F0"

MODEL_ORDER = (
    "BandPowerLogReg",
    "LogCovTangentLogReg",
    "CompactEEGNet",
    "SpectrogramCNN",
)
MODEL_SHORT = {
    "BandPowerLogReg": "BandPower\nLogReg",
    "LogCovTangentLogReg": "LogCov\nTangent",
    "CompactEEGNet": "Compact\nEEGNet",
    "SpectrogramCNN": "Spectrogram\nCNN",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summarize_calibration(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    pooled_ece = [ps["calibration_oof"]["pooled_ece"] for ps in per_seed]
    macro_ece = [ps["calibration_oof"]["subject_macro_ece"] for ps in per_seed]
    gap = [ps["calibration_oof"]["pooled_vs_macro_gap"] for ps in per_seed]
    brier = [ps["calibration_oof"]["brier_score"] for ps in per_seed]
    nll = [ps["calibration_oof"]["nll"] for ps in per_seed]

    pfts = [
        ps["calibration_oof"]["per_fold_temperature_scaling"]
        for ps in per_seed
        if ps["calibration_oof"].get("per_fold_temperature_scaling")
    ]
    ts_summary: dict[str, Any] = {}
    if pfts:
        for key in (
            "temperature",
            "frac_subjects_worsened_by_global_T",
            "test_ece_before",
            "test_ece_after",
            "test_subject_macro_ece_before",
            "test_subject_macro_ece_after",
            "test_nll_before",
            "test_nll_after",
        ):
            vals = [x[key]["mean"] for x in pfts]
            ts_summary[key] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0,
            }

    return {
        "n_seeds": len(per_seed),
        "pooled_ece": {
            "mean": round(float(np.mean(pooled_ece)), 6),
            "std": round(float(np.std(pooled_ece, ddof=1)), 6) if len(pooled_ece) > 1 else 0.0,
        },
        "subject_macro_ece": {
            "mean": round(float(np.mean(macro_ece)), 6),
            "std": round(float(np.std(macro_ece, ddof=1)), 6) if len(macro_ece) > 1 else 0.0,
        },
        "pooled_vs_macro_gap_mean": round(float(np.mean(gap)), 6),
        "brier_mean": round(float(np.mean(brier)), 6),
        "nll_mean": round(float(np.mean(nll)), 6),
        "per_fold_temperature_scaling": ts_summary,
    }


def _compact_audit(audit: dict[str, Any]) -> dict[str, Any]:
    ov = audit.get("overlap_fold0", {})
    subj_ov = audit.get("subject_overlaps", {})
    return {
        "status": audit["status"],
        "exit_code": int(audit["exit_code"]),
        "n_folds": int(audit.get("n_folds", 0)),
        "fold0_subject_overlaps": len(subj_ov.get("fold_0:train__val", [])),
        "fold0_interval_overlaps": int(ov.get("cross_split_interval_overlaps", 0)),
        "fold0_max_overlap_sec": float(ov.get("max_overlap_duration", 0.0)),
    }


def _compact_metric(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean": round(float(entry["mean"]), 6),
        "std": round(float(entry["std"]), 6),
        "n": int(entry["n"]),
    }


def _compact_ood_block(block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scorer, metrics in block.items():
        s_out: dict[str, Any] = {}
        for k in ("auroc", "auprc", "fpr_at_95_tpr", "shrinkage_alpha"):
            if k in metrics:
                s_out[k] = _compact_metric(metrics[k])
        out[scorer] = s_out
    return out


def build_summary_from_results(results_dir: Path) -> dict[str, Any]:
    p4504 = results_dir / "ds004504_benchmark.json"
    p3969 = results_dir / "ds003969_benchmark.json"
    p6110 = results_dir / "ds006110_ood_benchmark.json"

    d4504 = json.loads(p4504.read_text(encoding="utf-8"))
    d3969 = json.loads(p3969.read_text(encoding="utf-8"))
    d6110 = json.loads(p6110.read_text(encoding="utf-8"))

    tasks_4504: dict[str, Any] = {}
    for task_name, tdata in d4504["tasks"].items():
        qc = tdata["qc_summary"]
        audits = {k: _compact_audit(v) for k, v in tdata["leakguard_audits"].items()}
        protocols: dict[str, Any] = {}
        for proto_name, pdata in tdata["protocols"].items():
            proto_out: dict[str, Any] = {}
            for model in MODEL_ORDER:
                mdata = pdata[model]
                s = mdata["summary"]
                proto_out[model] = {
                    "balanced_accuracy": _compact_metric(s["balanced_accuracy"]),
                    "macro_f1": _compact_metric(s["macro_f1"]),
                    "roc_auc": _compact_metric(s["roc_auc"]),
                    "calibration_oof": _summarize_calibration(mdata["per_seed"]),
                }
            protocols[proto_name] = proto_out
        ci_out = {
            m: {
                "mean_diff": round(float(v["mean_diff"]), 6),
                "ci_low": round(float(v["ci_low"]), 6),
                "ci_high": round(float(v["ci_high"]), 6),
                "n_subjects": int(v["n_subjects"]),
                "n_boot": int(v["n_boot"]),
            }
            for m, v in tdata["leakage_gap_subject_cluster_ci"].items()
        }
        tasks_4504[task_name] = {
            "n_subjects": int(qc["n_recordings_kept"]),
            "n_epochs_kept": int(qc["n_epochs_kept"]),
            "n_epochs_rejected_ptp": int(qc["n_epochs_rejected_ptp"]),
            "class_names": tdata["class_names"],
            "audits": audits,
            "protocols": protocols,
            "leakage_gap_subject_cluster_ci": ci_out,
        }

    qc3969 = d3969["qc_summary"]
    protocols_3969: dict[str, Any] = {}
    for proto_name, pdata in d3969["protocols"].items():
        proto_out = {}
        for model in MODEL_ORDER:
            mdata = pdata[model]
            s = mdata["summary"]
            proto_out[model] = {
                "balanced_accuracy": _compact_metric(s["balanced_accuracy"]),
                "macro_f1": _compact_metric(s["macro_f1"]),
                "roc_auc": _compact_metric(s["roc_auc"]),
                "calibration_oof": _summarize_calibration(mdata["per_seed"]),
            }
        protocols_3969[proto_name] = proto_out

    ci_3969 = {
        m: {
            "mean_diff": round(float(v["mean_diff"]), 6),
            "ci_low": round(float(v["ci_low"]), 6),
            "ci_high": round(float(v["ci_high"]), 6),
            "n_subjects": int(v["n_subjects"]),
            "n_boot": int(v["n_boot"]),
        }
        for m, v in d3969["leakage_gap_subject_cluster_ci"].items()
    }

    qc6110 = d6110["qc_summary"]
    clin = d6110["same_hardware_clinical_ood_ds004504"]
    cog = d6110["same_hardware_cognitive_context_ood_ds006110"]
    cross = d6110["cross_dataset_hardware_shift_control"]

    return {
        "schema_version": "1.0.0",
        "eeg_leakguard_version": "0.2.0",
        "benchmark_eeg_leakguard_provenance": d4504["eeg_leakguard_provenance"],
        "data_source": "REAL_OPENNEURO:ds004504+ds003969+ds006110",
        "benchmark_repo": "https://github.com/Llydo1/openneuro-eeg-benchmark",
        "total_participants": 116,
        "seeds": [int(s) for s in d4504["seeds"]],
        "preprocessing": {
            "l_freq_hz": 1.0,
            "h_freq_hz": 45.0,
            "target_sfreq_hz": 128.0,
            "apply_car": True,
            "epoch_sec": 4.0,
            "overlap_sec": 2.0,
            "reject_ptp_uv": 250.0,
            "n_channels": 19,
        },
        "source_artifacts": {
            "ds004504_benchmark.json": {
                "dataset_doi": d4504["dataset_doi"],
                "sha256": _sha256_file(p4504),
                "size_bytes": int(p4504.stat().st_size),
                "created_utc": d4504["created_utc"],
            },
            "ds003969_benchmark.json": {
                "dataset_doi": d3969["dataset_doi"],
                "sha256": _sha256_file(p3969),
                "size_bytes": int(p3969.stat().st_size),
                "created_utc": d3969["created_utc"],
            },
            "ds006110_ood_benchmark.json": {
                "dataset_doi": d6110["dataset_doi"],
                "sha256": _sha256_file(p6110),
                "size_bytes": int(p6110.stat().st_size),
                "created_utc": d6110["created_utc"],
            },
        },
        "datasets": {
            "ds004504": {
                "dataset_doi": d4504["dataset_doi"],
                "n_subjects": 88,
                "tasks": tasks_4504,
            },
            "ds003969": {
                "dataset_doi": d3969["dataset_doi"],
                "n_subjects": 16,
                "n_recordings_kept": int(qc3969["n_recordings_kept"]),
                "n_epochs_kept": int(qc3969["n_epochs_kept"]),
                "n_epochs_rejected_ptp": int(qc3969["n_epochs_rejected_ptp"]),
                "audits": {k: _compact_audit(v) for k, v in d3969["leakguard_audits"].items()},
                "protocols": protocols_3969,
                "leakage_gap_subject_cluster_ci": ci_3969,
                "within_subject_temporal": {
                    "separate_segment_filter": {
                        "balanced_accuracy": round(
                            float(d3969["within_subject_temporal"]["metrics"]["balanced_accuracy"]),
                            6,
                        ),
                        "exit_code": int(d3969["within_subject_temporal"]["audit"]["exit_code"]),
                        "cross_split_interval_overlaps": int(
                            d3969["within_subject_temporal"]["audit"][
                                "cross_split_interval_overlaps"
                            ]
                        ),
                        "n_samples": int(d3969["within_subject_temporal"]["metrics"]["n_samples"]),
                    },
                    "naive_full_recording_filter": {
                        "balanced_accuracy": round(
                            float(
                                d3969["within_subject_temporal_naive_comparison"]["metrics"][
                                    "balanced_accuracy"
                                ]
                            ),
                            6,
                        ),
                        "exit_code": int(
                            d3969["within_subject_temporal_naive_comparison"]["audit"]["exit_code"]
                        ),
                        "cross_split_interval_overlaps": int(
                            d3969["within_subject_temporal_naive_comparison"]["audit"][
                                "cross_split_interval_overlaps"
                            ]
                        ),
                        "n_samples": int(
                            d3969["within_subject_temporal_naive_comparison"]["metrics"][
                                "n_samples"
                            ]
                        ),
                    },
                },
            },
            "ds006110": {
                "dataset_doi": d6110["dataset_doi"],
                "n_subjects": 12,
                "n_recordings_kept": int(qc6110["n_recordings_kept"]),
                "n_recordings_dropped": int(qc6110["n_recordings_dropped"]),
                "n_epochs_kept": int(qc6110["n_epochs_kept"]),
                "n_epochs_rejected_ptp": int(qc6110["n_epochs_rejected_ptp"]),
                "task_4class_audit": _compact_audit(d6110["task_4class_audit"]),
                "session_shift_audit": _compact_audit(d6110["session_shift_audit"]),
                "task_4class_results": {
                    m: {
                        "balanced_accuracy": _compact_metric(
                            d6110["task_4class_results"][m]["balanced_accuracy"]
                        ),
                        "roc_auc": _compact_metric(d6110["task_4class_results"][m]["roc_auc"]),
                    }
                    for m in ("BandPowerLogReg", "LogCovTangentLogReg")
                },
                "session_shift_results": {
                    m: {
                        "balanced_accuracy": _compact_metric(
                            d6110["session_shift_results"][m]["balanced_accuracy"]
                        ),
                        "roc_auc": _compact_metric(d6110["session_shift_results"][m]["roc_auc"]),
                    }
                    for m in ("BandPowerLogReg", "LogCovTangentLogReg")
                },
            },
        },
        "ood_benchmarks": {
            "score_direction": "higher_is_ood",
            "fpr95_definition": "fpr_ood_at_95_tpr_id",
            "same_hardware_clinical_ood_ds004504": {
                "description": clin["description"],
                "n_id_subjects": int(clin["n_id_subjects"]),
                "n_ood_ftd_subjects": int(clin["n_ood_ftd_subjects"]),
                "n_id_epochs": int(clin["n_id_epochs"]),
                "n_ood_ftd_epochs": int(clin["n_ood_ftd_epochs"]),
                "n_seed_folds": int(clin["n_seed_folds"]),
                "log_bandpower": _compact_ood_block(clin["log_bandpower"]),
                "log_cov_tangent": _compact_ood_block(clin["log_cov_tangent"]),
            },
            "same_hardware_cognitive_context_ood_ds006110": {
                "description": cog["description"],
                "ood_subject_split": cog["ood_subject_split"],
                "n_id_subjects": int(cog["n_id_subjects"]),
                "n_id_epochs": int(cog["n_id_epochs"]),
                "targets": {
                    tgt: {
                        "n_ood_subjects": int(tdata["n_ood_subjects"]),
                        "n_ood_epochs": int(tdata["n_ood_epochs"]),
                        "n_seed_folds": int(tdata["n_seed_folds"]),
                        "log_bandpower": _compact_ood_block(tdata["log_bandpower"]),
                    }
                    for tgt, tdata in cog["targets"].items()
                },
            },
            "cross_dataset_hardware_shift_control": {
                "n_seed_folds": int(cross["n_seed_folds"]),
                "ds004504_id_vs_ds003969_ood": {
                    feat: _compact_ood_block(block)
                    for feat, block in cross["ds004504_id_vs_ds003969_ood"].items()
                },
            },
        },
    }


def _style_axis(ax: Any) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(axis="y", color=OI_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=7.8, colors=OI_SLATE)


def _plot_panel_a(ax: Any, summary: dict[str, Any]) -> None:
    """Split leakage & complete model-ranking inversion (ds004504 3class + ds003969)."""
    _style_axis(ax)

    t45 = summary["datasets"]["ds004504"]["tasks"]["3class"]["protocols"]
    t39 = summary["datasets"]["ds003969"]["protocols"]

    models = list(MODEL_ORDER)
    y_pos = np.arange(len(models))
    h = 0.19

    r45 = [t45["random_epoch"][m]["balanced_accuracy"]["mean"] for m in models]
    g45 = [t45["groupkfold_5"][m]["balanced_accuracy"]["mean"] for m in models]
    r39 = [t39["random_epoch"][m]["balanced_accuracy"]["mean"] for m in models]
    g39 = [t39["groupkfold_5"][m]["balanced_accuracy"]["mean"] for m in models]

    # Horizontal dumbbell / grouped bars make rank inversion visually obvious
    ax.barh(
        y_pos + 1.5 * h,
        r45,
        height=h,
        color=OI_VERMILION,
        alpha=0.88,
        label="ds004504 random (exit=2)",
        zorder=3,
    )
    ax.barh(
        y_pos + 0.5 * h,
        g45,
        height=h,
        color=OI_BLUE,
        alpha=0.92,
        label="ds004504 GroupKFold (exit=0)",
        zorder=3,
    )
    ax.barh(
        y_pos - 0.5 * h,
        r39,
        height=h,
        color=OI_ORANGE,
        alpha=0.82,
        label="ds003969 random (exit=2)",
        zorder=3,
    )
    ax.barh(
        y_pos - 1.5 * h,
        g39,
        height=h,
        color=OI_GREEN,
        alpha=0.90,
        label="ds003969 GroupKFold (exit=0)",
        zorder=3,
    )

    for yi, v_r45, v_g45 in zip(y_pos, r45, g45, strict=True):
        ax.text(
            v_r45 + 0.009,
            yi + 1.5 * h,
            f"{v_r45:.2f}",
            va="center",
            fontsize=6.4,
            color=OI_VERMILION,
            fontweight="bold",
        )
        ax.text(
            v_g45 + 0.009,
            yi + 0.5 * h,
            f"{v_g45:.2f}",
            va="center",
            fontsize=6.4,
            color=OI_BLUE,
            fontweight="bold",
            bbox={
                "boxstyle": "square,pad=0.08",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.9,
            },
        )

    ax.axvline(1.0 / 3.0, color=OI_BLUE, linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
    ax.axvline(0.50, color=OI_GREEN, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    chance_bbox = {
        "boxstyle": "round,pad=0.12",
        "facecolor": "#FFFFFF",
        "edgecolor": "none",
        "alpha": 0.85,
    }
    ax.text(
        1.0 / 3.0,
        3.53,
        "3-cls chance",
        fontsize=5.8,
        color=OI_BLUE,
        ha="center",
        va="bottom",
        bbox=chance_bbox,
    )
    ax.text(
        0.50,
        3.53,
        "2-cls chance",
        fontsize=5.8,
        color=OI_GREEN,
        ha="center",
        va="bottom",
        bbox=chance_bbox,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_SHORT[m] for m in models], fontsize=7.6)
    ax.set_ylim(-0.55, 3.68)
    ax.invert_yaxis()
    ax.set_xlim(0.25, 1.07)
    ax.grid(axis="x", color=OI_GRID, linewidth=0.8, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Balanced Accuracy (mean of 3 seeds)", fontsize=8.3, color=OI_SLATE)
    ax.set_title(
        "A. Split Leakage & Rank Inversion\n(ds004504 N=88 3-cls & ds003969 N=16)",
        fontsize=9.1,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        columnspacing=0.9,
        handlelength=1.2,
    )
    ax.text(
        0.50,
        1.012,
        "ds004504 rank flips: EEGNet #1→#3, BandPower #4→#1",
        transform=ax.transAxes,
        fontsize=6.1,
        color=OI_MUTED,
        ha="center",
        va="bottom",
    )


def _plot_panel_b(ax: Any, summary: dict[str, Any]) -> None:
    """Subject-aware calibration & global T* trade-off on ds004504 groupkfold_5."""
    _style_axis(ax)

    t3 = summary["datasets"]["ds004504"]["tasks"]["3class"]["protocols"]["groupkfold_5"]
    tb = summary["datasets"]["ds004504"]["tasks"]["ad_vs_cn"]["protocols"]["groupkfold_5"]

    models = list(MODEL_ORDER)
    x = np.arange(len(models))
    w = 0.34

    pooled = [t3[m]["calibration_oof"]["pooled_ece"]["mean"] for m in models]
    macro = [t3[m]["calibration_oof"]["subject_macro_ece"]["mean"] for m in models]
    worsened_3 = [
        100.0
        * t3[m]["calibration_oof"]["per_fold_temperature_scaling"][
            "frac_subjects_worsened_by_global_T"
        ]["mean"]
        for m in models
    ]
    worsened_b = [
        100.0
        * tb[m]["calibration_oof"]["per_fold_temperature_scaling"][
            "frac_subjects_worsened_by_global_T"
        ]["mean"]
        for m in models
    ]

    ax.bar(
        x - w / 2,
        pooled,
        width=w,
        color=OI_SKY,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="Pooled ECE (3-class)",
        zorder=3,
    )
    ax.bar(
        x + w / 2,
        macro,
        width=w,
        color=OI_VERMILION,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="Subject-macro ECE (3-class)",
        zorder=3,
    )

    for xi, vp, vm, pw in zip(x, pooled, macro, worsened_3, strict=True):
        ax.text(
            xi - w / 2,
            vp + 0.006,
            f"{vp:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=OI_BLUE,
            fontweight="bold",
        )
        ax.text(
            xi + w / 2,
            vm + 0.006,
            f"{vm:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=OI_VERMILION,
            fontweight="bold",
        )
        ax.text(
            xi,
            max(vp, vm) + 0.036,
            f"T* hurts\n{pw:.0f}% subj",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=OI_SLATE,
        )

    ax.text(
        0.5,
        0.965,
        f"Global T* worsens NLL: {min(worsened_3):.1f}%–{max(worsened_3):.1f}% (3-cls) | "
        f"{min(worsened_b):.1f}%–{max(worsened_b):.1f}% (AD vs CN)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.0,
        color=OI_SLATE,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.7,
        },
    )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[m] for m in models], fontsize=7.4)
    ax.set_ylim(0.0, 0.48)
    ax.set_ylabel("OOF Expected Calibration Error (ECE)", fontsize=8.3, color=OI_SLATE)
    ax.set_title(
        "B. Pooled vs Subject-Macro ECE\n(ds004504 N=88, GroupKFold-5)",
        fontsize=9.1,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        handlelength=1.2,
    )


def _plot_panel_c(ax: Any, summary: dict[str, Any]) -> None:
    """Real-EEG OOD detection across 3 regimes (log-bandpower, 15 seed-folds)."""
    _style_axis(ax)

    ood = summary["ood_benchmarks"]
    regimes = [
        (
            "Video EO\n(ds006110)",
            ood["same_hardware_cognitive_context_ood_ds006110"]["targets"]["video_ses01_eyes_open"][
                "log_bandpower"
            ],
        ),
        (
            "Psilocybin\n(ds006110 s2)",
            ood["same_hardware_cognitive_context_ood_ds006110"]["targets"][
                "resting_state_ses02_psilocybin"
            ]["log_bandpower"],
        ),
        (
            "Cross-ds\n(4504→3969)",
            ood["cross_dataset_hardware_shift_control"]["ds004504_id_vs_ds003969_ood"][
                "log_bandpower"
            ],
        ),
        (
            "Clinical FTD\n(ds004504)",
            ood["same_hardware_clinical_ood_ds004504"]["log_bandpower"],
        ),
    ]

    labels = [r[0] for r in regimes]
    x = np.arange(len(labels))
    w = 0.25

    maha = [r[1]["mahalanobis_ledoit_wolf"]["auroc"]["mean"] for r in regimes]
    knn_raw = [r[1]["knn_l2_raw"]["auroc"]["mean"] for r in regimes]
    knn_norm = [r[1]["knn_l2_norm"]["auroc"]["mean"] for r in regimes]

    ax.bar(
        x - w,
        maha,
        width=w,
        color=OI_BLUE,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="Mahalanobis (LW)",
        zorder=3,
    )
    ax.bar(
        x,
        knn_raw,
        width=w,
        color=OI_ORANGE,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="kNN (raw L2)",
        zorder=3,
    )
    ax.bar(
        x + w,
        knn_norm,
        width=w,
        color=OI_PURPLE,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="kNN (unit-norm)",
        zorder=3,
    )

    for xi, vm, vr, vn in zip(x, maha, knn_raw, knn_norm, strict=True):
        ax.text(
            xi - w,
            vm + 0.014,
            f"{vm:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=OI_BLUE,
            fontweight="bold",
            rotation=90,
        )
        ax.text(
            xi,
            vr + 0.014,
            f"{vr:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color="#9A6B00",
            rotation=90,
        )
        ax.text(
            xi + w,
            vn + 0.014,
            f"{vn:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color="#7A3E65",
            rotation=90,
        )

    ax.axhline(0.50, color=OI_MUTED, linestyle="--", linewidth=0.9, zorder=2)
    ax.text(
        3.52,
        0.50,
        "rand\n0.50",
        fontsize=5.5,
        color=OI_MUTED,
        ha="left",
        va="center",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.3)
    ax.set_xlim(-0.52, 3.85)
    ax.set_ylim(0.25, 1.07)
    ax.set_ylabel("OOD AUROC (higher is OOD)", fontsize=8.3, color=OI_SLATE)
    ax.set_title(
        "C. Real-EEG OOD Detection\n(log-bandpower, 15 seed-folds)",
        fontsize=9.1,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.8,
        handlelength=1.1,
    )


def render_overview_figure(summary: dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "savefig.facecolor": "#FFFFFF",
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.4, 5.15),
        gridspec_kw={"width_ratios": [1.12, 1.06, 1.04], "wspace": 0.30},
    )

    _plot_panel_a(axes[0], summary)
    _plot_panel_b(axes[1], summary)
    _plot_panel_c(axes[2], summary)

    fig.suptitle(
        "eeg-leakguard v0.2.0 — Real OpenNeuro EEG Audits (N = 116 participants)",
        fontsize=11.6,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.025,
        f"data_source={summary['data_source']}  |  "
        "ds004504 v1.0.9 (N=88, 33,006 ep) · ds003969 v1.0.0 (N=16, 8,906 ep) · "
        "ds006110 v1.2.2 (N=12, 12,365 ep)  |  1–45 Hz, CAR, 128 Hz, 4 s (50% overlap)",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=OI_MUTED,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.81, bottom=0.255)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, format="png", facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-summary-from",
        type=Path,
        default=None,
        help="Optional directory containing ds004504/ds003969/ds006110 benchmark JSONs.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=repo_root / "experiments" / "real_openneuro_audit_summary.json",
        help="Derived real-EEG summary JSON path.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / "docs" / "assets" / "audit_overview.png",
        help="Output PNG path.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.build_summary_from is not None:
        summary = build_summary_from_results(args.build_summary_from)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(
            json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.summary} ({args.summary.stat().st_size} bytes)")
    else:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))

    render_overview_figure(summary, args.out, dpi=args.dpi)
    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes, {args.dpi} DPI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
