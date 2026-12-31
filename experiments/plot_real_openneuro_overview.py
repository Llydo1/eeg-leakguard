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
            "test_subject_macro_nll_before",
            "test_subject_macro_nll_after",
            "test_subject_macro_brier_before",
            "test_subject_macro_brier_after",
        ):
            vals = [x[key]["mean"] for x in pfts if key in x and x[key].get("mean") is not None]
            if vals:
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
                    **(
                        {
                            "subject_majority_balanced_accuracy": _compact_metric(
                                s["subject_majority_balanced_accuracy"]
                            )
                        }
                        if "subject_majority_balanced_accuracy" in s
                        else {}
                    ),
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
        "eeg_leakguard_version": "0.2.1",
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
                    **(
                        {
                            "ceteris_paribus_matched_window": {
                                "n_recordings_kept": int(
                                    d3969["within_subject_temporal_ceteris_paribus"][
                                        "n_recordings_kept"
                                    ]
                                ),
                                "n_recordings_input": int(
                                    d3969["within_subject_temporal_ceteris_paribus"][
                                        "n_recordings_input"
                                    ]
                                ),
                                "n_test_windows": int(
                                    d3969["within_subject_temporal_ceteris_paribus"][
                                        "n_test_windows"
                                    ]
                                ),
                                "separate_segment_balanced_accuracy": _compact_metric(
                                    d3969["within_subject_temporal_ceteris_paribus"][
                                        "separate_segment_filter"
                                    ]["summary"]["balanced_accuracy"]
                                ),
                                "full_recording_balanced_accuracy": _compact_metric(
                                    d3969["within_subject_temporal_ceteris_paribus"][
                                        "full_recording_filter"
                                    ]["summary"]["balanced_accuracy"]
                                ),
                                "diff_sep_minus_full_ci": d3969[
                                    "within_subject_temporal_ceteris_paribus"
                                ]["difference_sep_minus_full_ci"],
                            }
                        }
                        if "within_subject_temporal_ceteris_paribus" in d3969
                        else {}
                    ),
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
                **(
                    {
                        "ds004504_id_vs_ds006110_ood": {
                            feat: _compact_ood_block(block)
                            for feat, block in cross["ds004504_id_vs_ds006110_ood"].items()
                        }
                    }
                    if "ds004504_id_vs_ds006110_ood" in cross
                    else {}
                ),
            },
            **(
                {
                    "subject_level_p_gt_n_ood": {
                        "same_hardware_clinical_ood_ds004504": (
                            {
                                "n_id_subjects": int(
                                    d6110["subject_level_p_gt_n_ood"][
                                        "same_hardware_clinical_ood_ds004504"
                                    ]["n_id_subjects"]
                                ),
                                "n_ood_subjects": int(
                                    d6110["subject_level_p_gt_n_ood"][
                                        "same_hardware_clinical_ood_ds004504"
                                    ]["n_ood_subjects"]
                                ),
                                "feature_dim": int(
                                    d6110["subject_level_p_gt_n_ood"][
                                        "same_hardware_clinical_ood_ds004504"
                                    ]["feature_dim"]
                                ),
                                "log_bandpower": _compact_ood_block(
                                    d6110["subject_level_p_gt_n_ood"][
                                        "same_hardware_clinical_ood_ds004504"
                                    ]["log_bandpower"]
                                ),
                            }
                        ),
                        "same_hardware_cognitive_context_ood_ds006110": {
                            tgt: {
                                "n_id_subjects": int(tv["n_id_subjects"]),
                                "n_ood_subjects": int(tv["n_ood_subjects"]),
                                "feature_dim": int(tv["feature_dim"]),
                                "log_bandpower": _compact_ood_block(tv["log_bandpower"]),
                            }
                            for tgt, tv in d6110["subject_level_p_gt_n_ood"][
                                "same_hardware_cognitive_context_ood_ds006110"
                            ].items()
                            if isinstance(tv, dict) and "log_bandpower" in tv
                        },
                        "cross_dataset_hardware_shift_control": {
                            ck: {
                                "n_id_subjects": int(cv["n_id_subjects"]),
                                "n_ood_subjects": int(cv["n_ood_subjects"]),
                                "feature_dim": int(cv["feature_dim"]),
                                "log_bandpower": _compact_ood_block(cv["log_bandpower"]),
                            }
                            for ck, cv in d6110["subject_level_p_gt_n_ood"][
                                "cross_dataset_hardware_shift_control"
                            ].items()
                            if isinstance(cv, dict) and "log_bandpower" in cv
                        },
                    }
                }
                if isinstance(d6110.get("subject_level_p_gt_n_ood"), dict)
                else {}
            ),
        },
    }


def _style_axis(ax: Any, *, grid_axis: str = "x") -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(axis=grid_axis, color=OI_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=7.6, colors=OI_SLATE)


def _plot_panel_a(ax: Any, summary: dict[str, Any]) -> None:
    """Split leakage & model-ranking inversion (dumbbell + +-1 SD, no truncated bars)."""
    _style_axis(ax, grid_axis="x")

    t45 = summary["datasets"]["ds004504"]["tasks"]["3class"]["protocols"]
    t39 = summary["datasets"]["ds003969"]["protocols"]

    models = list(MODEL_ORDER)
    y_pos = np.arange(len(models), dtype=float)
    off = 0.16

    r45_m = [t45["random_epoch"][m]["balanced_accuracy"]["mean"] for m in models]
    r45_s = [t45["random_epoch"][m]["balanced_accuracy"]["std"] for m in models]
    g45_m = [t45["groupkfold_5"][m]["balanced_accuracy"]["mean"] for m in models]
    g45_s = [t45["groupkfold_5"][m]["balanced_accuracy"]["std"] for m in models]

    r39_m = [t39["random_epoch"][m]["balanced_accuracy"]["mean"] for m in models]
    r39_s = [t39["random_epoch"][m]["balanced_accuracy"]["std"] for m in models]
    g39_m = [t39["groupkfold_5"][m]["balanced_accuracy"]["mean"] for m in models]
    g39_s = [t39["groupkfold_5"][m]["balanced_accuracy"]["std"] for m in models]

    # Reference chance levels
    ax.axvline(1.0 / 3.0, color=OI_BLUE, linestyle=":", linewidth=1.0, alpha=0.65, zorder=1)
    ax.axvline(0.50, color=OI_GREEN, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)

    for yi in y_pos:
        # ds004504 connector (top row per model)
        ax.plot(
            [g45_m[int(yi)], r45_m[int(yi)]],
            [yi - off, yi - off],
            color="#94A3B8",
            linewidth=1.7,
            zorder=2,
        )
        # ds003969 connector (bottom row per model)
        ax.plot(
            [g39_m[int(yi)], r39_m[int(yi)]],
            [yi + off, yi + off],
            color="#CBD5E1",
            linewidth=1.7,
            zorder=2,
        )

    ax.errorbar(
        g45_m,
        y_pos - off,
        xerr=g45_s,
        fmt="o",
        color=OI_BLUE,
        markersize=6.2,
        elinewidth=1.3,
        capsize=2.3,
        label="ds004504 GroupKFold-5",
        zorder=4,
    )
    ax.errorbar(
        r45_m,
        y_pos - off,
        xerr=r45_s,
        fmt="o",
        color=OI_VERMILION,
        markersize=6.2,
        elinewidth=1.3,
        capsize=2.3,
        label="ds004504 random (leaked)",
        zorder=4,
    )
    ax.errorbar(
        g39_m,
        y_pos + off,
        xerr=g39_s,
        fmt="s",
        color=OI_GREEN,
        markersize=5.4,
        elinewidth=1.3,
        capsize=2.3,
        label="ds003969 GroupKFold-5",
        zorder=4,
    )
    ax.errorbar(
        r39_m,
        y_pos + off,
        xerr=r39_s,
        fmt="s",
        color=OI_ORANGE,
        markersize=5.4,
        elinewidth=1.3,
        capsize=2.3,
        label="ds003969 random (leaked)",
        zorder=4,
    )

    label_bbox = {
        "boxstyle": "square,pad=0.06",
        "facecolor": "#FFFFFF",
        "edgecolor": "none",
        "alpha": 0.85,
    }
    for yi in range(len(models)):
        ax.text(
            g45_m[yi] - g45_s[yi] - 0.014,
            yi - off,
            f"{g45_m[yi]:.2f}",
            ha="right",
            va="center",
            fontsize=6.1,
            color=OI_BLUE,
            fontweight="bold",
            bbox=label_bbox,
        )
        ax.text(
            r45_m[yi] + r45_s[yi] + 0.014,
            yi - off,
            f"{r45_m[yi]:.2f}",
            ha="left",
            va="center",
            fontsize=6.1,
            color=OI_VERMILION,
            fontweight="bold",
            bbox=label_bbox,
        )
        ax.text(
            g39_m[yi] - g39_s[yi] - 0.014,
            yi + off,
            f"{g39_m[yi]:.2f}",
            ha="right",
            va="center",
            fontsize=5.9,
            color=OI_GREEN,
            bbox=label_bbox,
        )
        ax.text(
            r39_m[yi] + r39_s[yi] + 0.014,
            yi + off,
            f"{r39_m[yi]:.2f}",
            ha="left",
            va="center",
            fontsize=5.9,
            color="#9A6B00",
            bbox=label_bbox,
        )

    ax.text(
        1.0 / 3.0,
        3.53,
        "3-cls\n0.33",
        fontsize=5.6,
        color=OI_BLUE,
        ha="center",
        va="bottom",
        bbox=label_bbox,
    )
    ax.text(
        0.50,
        3.53,
        "2-cls\n0.50",
        fontsize=5.6,
        color=OI_GREEN,
        ha="center",
        va="bottom",
        bbox=label_bbox,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_SHORT[m] for m in models], fontsize=7.5)
    ax.set_ylim(-0.55, 3.68)
    ax.invert_yaxis()
    ax.set_xlim(0.24, 1.04)
    ax.set_xlabel("Balanced accuracy (mean ± 1 SD, 3 seeds)", fontsize=8.0, color=OI_SLATE)
    ax.set_title(
        "A. Split Leakage & Rank Inversion\n(ds004504 3-class & ds003969)",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.text(
        0.50,
        1.012,
        "ds004504 rank flips: EEGNet #1 → #3, BandPower #4 → #1",
        transform=ax.transAxes,
        fontsize=6.0,
        color=OI_MUTED,
        ha="center",
        va="bottom",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.35,
    )


def _plot_panel_b(ax: Any, summary: dict[str, Any]) -> None:
    """Proper Test NLL before -> after val-only temperature scaling (ds004504 GroupKFold-5)."""
    _style_axis(ax, grid_axis="x")

    t3 = summary["datasets"]["ds004504"]["tasks"]["3class"]["protocols"]["groupkfold_5"]
    tb = summary["datasets"]["ds004504"]["tasks"]["ad_vs_cn"]["protocols"]["groupkfold_5"]

    models = list(MODEL_ORDER)
    y_pos = np.arange(len(models), dtype=float)
    off = 0.16

    def _extract_ts(task_dict: dict[str, Any], field: str) -> tuple[list[float], list[float]]:
        means = [
            task_dict[m]["calibration_oof"]["per_fold_temperature_scaling"][field]["mean"]
            for m in models
        ]
        stds = [
            task_dict[m]["calibration_oof"]["per_fold_temperature_scaling"][field]["std"]
            for m in models
        ]
        return means, stds

    n3_bef_m, n3_bef_s = _extract_ts(t3, "test_nll_before")
    n3_aft_m, n3_aft_s = _extract_ts(t3, "test_nll_after")
    nb_bef_m, nb_bef_s = _extract_ts(tb, "test_nll_before")
    nb_aft_m, nb_aft_s = _extract_ts(tb, "test_nll_after")

    for yi in range(len(models)):
        ax.plot(
            [n3_aft_m[yi], n3_bef_m[yi]],
            [yi - off, yi - off],
            color="#94A3B8",
            linewidth=1.7,
            zorder=2,
        )
        ax.plot(
            [nb_aft_m[yi], nb_bef_m[yi]],
            [yi + off, yi + off],
            color="#CBD5E1",
            linewidth=1.7,
            zorder=2,
        )

    ax.errorbar(
        n3_bef_m,
        y_pos - off,
        xerr=n3_bef_s,
        fmt="o",
        color=OI_VERMILION,
        markersize=6.2,
        elinewidth=1.3,
        capsize=2.3,
        label="3-class uncalibrated",
        zorder=4,
    )
    ax.errorbar(
        n3_aft_m,
        y_pos - off,
        xerr=n3_aft_s,
        fmt="o",
        color=OI_BLUE,
        markersize=6.2,
        elinewidth=1.3,
        capsize=2.3,
        label="3-class after val-only T*",
        zorder=4,
    )
    ax.errorbar(
        nb_bef_m,
        y_pos + off,
        xerr=nb_bef_s,
        fmt="s",
        color=OI_ORANGE,
        markersize=5.4,
        elinewidth=1.3,
        capsize=2.3,
        label="AD vs CN uncalibrated",
        zorder=4,
    )
    ax.errorbar(
        nb_aft_m,
        y_pos + off,
        xerr=nb_aft_s,
        fmt="s",
        color=OI_GREEN,
        markersize=5.4,
        elinewidth=1.3,
        capsize=2.3,
        label="AD vs CN after val-only T*",
        zorder=4,
    )

    label_bbox = {
        "boxstyle": "square,pad=0.08",
        "facecolor": "#FFFFFF",
        "edgecolor": "none",
        "alpha": 0.92,
    }
    for yi in range(len(models)):
        ax.text(
            n3_aft_m[yi] - n3_aft_s[yi] - 0.025,
            yi - off,
            f"{n3_aft_m[yi]:.2f}",
            ha="right",
            va="center",
            fontsize=5.9,
            color=OI_BLUE,
            fontweight="bold",
            bbox=label_bbox,
        )
        ax.text(
            n3_bef_m[yi] + n3_bef_s[yi] + 0.025,
            yi - off,
            f"{n3_bef_m[yi]:.2f}",
            ha="left",
            va="center",
            fontsize=5.9,
            color=OI_VERMILION,
            fontweight="bold",
            bbox=label_bbox,
        )
        ax.text(
            nb_aft_m[yi] - nb_aft_s[yi] - 0.025,
            yi + off,
            f"{nb_aft_m[yi]:.2f}",
            ha="right",
            va="center",
            fontsize=5.7,
            color=OI_GREEN,
            bbox=label_bbox,
        )
        ax.text(
            nb_bef_m[yi] + nb_bef_s[yi] + 0.025,
            yi + off,
            f"{nb_bef_m[yi]:.2f}",
            ha="left",
            va="center",
            fontsize=5.7,
            color="#9A6B00",
            bbox=label_bbox,
        )

    ax.axvline(
        float(np.log(3.0)), color=OI_BLUE, linestyle=":", linewidth=0.95, alpha=0.6, zorder=1
    )
    ax.axvline(
        float(np.log(2.0)), color=OI_GREEN, linestyle="--", linewidth=0.95, alpha=0.6, zorder=1
    )
    ax.text(
        float(np.log(3.0)),
        3.53,
        "ln 3",
        fontsize=5.6,
        color=OI_BLUE,
        ha="center",
        va="bottom",
        bbox=label_bbox,
    )
    ax.text(
        float(np.log(2.0)),
        3.53,
        "ln 2",
        fontsize=5.6,
        color=OI_GREEN,
        ha="center",
        va="bottom",
        bbox=label_bbox,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_SHORT[m] for m in models], fontsize=7.5)
    ax.set_ylim(-0.55, 3.68)
    ax.invert_yaxis()
    ax.set_xlim(0.26, 2.02)
    ax.set_xlabel("Held-out Test NLL (lower is better; ±1 SD)", fontsize=8.0, color=OI_SLATE)
    ax.set_title(
        "B. Temperature Scaling Improves Test NLL\n(ds004504 GroupKFold-5; val-only T*)",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.text(
        0.50,
        1.012,
        "Single-label patients: prefer NLL / Brier over per-subject ECE",
        transform=ax.transAxes,
        fontsize=5.9,
        color=OI_MUTED,
        ha="center",
        va="bottom",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.35,
    )


def _plot_panel_c(ax: Any, summary: dict[str, Any]) -> None:
    """Real-EEG OOD detection across 9 benchmark shift/feature pairs (dot-whisker +-1 SD)."""
    _style_axis(ax, grid_axis="x")

    ood = summary["ood_benchmarks"]
    cog = ood["same_hardware_cognitive_context_ood_ds006110"]["targets"]
    cross_3969 = ood["cross_dataset_hardware_shift_control"]["ds004504_id_vs_ds003969_ood"]
    cross_6110 = ood["cross_dataset_hardware_shift_control"]["ds004504_id_vs_ds006110_ood"]
    clin = ood["same_hardware_clinical_ood_ds004504"]

    regimes = [
        ("Video EO (logBP)", cog["video_ses01_eyes_open"]["log_bandpower"]),
        (
            "ses-02 cross-day /\npsilocybin (logBP)",
            cog["resting_state_ses02_psilocybin"]["log_bandpower"],
        ),
        ("Music (logBP)", cog["first_music_ses01"]["log_bandpower"]),
        ("Meditation (logBP)", cog["guided_meditation_ses01"]["log_bandpower"]),
        ("ds003969 (logBP)", cross_3969["log_bandpower"]),
        ("ds003969 (raw V)", cross_3969["raw_volt_spatial_energies"]),
        ("ds006110 (logBP)", cross_6110["log_bandpower"]),
        ("FTD (logBP)", clin["log_bandpower"]),
        ("FTD (logCov)", clin["log_cov_tangent"]),
    ]

    labels = [r[0] for r in regimes]
    y_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.45, 5.45, 6.45, 7.9, 8.9])
    off = 0.21

    def _vals(scorer: str) -> tuple[list[float], list[float]]:
        means = [r[1][scorer]["auroc"]["mean"] for r in regimes]
        stds = [r[1][scorer]["auroc"]["std"] for r in regimes]
        return means, stds

    maha_m, maha_s = _vals("mahalanobis_ledoit_wolf")
    knn_raw_m, knn_raw_s = _vals("knn_l2_raw")
    knn_norm_m, knn_norm_s = _vals("knn_l2_norm")

    ax.axvline(0.50, color=OI_MUTED, linestyle="--", linewidth=0.95, zorder=1)
    ax.errorbar(
        maha_m,
        y_pos - off,
        xerr=maha_s,
        fmt="o",
        color=OI_BLUE,
        markersize=4.9,
        elinewidth=1.15,
        capsize=2.0,
        label="Mahalanobis (LW)",
        zorder=4,
    )
    ax.errorbar(
        knn_raw_m,
        y_pos,
        xerr=knn_raw_s,
        fmt="s",
        color=OI_GREEN,
        markersize=4.4,
        elinewidth=1.15,
        capsize=2.0,
        label="kNN (raw L2)",
        zorder=4,
    )
    ax.errorbar(
        knn_norm_m,
        y_pos + off,
        xerr=knn_norm_s,
        fmt="D",
        color=OI_PURPLE,
        markersize=4.1,
        elinewidth=1.15,
        capsize=2.0,
        label="kNN (unit-norm)",
        zorder=4,
    )

    # Compact grouped ID headers sitting in the breathing space above each block
    for y_hdr, hdr in (
        (-0.54, "ID: ds006110 rest ses-01"),
        (3.88, "ID: ds004504 (cross-dataset)"),
        (7.32, "ID: ds004504 AD+CN (clinical)"),
    ):
        ax.text(
            0.095,
            y_hdr,
            hdr,
            fontsize=5.6,
            color=OI_MUTED,
            style="italic",
            ha="left",
            va="bottom",
            zorder=5,
        )

    # Light group separator lines between the 3 OOD regimes
    ax.axhline(3.52, color="#CBD5E1", linestyle="-", linewidth=0.7, zorder=1)
    ax.axhline(6.98, color="#CBD5E1", linestyle="-", linewidth=0.7, zorder=1)

    # Right-aligned bold blue LW AUROC column matching benchmark_overview.png Panel D
    ax.text(
        1.075,
        -0.54,
        "LW",
        transform=ax.get_yaxis_transform(),
        fontsize=6.4,
        fontweight="bold",
        color=OI_BLUE,
        ha="right",
        va="bottom",
        clip_on=False,
    )
    for yi, m_val in zip(y_pos, maha_m, strict=True):
        ax.text(
            1.075,
            yi,
            f"{m_val:.2f}",
            transform=ax.get_yaxis_transform(),
            fontsize=6.2,
            fontweight="bold",
            color=OI_BLUE,
            ha="right",
            va="center",
            clip_on=False,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.set_ylim(-0.82, 9.42)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 1.02)
    ax.set_xlabel("OOD AUROC (mean ± 1 SD, 15 seed-folds)", fontsize=8.0, color=OI_SLATE)
    ax.set_title(
        "C. Real-EEG OOD Detection\n(9 shift / feature pairs)",
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.text(
        0.50,
        1.012,
        "Dashed line = chance (0.50); higher means better OOD separation",
        transform=ax.transAxes,
        fontsize=5.8,
        color=OI_MUTED,
        ha="center",
        va="bottom",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.20),
        ncol=3,
        frameon=False,
        fontsize=6.3,
        columnspacing=0.75,
        handletextpad=0.32,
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
        figsize=(15.4, 5.6),
        gridspec_kw={"width_ratios": [1.06, 1.06, 1.12], "wspace": 0.43},
    )

    _plot_panel_a(axes[0], summary)
    _plot_panel_b(axes[1], summary)
    _plot_panel_c(axes[2], summary)

    fig.suptitle(
        "eeg-leakguard v0.2.1 — OpenNeuro EEG Validation Summary (N = 116 participants)",
        fontsize=11.6,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    n45_ep = int(summary["datasets"]["ds004504"]["tasks"]["3class"]["n_epochs_kept"])
    n39_ep = int(summary["datasets"]["ds003969"]["n_epochs_kept"])
    n61_ep = int(summary["datasets"]["ds006110"]["n_epochs_kept"])
    fig.text(
        0.5,
        0.025,
        f"OpenNeuro CC0: ds004504 v1.0.9 (N = 88, {n45_ep:,} epochs) · "
        f"ds003969 v1.0.0 (N = 16, {n39_ep:,} epochs) · "
        f"ds006110 v1.2.2 (N = 12, {n61_ep:,} epochs)  |  "
        "1–45 Hz bandpass, CAR, 128 Hz, 4 s windows (50% overlap)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=OI_MUTED,
    )
    fig.subplots_adjust(left=0.072, right=0.955, top=0.815, bottom=0.255)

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
