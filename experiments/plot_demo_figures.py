"""Generate the 3-panel publication-style overview figure from sample_audit_report.json.

Uses only Python stdlib, ``numpy``, and ``matplotlib`` (``Agg`` backend).
``matplotlib`` is strictly an offline plotting helper and is NOT a runtime
dependency of ``eeg-leakguard``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito palette on a clean white background.
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_SLATE = "#4D5560"
OI_LIGHT_GRID = "#E5E7EB"


def _configure_style() -> None:
    """Apply crisp, publication-grade light-theme typography."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "font.family": "DejaVu Sans",
            "grid.color": OI_LIGHT_GRID,
            "grid.linewidth": 0.7,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _load_report(path: Path) -> dict[str, Any]:
    """Load an RFC-8259 audit report JSON file using UTF-8 encoding."""
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_panel_a(ax: plt.Axes, curve: list[dict[str, Any]]) -> None:
    """Panel A: Guard-band sensitivity (affected test windows % vs surviving accuracy)."""
    guards = np.array([float(pt["guard_band"]) for pt in curve])
    guard_labels = [f"{g:.0f}s" for g in guards]
    affected_pct = np.array([100.0 * float(pt["fraction_affected_eval_windows"]) for pt in curve])
    surv_n = np.array([int(pt["n_surviving_eval_windows"]) for pt in curve])
    surv_acc = np.array([float(pt["surviving_accuracy"]) for pt in curve])
    x = np.arange(len(guards))

    ax.grid(axis="y", linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)

    bars = ax.bar(
        x,
        affected_pct,
        width=0.62,
        color=OI_SKY,
        alpha=0.52,
        edgecolor=OI_BLUE,
        linewidth=0.75,
        label="Affected test windows (%)",
        zorder=2,
    )
    for bar, pct, n_left in zip(bars, affected_pct, surv_n, strict=True):
        if 18.0 <= pct <= 25.0 or 45.0 <= pct <= 65.0:
            y_pos = pct - 2.2
            va = "top"
            color = "#0F172A"
        elif 25.0 < pct < 45.0:
            y_pos = 22.0
            va = "top"
            color = "#0F172A"
        else:
            y_pos = pct + 1.8
            va = "bottom"
            color = "#334155"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{pct:.0f}%\n(n={n_left})",
            ha="center",
            va=va,
            fontsize=6.0,
            color=color,
            linespacing=1.05,
        )

    ax.set_xlabel("Guard band (seconds)")
    ax.set_ylabel("Affected test windows (%)", color=OI_BLUE)
    ax.tick_params(axis="y", labelcolor=OI_BLUE)
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(guard_labels)
    ax.set_xlim(-0.55, len(guards) - 0.45)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#CBD5E1")
    ax2.plot(
        x,
        surv_acc,
        color=OI_VERMILION,
        marker="o",
        linewidth=2.0,
        markersize=5.2,
        label="Surviving accuracy (ridge)",
        zorder=4,
    )
    ax2.axhline(
        0.50,
        color=OI_SLATE,
        linestyle=":",
        linewidth=1.1,
        label="Chance (0.50)",
        zorder=1,
    )
    ax2.text(
        len(guards) - 0.48,
        0.508,
        "Chance (0.50)",
        ha="right",
        va="bottom",
        fontsize=6.3,
        color=OI_SLATE,
        zorder=5,
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.5, "alpha": 0.78},
    )
    ax2.set_ylabel("Surviving test accuracy", color=OI_VERMILION)
    ax2.tick_params(axis="y", labelcolor=OI_VERMILION)
    ax2.set_ylim(0.38, 0.90)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=1,
        fontsize=6.9,
        borderpad=0.35,
    )
    ax.set_title("A. Guard-Band Sensitivity (AR(1), 60/40)", loc="left", pad=10)


def _plot_panel_b(
    ax: plt.Axes,
    cal: dict[str, Any],
    cal_cfg: dict[str, Any],
) -> None:
    """Panel B: Per-subject ECE before & after val-only temperature scaling."""
    per_before = cal["per_subject_ece"]
    per_after = cal_cfg["per_subject_ece_after"]
    subjects = sorted(per_before.keys())
    labels = [s.replace("sub-", "") for s in subjects]
    x = np.arange(len(subjects))
    width = 0.36

    ece_before = np.array([float(per_before[s]["ece"]) for s in subjects])
    ece_after = np.array([float(per_after[s]) for s in subjects])

    ax.grid(axis="y", linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.bar(
        x - width / 2.0,
        ece_before,
        width=width,
        color=OI_VERMILION,
        alpha=0.82,
        label="Before scaling (T = 1.0)",
        zorder=3,
    )
    ts = cal["temperature_scaling"]
    t_star = float(ts["temperature"])
    ax.bar(
        x + width / 2.0,
        ece_after,
        width=width,
        color=OI_BLUE,
        alpha=0.82,
        label=f"After val-only T* = {t_star:.2f}",
        zorder=3,
    )

    # Reference lines explicitly distinguishing Before (T=1.0) vs After (T*).
    ax.axhline(
        float(cal["pooled_ece"]),
        color=OI_TEAL,
        linestyle="--",
        linewidth=1.2,
        label=f"Pooled Before (T=1.0): {cal['pooled_ece']:.3f}",
        zorder=4,
    )
    ax.axhline(
        float(ts["test_ece_after"]),
        color=OI_TEAL,
        linestyle=":",
        linewidth=1.2,
        alpha=0.9,
        label=f"Pooled After (T*): {ts['test_ece_after']:.3f}",
        zorder=4,
    )
    ax.axhline(
        float(cal["subject_macro_ece"]),
        color=OI_ORANGE,
        linestyle="-.",
        linewidth=1.3,
        label=f"Macro Before (T=1.0): {cal['subject_macro_ece']:.3f}",
        zorder=4,
    )
    ax.axhline(
        float(ts["test_subject_macro_ece_after"]),
        color=OI_ORANGE,
        linestyle=":",
        linewidth=1.2,
        alpha=0.9,
        label=f"Macro After (T*): {ts['test_subject_macro_ece_after']:.3f}",
        zorder=4,
    )

    # Visual divider between dominant (n=420/subj) and minority (n=60/subj) subjects.
    ax.axvline(1.5, color="#94A3B8", linestyle="-", linewidth=0.9, zorder=1)
    n_dom = cal_cfg.get("epochs_per_dominant_subject", 420)
    n_min = cal_cfg.get("epochs_per_minority_subject", 60)
    ax.text(
        0.5,
        0.505,
        f"Dom.\n(n={n_dom}/subj)",
        ha="center",
        va="top",
        fontsize=6.3,
        color=OI_SLATE,
    )
    ax.text(
        4.5,
        0.505,
        f"Minority (n={n_min}/subj, 30% epochs)",
        ha="center",
        va="top",
        fontsize=6.3,
        color=OI_SLATE,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_ylim(0.0, 0.52)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        fontsize=6.3,
        columnspacing=0.8,
        handlelength=1.6,
        borderpad=0.35,
    )
    ax.set_title("B. Subject-Level vs Pooled Calibration", loc="left", pad=10)


def _plot_panel_c(ax: plt.Axes, ood_rows: list[dict[str, Any]]) -> None:
    """Panel C: Grouped horizontal bars for AUROC and FPR@95TPR (p=140 > n=100)."""
    short_names = {
        "Mahalanobis (Ledoit-Wolf)": "Mahalanobis\n(Ledoit-Wolf)",
        "kNN (unit-norm L2/Cosine, k=10)": "kNN (unit-norm\nL2/Cosine, k=10)",
        "kNN (unnormalized L2, k=10)": "kNN (unnorm.\nL2, k=10)",
        "MSP (3-class logits, no fit)": "MSP (3-class\nlogits, no fit)",
    }
    # Display top-to-bottom in descending AUROC order.
    ordered = list(reversed(ood_rows))
    names = [short_names.get(r["label"], r["label"]) for r in ordered]
    auroc = np.array([float(r["auroc"]) for r in ordered])
    fpr95 = np.array([float(r["fpr_at_95_tpr"]) for r in ordered])

    y = np.arange(len(ordered))
    h = 0.34

    ax.grid(axis="x", linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    b1 = ax.barh(
        y + h / 2.0,
        auroc,
        height=h,
        color=OI_TEAL,
        alpha=0.88,
        label="AUROC (higher is better)",
        zorder=3,
    )
    b2 = ax.barh(
        y - h / 2.0,
        fpr95,
        height=h,
        color=OI_PURPLE,
        alpha=0.88,
        label="FPR@95TPR (lower is better)",
        zorder=3,
    )

    for bar, val in zip(b1, auroc, strict=True):
        ax.text(
            min(val + 0.015, 1.02),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=7.0,
            color="#1E293B",
        )
    for bar, val in zip(b2, fpr95, strict=True):
        ax.text(
            min(val + 0.015, 1.02),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=7.0,
            color="#1E293B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Metric value")
    ax.set_xlim(0.0, 1.15)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.21),
        ncol=1,
        fontsize=7.0,
        borderpad=0.35,
    )
    ax.set_title("C. Train-Only OOD (p = 140 > n = 100)", loc="left", pad=10)


def generate_overview_figure(report_path: Path, out_path: Path, *, dpi: int = 160) -> Path:
    """Render the 3-panel audit overview figure and return its output path."""
    _configure_style()
    report = _load_report(report_path)
    cfg = report["config"]
    eeg_cfg = cfg["synthetic_eeg_setup"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.6, 4.85),
        gridspec_kw={"width_ratios": [1.05, 1.15, 1.0], "wspace": 0.36},
    )

    _plot_panel_a(axes[0], report["overlap"]["guard_band_curve"])
    _plot_panel_b(axes[1], report["calibration"], cfg["calibration_cohort_summary"])
    _plot_panel_c(axes[2], cfg["ood_method_comparison"])

    fig.suptitle(
        "eeg-leakguard v0.1.0 — Synthetic EEG Audit Benchmark "
        f"(seed={cfg['seed']}, {eeg_cfg['sfreq_hz']:.0f} Hz, "
        f"data_source={cfg['data_source']})",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.28)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, format="png", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the 3-panel eeg-leakguard overview figure from a report JSON."
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("experiments/sample_audit_report.json"),
        help="Input audit_report.json path.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/assets/audit_overview.png"),
        help="Output PNG path.",
    )
    parser.add_argument("--dpi", type=int, default=160, help="Output DPI (default: 160).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out = generate_overview_figure(args.report, args.out, dpi=args.dpi)
    size_bytes = out.stat().st_size
    print(f"Wrote {out.as_posix()} ({size_bytes} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
