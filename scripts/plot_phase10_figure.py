"""Generate publication-ready Phase 10.5 PNG figure from phase10_skillcorner_phases.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase10_skillcorner_phases.json"
OUT_DIR = ROOT / "reports/figures/phase10"

# Colorblind-safe Okabe-Ito palette (matches fig1-fig6)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_GRAY = "#666666"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.6,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )


def plot_fig7_phase_missingness(data: dict, out_path: Path) -> None:
    """Two-panel figure: 16-phase native missingness + detected_only vs const_vel recovery."""
    phases = sorted(
        data["phase_breakdown"],
        key=lambda r: float(r["mean_native_missing_pct"]),
        reverse=False,  # bottom -> top so highest sits at top
    )
    rec = data["recovery_vs_extrapolated_ref"]
    fill_pct = rec["const_vel"]["fill_pct"]

    fig = plt.figure(figsize=(14.4, 6.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.52, 1.0], hspace=0.40, wspace=0.28)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b_top = fig.add_subplot(gs[0, 1])
    ax_b_bot = fig.add_subplot(gs[1, 1], sharey=ax_b_top)

    # --- Panel A: Horizontal bar chart of all 16 TIP/OTIP phases ---
    y = np.arange(len(phases))
    vals = [float(r["mean_native_missing_pct"]) for r in phases]
    labels = [f"{r['poss']}  {r['phase']}" for r in phases]
    colors = [C_ORANGE if r["poss"] == "TIP" else C_BLUE for r in phases]

    bars = ax_a.barh(y, vals, height=0.72, color=colors, edgecolor="white", linewidth=0.6)
    for bar, r in zip(bars, phases, strict=True):
        w = bar.get_width()
        bl = float(r["length_bias_m"])
        ax_a.text(
            w + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%  (b_L {bl:+.1f} m)",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#222222",
        )

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=8.4)
    ax_a.set_xlabel("Mean native camera-exit missingness (% outfield players)")
    ax_a.set_title("A. Native Broadcast Missingness Across 16 Tactical Phases (2.6× Spread)")
    ax_a.set_xlim(0.0, 62.0)
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(
        handles=[
            Patch(facecolor=C_ORANGE, label="In possession (TIP)"),
            Patch(facecolor=C_BLUE, label="Out of possession (OTIP)"),
        ],
        fontsize=8.2,
        frameon=True,
        loc="lower right",
    )

    # --- Panel B: detected_only vs const_vel (1.5 s) across full_raw & shape_only ---
    metric_keys = [
        ("kmeans_ari", "KM\nARI"),
        ("gmm_ari", "GMM\nARI"),
        ("auroc_missing_post", "AUC\n(miss_post)"),
        ("auroc_mahalanobis", "AUC\n(dM_min)"),
    ]
    x = np.arange(len(metric_keys))
    bar_w = 0.36

    for ax, v_key, v_title in (
        (ax_b_top, "full_raw", "B1. Native Recovery — full_raw (8 feat)"),
        (ax_b_bot, "shape_only", "B2. Native Recovery — shape_only (7 feat)"),
    ):
        det_vals = [float(rec["detected_only"]["clustering"][v_key][k]) for k, _ in metric_keys]
        cv_vals = [float(rec["const_vel"]["clustering"][v_key][k]) for k, _ in metric_keys]
        b1 = ax.bar(
            x - bar_w / 2,
            det_vals,
            width=bar_w,
            color=C_GRAY,
            edgecolor="white",
            linewidth=0.6,
            label="detected_only (0.0% filled)",
        )
        b2 = ax.bar(
            x + bar_w / 2,
            cv_vals,
            width=bar_w,
            color=C_GREEN,
            edgecolor="white",
            linewidth=0.6,
            label=f"const_vel 1.5 s ({fill_pct:.1f}% filled)",
        )
        for group in (b1, b2):
            for bar in group:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.018,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=8.4)
        ax.set_ylabel("Score")
        ax.set_title(v_title, fontsize=10.2)
        ax.set_ylim(0.0, 0.94)
        if ax is ax_b_top:
            ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    fig.suptitle(
        "Domain-Label Validation on 3 SkillCorner A-League Matches "
        "(17,134 Camera-Present 1 Hz Team-Frames, Zero-Shot Metrica G1+G2 Models)",
        fontsize=11.6,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "b_L = trimmed pitch-length bias (detected_only − EXTRAPOLATED ref). "
        "Note: EXTRAPOLATED reference is provider-estimated, not ground truth; "
        "phases_of_play are SkillCorner Game Intelligence labels.",
        ha="center",
        fontsize=8.0,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.145, right=0.98, top=0.90, bottom=0.11)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig7_phase_missingness_and_const_vel.png"
    plot_fig7_phase_missingness(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
