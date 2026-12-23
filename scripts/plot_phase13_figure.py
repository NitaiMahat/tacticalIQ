"""Generate publication-ready Phase 13 PNG figure from phase13_skillcorner_20m.json."""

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
RESULTS_JSON = ROOT / "reports/phase13_skillcorner_20m.json"
OUT_DIR = ROOT / "reports/figures/phase13"

# Colorblind-safe Okabe-Ito palette (matches fig1-fig8)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_GRAY = "#666666"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.6,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )


def plot_fig9_skillcorner_20m(data: dict, out_path: Path) -> None:
    """Left: 16-phase missingness w/ match-level 95% CIs; Right: per-match paired recovery."""
    meta = data["metadata"]
    n_m = int(meta["n_matches_verified"])
    phases = sorted(
        data["phase_ci"],
        key=lambda r: float(r["missing_pct"]["mean"]),
        reverse=False,
    )
    per_match = data["per_match"]

    fig = plt.figure(figsize=(14.8, 6.4))
    gs = gridspec.GridSpec(1, 4, width_ratios=[2.35, 0.9, 0.9, 0.9], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_km = fig.add_subplot(gs[0, 1])
    ax_dc = fig.add_subplot(gs[0, 2])
    ax_auc = fig.add_subplot(gs[0, 3])

    # --- Panel A: 16-phase native missingness (%) with match-level 95% Student-t CIs ---
    y = np.arange(len(phases))
    means = [float(r["missing_pct"]["mean"]) for r in phases]
    ci_h = [float(r["missing_pct"]["ci95_half"] or 0.0) for r in phases]
    labels = [f"{r['poss']}  {r['phase']}" for r in phases]
    colors = [C_ORANGE if r["poss"] == "TIP" else C_BLUE for r in phases]

    bars = ax_a.barh(
        y,
        means,
        xerr=ci_h,
        height=0.72,
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        capsize=2.6,
        error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
    )
    for bar, m, ch, r in zip(bars, means, ci_h, phases, strict=True):
        bl = float(r["length_bias_m"]["mean"])
        ax_a.text(
            m + ch + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.1f}%  (b_L {bl:+.1f} m)",
            va="center",
            ha="left",
            fontsize=7.3,
            color="#222222",
        )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=8.3)
    ax_a.set_xlabel("Match-level mean native missingness % (±95% Student-t CI)")
    ax_a.set_title(f"A. Native Missingness by Tactical Phase (n = {n_m} Matches)")
    ax_a.set_xlim(0.0, 68.0)
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(
        handles=[
            Patch(facecolor=C_ORANGE, label="In possession (TIP)"),
            Patch(facecolor=C_BLUE, label="Out of possession (OTIP)"),
        ],
        fontsize=8.0,
        frameon=True,
        loc="lower right",
    )

    # --- Panel B: Paired per-match slope plots (detected_only vs const_vel 1.5 s) ---
    def _slope_panel(
        ax,
        det_vals: list[float],
        cv_vals: list[float],
        title: str,
        ylabel: str,
        *,
        ylim: tuple[float, float],
        x_labels: tuple[str, str] = ("detected\nonly", "const_vel\n1.5 s"),
        det_color: str = C_GRAY,
        cv_color: str = C_GREEN,
        fmt: str = ".3f",
    ) -> None:
        xs = np.array([0.0, 1.0])
        for dv, cv in zip(det_vals, cv_vals, strict=True):
            ax.plot(xs, [dv, cv], color="#aaaaaa", linewidth=0.9, alpha=0.72, zorder=1)
        ax.scatter(np.zeros(len(det_vals)), det_vals, color=det_color, s=26, alpha=0.82, zorder=2)
        ax.scatter(np.ones(len(cv_vals)), cv_vals, color=cv_color, s=26, alpha=0.82, zorder=2)
        dm, cm = float(np.mean(det_vals)), float(np.mean(cv_vals))
        ax.plot(xs, [dm, cm], color="#111111", linewidth=2.3, marker="D", markersize=6.2, zorder=3)
        b_box = {"facecolor": "white", "edgecolor": "none", "pad": 1.1, "alpha": 0.85}
        ax.text(
            0.0,
            dm + (ylim[1] - ylim[0]) * 0.04,
            f"{dm:{fmt}}",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            bbox=b_box,
            zorder=4,
        )
        ax.text(
            1.0,
            cm + (ylim[1] - ylim[0]) * 0.04,
            f"{cm:{fmt}}",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            bbox=b_box,
            zorder=4,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=8.2)
        ax.set_xlim(-0.32, 1.32)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.8)

    det_km = [float(m["variants"]["full_raw"]["det_km_ari"]) for m in per_match]
    cv_km = [float(m["variants"]["full_raw"]["cv_km_ari"]) for m in per_match]
    n_win = int(data["variants_ci"]["full_raw"]["n_matches_km_improved"])
    _slope_panel(
        ax_km,
        det_km,
        cv_km,
        f"B1. KM ARI ({n_win}/{n_m}↑)",
        "full_raw KM ARI",
        ylim=(0.15, 0.72),
    )

    det_dc = [float(m["dc_det_mean_m"]) for m in per_match]
    cv_dc = [float(m["dc_cv_mean_m"]) for m in per_match]
    _slope_panel(
        ax_dc,
        det_dc,
        cv_dc,
        "B2. Centroid Shift",
        "Mean ‖Δc‖₂ (m)",
        ylim=(2.5, 9.0),
        fmt=".2f",
    )

    cv_aucp = [float(m["variants"]["full_raw"]["cv_auc_post"]) for m in per_match]
    cv_aucdm = [float(m["variants"]["full_raw"]["cv_auc_dm"]) for m in per_match]
    _slope_panel(
        ax_auc,
        cv_aucp,
        cv_aucdm,
        "B3. Error Detection",
        "AUROC (const_vel)",
        ylim=(0.55, 0.88),
        x_labels=("AUC\n(miss_post)", "AUC\n(dM_min)"),
        det_color=C_ORANGE,
        cv_color=C_BLUE,
    )

    tot_frames = int(meta["total_1hz_team_frames"])
    fig.suptitle(
        f"SkillCorner Open Data Scale-Up (n = {n_m} A-League Matches, "
        f"{tot_frames:,} Camera-Present 1 Hz Team-Frames)",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        f"Panel A: match-level mean ± 95% Student-t CI (df={n_m - 1}). "
        "Panel B: thin lines = individual matches; bold black diamond line = corpus mean. "
        "EXTRAPOLATED reference is provider-estimated, not ground truth.",
        ha="center",
        fontsize=8.0,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.89, bottom=0.12)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig9_skillcorner_20m_cis.png"
    plot_fig9_skillcorner_20m(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
