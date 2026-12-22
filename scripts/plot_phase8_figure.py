"""Generate publication-ready Phase 8.6 PNG figure from phase8_camera_polygon_replay.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase8_camera_polygon_replay.json"
OUT_DIR = ROOT / "reports/figures/phase8"

# Colorblind-safe Okabe-Ito palette (matches fig1-fig4)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )


def plot_fig5_camera_polygon_replay(data: dict, out_path: Path) -> None:
    """Three-panel comparison: camera_polygon vs edge_matched vs random_matched."""
    meta = data["metadata"]
    s = data["summary"]
    tau = meta["matched_edge_y_threshold_m"]

    cond_keys = ["camera_polygon", "edge_matched", "random_matched"]
    cond_labels = [
        "Camera polygon\n(real trapezoid)",
        f"Symmetric edge\n(|y| > {tau:.1f} m)",
        "Random\n(matched rate)",
    ]
    x = np.arange(len(cond_keys))
    bar_w = 0.34

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.4, 4.8))

    # --- Panel A: Team-State KM ARI (full_raw & shape_only) ---
    fr_m = [s[c]["clustering"]["full_raw"]["kmeans_ari"]["mean"] for c in cond_keys]
    fr_sd = [s[c]["clustering"]["full_raw"]["kmeans_ari"]["std"] for c in cond_keys]
    so_m = [s[c]["clustering"]["shape_only"]["kmeans_ari"]["mean"] for c in cond_keys]
    so_sd = [s[c]["clustering"]["shape_only"]["kmeans_ari"]["std"] for c in cond_keys]

    b_fr = ax_a.bar(
        x - bar_w / 2,
        fr_m,
        width=bar_w,
        yerr=fr_sd,
        capsize=3.5,
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="full_raw (8 feat)",
    )
    b_so = ax_a.bar(
        x + bar_w / 2,
        so_m,
        width=bar_w,
        yerr=so_sd,
        capsize=3.5,
        color=C_GREEN,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="shape_only (7 feat)",
    )
    for bars, sds in ((b_fr, fr_sd), (b_so, so_sd)):
        for bar, sd in zip(bars, sds, strict=True):
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                h + sd + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cond_labels, fontsize=8.8)
    ax_a.set_ylabel("K-Means ARI (vs unmasked G3)")
    ax_a.set_title("A. Tactical-State Recovery (KM ARI)")
    ax_a.set_ylim(0.0, 0.49)
    ax_a.legend(fontsize=8.2, frameon=True, loc="upper left")

    # --- Panel B: Centroid error (signed dy_world bias vs ||dc||_2 p95) ---
    dyw_m = [s[c]["roles"]["dy_world_bias_m"]["mean"] for c in cond_keys]
    dyw_sd = [s[c]["roles"]["dy_world_bias_m"]["std"] for c in cond_keys]
    p95_m = [s[c]["roles"]["dc_norm_p95_m"]["mean"] for c in cond_keys]
    p95_sd = [s[c]["roles"]["dc_norm_p95_m"]["std"] for c in cond_keys]

    b_dy = ax_b.bar(
        x - bar_w / 2,
        dyw_m,
        width=bar_w,
        yerr=dyw_sd,
        capsize=3.5,
        color=C_PURPLE,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="Signed dy_world bias",
    )
    b_p95 = ax_b.bar(
        x + bar_w / 2,
        p95_m,
        width=bar_w,
        yerr=p95_sd,
        capsize=3.5,
        color=C_ORANGE,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="‖Δc‖₂ 95th percentile",
    )
    ax_b.axhline(0.0, color=C_GRAY, linewidth=0.9)
    for bar, sd in zip(b_dy, dyw_sd, strict=True):
        h = bar.get_height()
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            h + sd + 0.5,
            f"{h:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    for bar, sd in zip(b_p95, p95_sd, strict=True):
        h = bar.get_height()
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            h + sd + 0.5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cond_labels, fontsize=8.8)
    ax_b.set_ylabel("Meters (m)")
    ax_b.set_title("B. Centroid Drift (World dy Bias vs. p95)")
    ax_b.set_ylim(-0.6, 25.0)
    ax_b.legend(fontsize=8.2, frameon=True, loc="upper right")

    # --- Panel C: Still-observed Hungarian role flip rate (%) ---
    flip_m = [s[c]["roles"]["role_flip_rate_pct"]["mean"] for c in cond_keys]
    flip_sd = [s[c]["roles"]["role_flip_rate_pct"]["std"] for c in cond_keys]
    bar_colors = [C_ORANGE, C_PURPLE, C_BLUE]

    b_fl = ax_c.bar(
        x,
        flip_m,
        width=0.54,
        yerr=flip_sd,
        capsize=4.0,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.7,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )
    for bar, sd, is_det in zip(b_fl, flip_sd, (False, True, False), strict=True):
        h = bar.get_height()
        suffix = " (det)" if is_det else ""
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            h + sd + 1.1,
            f"{h:.1f}%{suffix}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(cond_labels, fontsize=8.8)
    ax_c.set_ylabel("Role flip rate among still-observed players (%)")
    ax_c.set_title("C. Hungarian 10-Role Instability")
    ax_c.set_ylim(0.0, 53.0)

    drop_mean = s["camera_polygon"]["drop_pct"]["mean"]
    near_mean = s["camera_polygon"]["near_y_lt_0_drop_pct"]["mean"]
    far_mean = s["camera_polygon"]["far_y_ge_0_drop_pct"]["mean"]
    n_polys = meta["total_polygons_in_pool"]
    fig.suptitle(
        "Real SkillCorner Broadcast Camera-Polygon Replay vs. Matched Baselines "
        "(G1+G2 → Unseen G3 EPTS)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        f"Matched dropout ≈ {drop_mean:.2f}% (camera polygon: near y<0 {near_mean:.1f}% vs "
        f"far y≥0 {far_mean:.1f}%; {n_polys:,} real polygons). "
        "Error bars = ±1 SD across 5 seeds [42–46]; edge_matched is deterministic (SD = 0).",
        ha="center",
        fontsize=8.2,
        color=C_GRAY,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig5_real_camera_polygon_replay.png"
    plot_fig5_camera_polygon_replay(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
