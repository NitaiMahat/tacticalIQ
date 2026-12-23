"""Generate publication-ready Phase 11 PNG figure from phase11_robustness_bundle.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase11_robustness_bundle.json"
OUT_DIR = ROOT / "reports/figures/phase11"

# Colorblind-safe Okabe-Ito palette (matches fig1-fig7)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_GRAY = "#555555"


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


def plot_fig8_robustness(data: dict, out_path: Path) -> None:
    """Left: AR(1) noise (A1 KM ARI, A2 MAE_S); Right: 5-seed model-init variance (B)."""
    ar1 = data["ar1_noise_summary"]
    init_v = data["model_init_variance"]
    rhos = [0.0, 0.90, 0.98]
    rho_labels = ["ρ = 0.00\n(i.i.d.)", "ρ = 0.90\n(AR(1))", "ρ = 0.98\n(AR(1))"]
    x_r = np.arange(len(rhos))

    fig = plt.figure(figsize=(14.4, 6.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], hspace=0.42, wspace=0.26)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[:, 1])

    # --- A1: KM ARI vs AR(1) correlation rho ---
    styles = [
        ("full_raw", "full_raw", C_BLUE, "o"),
        ("full_savgol", "full_savgol", C_ORANGE, "s"),
        ("shape_only", "shape_only", C_GREEN, "^"),
    ]
    for v_key, v_lbl, color, marker in styles:
        for sigma, ls in ((0.5, "-"), (1.0, "--")):
            means = [
                float(ar1[v_key][f"s{sigma:.1f}_rho{r:.2f}"]["metrics"]["kmeans_ari"]["mean"])
                for r in rhos
            ]
            stds = [
                float(ar1[v_key][f"s{sigma:.1f}_rho{r:.2f}"]["metrics"]["kmeans_ari"]["std"])
                for r in rhos
            ]
            ax_a1.errorbar(
                x_r,
                means,
                yerr=stds,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5.6,
                capsize=3.0,
                linewidth=1.8,
                label=f"{v_lbl} (σ={sigma:.1f} m)",
            )
    ax_a1.set_xticks(x_r)
    ax_a1.set_xticklabels(rho_labels, fontsize=8.4)
    ax_a1.set_ylabel("KM ARI (vs clean G3)")
    ax_a1.set_title("A1. Tactical Recovery Under i.i.d. vs. AR(1) Position Jitter")
    ax_a1.set_ylim(-0.06, 1.32)
    ax_a1.legend(fontsize=7.0, frameon=True, loc="upper center", ncol=3)

    # --- A2: Speed MAE_S (m/s) vs AR(1) correlation rho ---
    end_offsets = {
        ("full_raw", 1.0): 0.35,
        ("full_savgol", 1.0): 0.85,
        ("full_raw", 0.5): 0.0,
        ("full_savgol", 0.5): -0.35,
    }
    for v_key, v_lbl, color, marker in styles[:2]:
        for sigma, ls in ((0.5, "-"), (1.0, "--")):
            means = [
                float(ar1[v_key][f"s{sigma:.1f}_rho{r:.2f}"]["metrics"]["mae_speed_ms"]["mean"])
                for r in rhos
            ]
            stds = [
                float(ar1[v_key][f"s{sigma:.1f}_rho{r:.2f}"]["metrics"]["mae_speed_ms"]["std"])
                for r in rhos
            ]
            ax_a2.errorbar(
                x_r,
                means,
                yerr=stds,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5.6,
                capsize=3.0,
                linewidth=1.8,
                label=f"{v_lbl} (σ={sigma:.1f} m)",
            )
            # Stagger end-point labels slightly so ρ=0.98 values never touch
            dy = end_offsets[(v_key, sigma)]
            ax_a2.text(
                x_r[-1] + 0.06,
                means[-1] + dy,
                f"{means[-1]:.2f}",
                va="center",
                ha="left",
                fontsize=7.2,
                fontweight="bold",
                color=color,
            )
    ax_a2.set_xticks(x_r)
    ax_a2.set_xticklabels(rho_labels, fontsize=8.4)
    ax_a2.set_ylabel("Mean speed MAE_S (m/s)")
    ax_a2.set_title("A2. Velocity-Noise Amplification Decay With Temporal Correlation")
    ax_a2.set_xlim(-0.15, 2.34)
    ax_a2.set_ylim(-0.5, 23.0)
    ax_a2.legend(fontsize=7.6, frameon=True, loc="upper right", ncol=2)

    # --- Panel B: Model-initialization variance (5 init seeds) ---
    groups = [
        ("full_raw", "km", "full_raw\nKM ARI"),
        ("shape_only", "km", "shape_only\nKM ARI"),
        ("full_raw", "gmm", "full_raw\nGMM ARI"),
        ("shape_only", "gmm", "shape_only\nGMM ARI"),
    ]
    x_b = np.arange(len(groups))
    bar_w = 0.36
    edge_m = [float(init_v[v]["summary"][f"edge_22m_{m}_ari"]["mean"]) for v, m, _ in groups]
    edge_sd = [float(init_v[v]["summary"][f"edge_22m_{m}_ari"]["std"]) for v, m, _ in groups]
    rand_m = [float(init_v[v]["summary"][f"rand_30_{m}_ari"]["mean"]) for v, m, _ in groups]
    rand_sd = [float(init_v[v]["summary"][f"rand_30_{m}_ari"]["std"]) for v, m, _ in groups]

    b1 = ax_b.bar(
        x_b - bar_w / 2,
        edge_m,
        width=bar_w,
        yerr=edge_sd,
        capsize=3.5,
        color=C_ORANGE,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="edge_22m (22.0% drop)",
    )
    b2 = ax_b.bar(
        x_b + bar_w / 2,
        rand_m,
        width=bar_w,
        yerr=rand_sd,
        capsize=3.5,
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        label="rand_30 (30.1% drop)",
    )
    for group_bars, sds in ((b1, edge_sd), (b2, rand_sd)):
        for bar, sd in zip(group_bars, sds, strict=True):
            h = bar.get_height()
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                h + sd + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    # Seed count annotations above each pair
    for i, (v, m, _) in enumerate(groups):
        n_ok = int(init_v[v]["summary"][f"n_seeds_{m}_edge_lt_rand"])
        y_top = max(edge_m[i] + edge_sd[i], rand_m[i] + rand_sd[i]) + 0.048
        ax_b.text(
            x_b[i],
            y_top,
            f"{n_ok}/5 edge<rand",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=C_GRAY,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, _, lbl in groups], fontsize=8.5)
    ax_b.set_ylabel("ARI (vs clean G3)")
    ax_b.set_title("B. Model-Initialization Variance (5 Train Seeds)")
    ax_b.set_ylim(0.0, 0.64)
    ax_b.legend(fontsize=8.2, frameon=True, loc="upper right")

    fig.suptitle(
        "Stage 1 Robustness Checks: Temporally Correlated Jitter & Model-Init Variance "
        "(G1+G2 → Unseen G3 EPTS)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "Panel A: n=3 noise seeds [42–44], fixed G1+G2 model (seed=42); AR(1) generated on full "
        "25 Hz timeline. Panel B: n=5 model-init seeds [42–46], fixed mask seed=42. Error bars = ±1 SD.",
        ha="center",
        fontsize=8.0,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.11)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig8_correlated_noise_and_init_var.png"
    plot_fig8_robustness(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
