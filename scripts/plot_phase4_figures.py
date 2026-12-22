"""Generate 3 publication-ready Phase 4.5 PNG figures from reports/phase4_3match_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase4_3match_results.json"
OUT_DIR = ROOT / "reports/figures/phase4"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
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


def plot_fig1_dropout_asymmetry(data: dict, out_path: Path) -> None:
    """Random vs Edge dropout: KM ARI and Width bias vs empirical drop % (G1+G2 -> G3)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    variant_styles = [
        ("full_raw", "full_raw (8 feat)", C_BLUE, "-"),
        ("shape_only", "shape_only (7 feat)", C_GREEN, "--"),
        ("full_savgol", "full_savgol (8 feat)", C_PURPLE, ":"),
    ]
    for v_key, v_label, color, ls in variant_styles:
        rows = data["masking_g12_to_g3"][v_key]
        rand = [r for r in rows if r["kind"] == "random_dropout"]
        edge = [r for r in rows if r["kind"] == "touchline_dropout"]
        rand.sort(key=lambda r: r["empirical_dropout_pct"])
        edge.sort(key=lambda r: r["empirical_dropout_pct"])

        rx = [r["empirical_dropout_pct"] for r in rand]
        ex = [r["empirical_dropout_pct"] for r in edge]

        ax_l.plot(
            rx,
            [r["kmeans_ari"] for r in rand],
            color=color,
            linestyle=ls,
            marker="o",
            markersize=5.5,
            linewidth=1.7,
            label=f"Random — {v_label}",
        )
        ax_l.plot(
            ex,
            [r["kmeans_ari"] for r in edge],
            color=color,
            linestyle=ls,
            marker="^",
            markersize=6.2,
            markerfacecolor="white",
            markeredgewidth=1.6,
            linewidth=1.7,
            label=f"Edge (|y|) — {v_label}",
        )

        # Width bias (identical across variants on paired shapes, still show clean random vs edge)
        if v_key == "full_raw":
            ax_r.plot(
                rx,
                [r["shape_bias"]["width_trimmed"] for r in rand],
                color=C_BLUE,
                marker="o",
                markersize=6,
                linewidth=2.0,
                label="Random dropout",
            )
            ax_r.plot(
                ex,
                [r["shape_bias"]["width_trimmed"] for r in edge],
                color=C_ORANGE,
                marker="^",
                markersize=6.5,
                linewidth=2.0,
                label="Touchline/edge dropout (|y|)",
            )

    ax_l.set_xlabel("Empirical outfield player dropout (%)")
    ax_l.set_ylabel("K-Means ARI (vs unmasked G3)")
    ax_l.set_title("A. Tactical-State Recovery (K-Means ARI)")
    ax_l.set_ylim(0.0, 1.05)
    ax_l.legend(fontsize=7.6, frameon=True, loc="lower left")

    ax_r.axhline(0.0, color=C_GRAY, linewidth=0.9, linestyle="-")
    ax_r.set_xlabel("Empirical outfield player dropout (%)")
    ax_r.set_ylabel("Signed bias in width_trimmed (m)")
    ax_r.set_title("B. Width Shrinkage Bias (p5–p95 Span)")
    ax_r.legend(fontsize=8.6, frameon=True, loc="lower left")

    fig.suptitle(
        "Unseen Cross-Schema Transfer (G1+G2 CSV → Degraded G3 EPTS): Random vs. Edge Dropout (H4)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_entropy_vs_mahalanobis(data: dict, out_path: Path) -> None:
    """Side-by-side comparison of GMM dH vs min-Mahalanobis ddM across key conditions."""
    focus = ["rand_20", "edge_18m", "noise_0.5m", "noise_1.0m", "noise_2.0m"]
    focus_labels = ["rand\n20%", "edge\n18 m", "noise\n0.5 m", "noise\n1.0 m", "noise\n2.0 m"]
    variants = [
        ("full_raw", "full_raw (8 feat)", C_BLUE),
        ("shape_only", "shape_only (7 feat)", C_GREEN),
        ("full_savgol", "full_savgol (8 feat)", C_ORANGE),
    ]

    x = np.arange(len(focus))
    bar_w = 0.25

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for i, (v_key, v_label, color) in enumerate(variants):
        by_cond = {r["condition"]: r for r in data["masking_g12_to_g3"][v_key]}
        dh = [by_cond[c]["entropy_delta"] for c in focus]
        ddm = [by_cond[c]["mahalanobis_delta"] for c in focus]
        offset = (i - 1) * bar_w

        ax_l.bar(
            x + offset,
            dh,
            width=bar_w,
            color=color,
            label=v_label,
            edgecolor="white",
            linewidth=0.6,
        )
        ax_r.bar(
            x + offset,
            ddm,
            width=bar_w,
            color=color,
            label=v_label,
            edgecolor="white",
            linewidth=0.6,
        )

    ax_l.axhline(0.0, color=C_GRAY, linewidth=1.0)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(focus_labels)
    ax_l.set_ylabel("Δ Mean GMM predictive entropy (dH, nats)")
    ax_l.set_title("A. GMM Predictive Entropy Change (Negative = Overconfident)")
    ax_l.legend(fontsize=8.2, frameon=True, loc="lower left")

    ax_r.axhline(0.0, color=C_GRAY, linewidth=1.0)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(focus_labels)
    ax_r.set_ylabel("Δ Mean min-Mahalanobis distance (ddM)")
    ax_r.set_title("B. Min-GMM Mahalanobis Distance Change (OOD Shift)")
    ax_r.set_yscale("symlog", linthresh=1.0)
    ax_r.legend(fontsize=8.2, frameon=True, loc="upper left")

    fig.suptitle(
        "Uncertainty Miscalibration vs. OOD Shift Detection (G1+G2 → Degraded G3 EPTS, H6)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_lomo_stability(data: dict, out_path: Path) -> None:
    """Leave-one-match-out train vs test silhouette scores (K-Means & GMM)."""
    splits = ["G1+G2->G3", "G1+G3->G2", "G2+G3->G1"]
    split_labels = [
        "G1+G2 → G3\n(EPTS held out)",
        "G1+G3 → G2\n(CSV held out)",
        "G2+G3 → G1\n(CSV held out)",
    ]
    variants = [
        ("full_raw", "full_raw (8 feat)"),
        ("shape_only", "shape_only (7 feat)"),
        ("full_savgol", "full_savgol (8 feat)"),
    ]

    x = np.arange(len(splits))
    bar_w = 0.20

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), sharey=True)
    for ax, (v_key, v_title) in zip(axes, variants, strict=True):
        by_split = {e["split"]: e for e in data["lomo"][v_key]}
        km_tr = [by_split[s]["train_kmeans_silhouette"] for s in splits]
        km_te = [by_split[s]["test_kmeans_silhouette"] for s in splits]
        gm_tr = [by_split[s]["train_gmm_silhouette"] for s in splits]
        gm_te = [by_split[s]["test_gmm_silhouette"] for s in splits]

        b1 = ax.bar(x - 1.5 * bar_w, km_tr, width=bar_w, color=C_BLUE, label="KM train")
        b2 = ax.bar(x - 0.5 * bar_w, km_te, width=bar_w, color="#66A9D2", label="KM test")
        b3 = ax.bar(x + 0.5 * bar_w, gm_tr, width=bar_w, color=C_ORANGE, label="GMM train")
        b4 = ax.bar(x + 1.5 * bar_w, gm_te, width=bar_w, color="#EFA070", label="GMM test")

        for bars in (b1, b2, b3, b4):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.005,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(split_labels, fontsize=8.3)
        ax.set_title(v_title)
        ax.set_ylim(0.0, 0.34)
        if ax is axes[0]:
            ax.set_ylabel("Silhouette score (k = 4)")
            ax.legend(fontsize=7.8, frameon=True, loc="upper right", ncol=2)

    fig.suptitle(
        "Leave-One-Match-Out (LOMO) Cluster Stability: Train vs. Held-Out Silhouette (k = 4)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    f1 = OUT_DIR / "fig1_dropout_asymmetry.png"
    f2 = OUT_DIR / "fig2_entropy_vs_mahalanobis.png"
    f3 = OUT_DIR / "fig3_lomo_stability.png"

    plot_fig1_dropout_asymmetry(data, f1)
    plot_fig2_entropy_vs_mahalanobis(data, f2)
    plot_fig3_lomo_stability(data, f3)

    for fp in (f1, f2, f3):
        print(f"Wrote {fp.relative_to(ROOT)} ({fp.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
