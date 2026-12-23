"""Generate publication-ready Phase 9.5 PNG figure from reports/phase9_imputation_eval.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase9_imputation_eval.json"
OUT_DIR = ROOT / "reports/figures/phase9"

# Colorblind-safe Okabe-Ito palette (matches fig1-fig5)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 10.8,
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


def plot_fig6_imputation_recovery(data: dict, out_path: Path) -> None:
    """2×3 panel comparing unimputed, linear_interp, const_vel, and role_template."""
    res = data["results"]
    methods = ["unimputed", "linear_interp", "const_vel", "role_template"]
    short_names = ["Unimputed", "Linear\ninterp", "Const\nvel", "Role\ntemplate"]
    regimes = [
        ("edge_18m", f"edge_18m (|y| > 18 m, {res['edge_18m']['full_match_dropout_pct']:.1f}%)"),
        (
            "camera_polygon",
            f"Camera polygon (10 Hz, {res['camera_polygon']['full_match_dropout_pct']:.1f}%)",
        ),
    ]

    x = np.arange(len(methods))
    bar_w = 0.36
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6))

    for row_i, (reg_key, reg_label) in enumerate(regimes):
        rm = res[reg_key]["methods"]
        fills = [rm[m]["filled_eval_pct"] for m in methods]
        xtick_labels = [f"{nm}\n({fl:.1f}%)" for nm, fl in zip(short_names, fills, strict=True)]

        ax_a, ax_b, ax_c = axes[row_i]

        # --- Col A: KM ARI (full_raw & shape_only) ---
        fr_ari = [rm[m]["clustering"]["full_raw"]["kmeans_ari"] for m in methods]
        so_ari = [rm[m]["clustering"]["shape_only"]["kmeans_ari"] for m in methods]
        b1 = ax_a.bar(
            x - bar_w / 2,
            fr_ari,
            width=bar_w,
            color=C_BLUE,
            edgecolor="white",
            linewidth=0.6,
            label="full_raw (8 feat)",
        )
        b2 = ax_a.bar(
            x + bar_w / 2,
            so_ari,
            width=bar_w,
            color=C_GREEN,
            edgecolor="white",
            linewidth=0.6,
            label="shape_only (7 feat)",
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_a.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold",
                )
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(xtick_labels, fontsize=8.0)
        ax_a.set_ylabel(f"{reg_label}\n\nKM ARI (vs clean G3)", fontsize=9.0)
        ax_a.set_ylim(0.0, 0.52)
        if row_i == 0:
            ax_a.set_title("A. Tactical-State Recovery (KM ARI vs Fill %)")
            ax_a.legend(fontsize=8.0, frameon=True, loc="upper left")

        # --- Col B: Hungarian Role Flip Rate (%) ---
        flips = [rm[m]["roles"]["role_flip_rate_pct"] for m in methods]
        colors_b = [C_GRAY, C_BLUE, C_GREEN, C_ORANGE]
        b_fl = ax_b.bar(
            x,
            flips,
            width=0.58,
            color=colors_b,
            edgecolor="white",
            linewidth=0.7,
        )
        for bar in b_fl:
            h = bar.get_height()
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(xtick_labels, fontsize=8.0)
        ax_b.set_ylabel("Role flip rate (%)")
        ax_b.set_ylim(0.0, 65.0)
        if row_i == 0:
            ax_b.set_title("B. Hungarian 10-Role Instability")

        # --- Col C: Uncertainty Blindness (AUC_post vs AUC_raw, full_raw) ---
        auc_post = [rm[m]["clustering"]["full_raw"]["auroc_missing_post_impute"] for m in methods]
        auc_raw = [rm[m]["clustering"]["full_raw"]["auroc_missing_raw_provenance"] for m in methods]
        bc1 = ax_c.bar(
            x - bar_w / 2,
            auc_post,
            width=bar_w,
            color=C_ORANGE,
            edgecolor="white",
            linewidth=0.6,
            label="AUC_post (missingness hidden)",
        )
        bc2 = ax_c.bar(
            x + bar_w / 2,
            auc_raw,
            width=bar_w,
            color=C_PURPLE,
            edgecolor="white",
            linewidth=0.6,
            label="AUC_raw (provenance kept)",
        )
        ax_c.axhline(0.5, color=C_GRAY, linewidth=1.1, linestyle="--", label="Chance (0.50)")
        for bars in (bc1, bc2):
            for bar in bars:
                h = bar.get_height()
                ax_c.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                )
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(xtick_labels, fontsize=8.0)
        ax_c.set_ylabel("AUROC (full_raw GMM errors)")
        ax_c.set_ylim(0.35, 1.06)
        if row_i == 0:
            ax_c.set_title("C. Uncertainty Blindness (AUC_post vs AUC_raw)")
            ax_c.legend(fontsize=7.4, frameon=True, loc="upper center", ncol=2)

    fig.suptitle(
        "Imputation Recovery vs. Uncertainty Blindness "
        "(Full Continuous 25 Hz G3 EPTS, G1+G2 Models, Seed = 42)",
        fontsize=12.0,
        fontweight="bold",
        y=1.015,
    )
    fig.text(
        0.5,
        -0.015,
        "Percentages in parentheses show evaluated missing player-frames filled. "
        "Note: role_template uses oracle clean eligibility (upper bound) yet suppresses "
        "shape_only dM_min (edge_18m: 5.35→1.82; camera_polygon: 5.30→2.44).",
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
    out_path = OUT_DIR / "fig6_imputation_recovery_vs_provenance.png"
    plot_fig6_imputation_recovery(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
