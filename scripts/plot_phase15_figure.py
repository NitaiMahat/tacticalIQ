"""Generate Phase 15 publication figure (fig10): temporal model vs const_vel & calibration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "reports/phase15_temporal_eval.json"
OUTPUT_PNG = ROOT / "reports/figures/phase15/fig10_temporal_model_vs_const_vel.png"

# Okabe-Ito colorblind-safe palette matching fig1-fig9
COL_UNIMP = "#999999"
COL_CV = "#E69F00"
COL_TM = "#0072B2"
COL_TM_POST = "#56B4E9"
COL_TM_SIG = "#009E73"
COL_ZERO = "#D55E00"


def main() -> None:
    data = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    sc = data["skillcorner_heldout_test"]["mean_across_3_test_matches"]
    g3_poly = data["metrica_g3_zero_shot_replay"]["camera_polygon"]["methods"]
    g3_edge = data["metrica_g3_zero_shot_replay"]["edge_18m"]["methods"]
    zb = data["observed_only_test_calibration"]["zero_anchor_baseline"]
    cb = data["observed_only_test_calibration"]["temporal_model_buckets"]

    suite_labels = [
        "SkillCorner\n(3 held-out)",
        "Metrica G3\ncamera_polygon",
        "Metrica G3\nedge_18m",
    ]
    suites = [sc, g3_poly, g3_edge]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.26, top=0.865, bottom=0.09, left=0.07, right=0.97)
    fig.suptitle(
        "Phase 15: Masked Temporal MLP (> 1.5 s Gaps) vs. Bounded const_vel (1.5 s) & Calibration",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "14/3/3 SkillCorner match split (OBSERVED-only training, zero EXTRAPOLATED leakage) "
        "| Zero-shot 10 Hz → 25 Hz transfer to Metrica G3 optical ground truth",
        ha="center",
        fontsize=8.6,
        color="#444444",
    )

    x = np.arange(len(suite_labels))
    w = 0.25

    # --- Panel A: > 1.5 s KM ARI (full_raw bars + shape_only diamonds) ---
    ax = axes[0, 0]
    for i, (mkey, lbl, col) in enumerate(
        [
            ("unimputed", "unimputed", COL_UNIMP),
            ("const_vel", "const_vel (1.5 s)", COL_CV),
            ("temporal_model", "const_vel + MLP (>1.5 s)", COL_TM),
        ]
    ):
        vals_full = [
            s[mkey]["clustering"]["full_raw"]["gt_1p5s_frames"]["kmeans_ari"] for s in suites
        ]
        vals_shap = [
            s[mkey]["clustering"]["shape_only"]["gt_1p5s_frames"]["kmeans_ari"] for s in suites
        ]
        pos = x + (i - 1) * w
        bars = ax.bar(
            pos, vals_full, width=w * 0.92, color=col, edgecolor="white", label=lbl, zorder=3
        )
        ax.scatter(
            pos,
            vals_shap,
            marker="D",
            s=28,
            color="black",
            facecolor="white",
            linewidth=1.1,
            zorder=4,
            label="shape_only (◇)" if i == 0 else None,
        )
        for b, v, vs in zip(bars, vals_full, vals_shap, strict=True):
            top = max(v, vs)
            ax.text(
                b.get_x() + b.get_width() / 2,
                top + 0.024,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if mkey == "temporal_model" else "normal",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(suite_labels)
    ax.set_ylabel("KM ARI (> 1.5 s frames)")
    ax.set_ylim(0.0, 0.87)
    ax.set_title("A. Multi-Second Tactical Recovery (full_raw bars)")
    ax.grid(axis="y", alpha=0.28, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.6, loc="upper right")

    # --- Panel B: > 1.5 s Role Flip Rate (%) annotated with ||Δc||₂ (m) ---
    ax = axes[0, 1]
    for i, (mkey, lbl, col) in enumerate(
        [
            ("unimputed", "unimputed", COL_UNIMP),
            ("const_vel", "const_vel (1.5 s)", COL_CV),
            ("temporal_model", "const_vel + MLP (>1.5 s)", COL_TM),
        ]
    ):
        flips = [s[mkey]["roles"]["gt_1p5s_frames"]["role_flip_rate_pct"] for s in suites]
        dcs = [s[mkey]["roles"]["gt_1p5s_frames"]["dc_norm_mean_m"] for s in suites]
        pos = x + (i - 1) * w
        bars = ax.bar(pos, flips, width=w * 0.92, color=col, edgecolor="white", label=lbl, zorder=3)
        for b, fl, dc in zip(bars, flips, dcs, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                fl + 1.0,
                f"{fl:.1f}%\n({dc:.1f}m)",
                ha="center",
                va="bottom",
                fontsize=6.6,
                linespacing=1.05,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(suite_labels)
    ax.set_ylabel("Still-Observed Role Flip Rate (%)")
    ax.set_ylim(0.0, 62.0)
    ax.set_title("B. Role Stability & Centroid Error ||Δc||₂ (> 1.5 s)")
    ax.grid(axis="y", alpha=0.28, zorder=0)

    # --- Panel C: Horizon displacement error & calibrated sigma (OBSERVED-only test) ---
    ax = axes[1, 0]
    h_keys = ["h_1.5_3.0s", "h_3.0_6.0s", "h_6.0_15.0s"]
    h_labels = ["1.5–3.0 s\n(n=2,367)", "3.0–6.0 s\n(n=2,993)", "6.0–15.0 s\n(n=6,640)"]
    xh = np.arange(len(h_keys))
    zero_r = [zb[k]["rmse_m"] for k in h_keys]
    mlp_r = [cb[k]["rmse_m"] for k in h_keys]
    sig_c = [cb[k]["mean_sigma_cal_m"] for k in h_keys]
    c90 = [cb[k]["cov90_cal"] for k in h_keys]
    rhos = [cb[k]["pearson_r_sigma_err"] for k in h_keys]

    b1 = ax.bar(
        xh - w,
        zero_r,
        width=w * 0.92,
        color=COL_ZERO,
        edgecolor="white",
        label="Zero-anchor hold",
        zorder=3,
    )
    b2 = ax.bar(
        xh, mlp_r, width=w * 0.92, color=COL_TM, edgecolor="white", label="MLP RMSE (m)", zorder=3
    )
    b3 = ax.bar(
        xh + w,
        sig_c,
        width=w * 0.92,
        color=COL_TM_SIG,
        edgecolor="white",
        label="Calibrated mean σ (m)",
        zorder=3,
    )
    for b, v in zip(b1, zero_r, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.35,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )
    for b, v in zip(b2, mlp_r, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.35,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )
    for b, v, cov, r in zip(b3, sig_c, c90, rhos, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2 + 0.03,
            v + 0.35,
            f"{v:.1f}\n(c90={cov:.2f})",
            ha="center",
            va="bottom",
            fontsize=6.4,
            linespacing=1.05,
        )
    ax.text(
        0.03,
        0.56,
        "Overall (n=12,000):\n"
        f"RMSE: {cb['overall_1.5_15s']['rmse_m']:.2f} m (vs. {zb['overall_1.5_15s']['rmse_m']:.2f} m)\n"
        f"r(σ,‖e‖)={cb['overall_1.5_15s']['pearson_r_sigma_err']:.3f}, "
        f"ρ={cb['overall_1.5_15s']['spearman_rho_sigma_err']:.3f}\n"
        f"cov90: {cb['overall_1.5_15s']['cov90_raw']:.3f} → {cb['overall_1.5_15s']['cov90_cal']:.3f}",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fb", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks(xh)
    ax.set_xticklabels(h_labels)
    ax.set_ylabel("Meters (m)")
    ax.set_ylim(0.0, 24.5)
    ax.set_title("C. Horizon Error & Uncertainty Calibration (OBSERVED Test)")
    ax.grid(axis="y", alpha=0.28, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.4, loc="upper left")

    # --- Panel D: Uncertainty monitoring AUROC on > 1.5 s frames (full_raw) ---
    ax = axes[1, 1]
    wd = 0.19
    series_d = [
        ("unimputed", "auc_post", "unimputed AUC_post", COL_UNIMP),
        ("const_vel", "auc_post", "const_vel AUC_post", COL_CV),
        ("temporal_model", "auc_post", "MLP naive AUC_post", COL_TM_POST),
        ("temporal_model", "auc_sigma_plus_miss", "MLP AUC_σ (miss + σ/10)", COL_TM_SIG),
    ]
    for i, (mkey, akey, lbl, col) in enumerate(series_d):
        vals = [s[mkey]["clustering"]["full_raw"]["gt_1p5s_frames"][akey] for s in suites]
        pos = x + (i - 1.5) * wd
        bars = ax.bar(pos, vals, width=wd * 0.92, color=col, edgecolor="white", label=lbl, zorder=3)
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.011,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if akey == "auc_sigma_plus_miss" else "normal",
            )
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(suite_labels)
    ax.set_ylabel("Error-Detection AUROC (full_raw)")
    ax.set_ylim(0.45, 0.90)
    ax.set_title("D. Provenance Monitoring: Naive AUC_post vs. AUC_σ (> 1.5 s)")
    ax.grid(axis="y", alpha=0.28, zorder=0)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.1, loc="upper left", ncol=2
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG.relative_to(ROOT)} ({OUTPUT_PNG.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
