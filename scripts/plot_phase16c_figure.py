"""Generate Phase 16C publication figure (fig12): end-to-end broadcast CV analytics & uncertainty."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "reports/phase16c_cv_downstream.json"
OUTPUT_PNG = ROOT / "reports/figures/phase16/fig12_phase16c_cv_end_to_end.png"

# Okabe-Ito colorblind-safe palette
COL_WHITE_TEAM = "#0072B2"
COL_LIME_TEAM = "#009E73"
COL_UNKNOWN = "#D55E00"
COL_CV = "#E69F00"
COL_REPROJ = "#CC79A7"
COL_DM = "#000000"


def main() -> None:
    d = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    ts25 = d["timeseries_25hz"]
    ts1 = d["timeseries_1hz"]
    ctrl = d["controlled_4s_dropout_test"]
    hq = d["homography_quality_summary"]
    zs = d["zeroshot_metrica_k4_transfer"]

    t25 = np.asarray(ts25["t_s"], dtype=np.float64)
    t1 = np.asarray(ts1["t_s"], dtype=np.float64)

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.865, bottom=0.09, left=0.07, right=0.93)
    fig.suptitle(
        "Phase 16C: End-to-End Broadcast CV Clip → Spatial Metrics, Zero-Shot State & Uncertainty",
        fontsize=12.4,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "sample_clip.mp4 (1920×1080, 25 fps, 30.0 s) | "
        f"Zero-shot Metrica G1+G2 k=4: dM_min med={zs['full_raw']['dm_min_median']:.2f} (full), "
        f"{zs['shape_only']['dm_min_median']:.2f} (shape) | "
        f"BALL_UNRESOLVED={hq['flag_counts']['BALL_UNRESOLVED']}/750 fr",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )

    # --- Panel A: Team centroid_x ± spread/2 over 30 s ---
    ax = axes[0, 0]
    ax.spines["right"].set_visible(False)
    cx_w = np.asarray(ts25["team_white_centroid_x"], dtype=np.float64)
    sp_w = np.asarray(ts25["team_white_spread"], dtype=np.float64)
    cx_l = np.asarray(ts25["team_lime_centroid_x"], dtype=np.float64)
    sp_l = np.asarray(ts25["team_lime_spread"], dtype=np.float64)
    ax.plot(t25, cx_w, color=COL_WHITE_TEAM, lw=2.0, label="team_white (W=45.5 m, sp=18.1 m)")
    ax.fill_between(t25, cx_w - 0.5 * sp_w, cx_w + 0.5 * sp_w, color=COL_WHITE_TEAM, alpha=0.14)
    ax.plot(t25, cx_l, color=COL_LIME_TEAM, lw=2.0, label="team_lime (W=33.4 m, sp=13.6 m)")
    ax.fill_between(t25, cx_l - 0.5 * sp_l, cx_l + 0.5 * sp_l, color=COL_LIME_TEAM, alpha=0.14)
    ax.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.7)
    ax.set_xlim(0, 30)
    ax.set_ylim(-28, 38)
    ax.set_xlabel("Clip Time (s)")
    ax.set_ylabel("World centroid_x ± spread/2 (m)")
    ax.set_title("A. Observed Team Position & Compactness (25 Hz)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.6, loc="upper right")

    # --- Panel B: Per-frame observed counts ---
    ax = axes[0, 1]
    ax.spines["right"].set_visible(False)
    nw = np.asarray(ts25["n_team_white"], dtype=np.float64)
    nl = np.asarray(ts25["n_team_lime"], dtype=np.float64)
    nu = np.asarray(ts25["n_unknown"], dtype=np.float64)
    ax.plot(
        t25, nw, color=COL_WHITE_TEAM, lw=1.4, alpha=0.9, label=f"team_white (mean {nw.mean():.2f})"
    )
    ax.plot(
        t25, nl, color=COL_LIME_TEAM, lw=1.4, alpha=0.9, label=f"team_lime (mean {nl.mean():.2f})"
    )
    ax.plot(
        t25,
        nu,
        color=COL_UNKNOWN,
        lw=1.3,
        alpha=0.85,
        label=f"unknown/ref/GK (mean {nu.mean():.2f})",
    )
    ax.axhline(11, color="#444444", ls="--", lw=0.9, alpha=0.7, label="11 players")
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.3, 15.2)
    ax.set_xlabel("Clip Time (s)")
    ax.set_ylabel("Observed Tracks per Frame")
    ax.set_title("B. Per-Frame Detected Counts (101 Raw ByteTrack Slots)")
    ax.grid(alpha=0.25)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=7.3,
        loc="lower right",
        ncol=2,
    )

    # --- Panel C: Frame-to-frame reproj_error_m (excl. Frame 0 anchor) + 1 Hz dM_min ---
    ax = axes[1, 0]
    rep = np.asarray(
        [np.nan if v is None else float(v) for v in ts25["reproj_error_m"]], dtype=np.float64
    )
    rep_plot = rep.copy()
    rep_plot[0] = np.nan  # Frame 0 is absolute circle anchor (0.365 m), noted in box
    l1 = ax.plot(
        t25,
        rep_plot * 100.0,
        color=COL_REPROJ,
        lw=1.0,
        alpha=0.85,
        label="Frame-to-frame reproj (cm)",
    )
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("Clip Time (s)")
    ax.set_ylabel("PyrLK Residual (cm, frames 1–749)", color=COL_REPROJ)
    ax.tick_params(axis="y", labelcolor=COL_REPROJ)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    dm_w = np.asarray(
        [np.nan if v is None else float(v) for v in ts1["team_white_dm_full"]], dtype=np.float64
    )
    dm_l = np.asarray(
        [np.nan if v is None else float(v) for v in ts1["team_lime_dm_full"]], dtype=np.float64
    )
    l2 = ax2.plot(
        t1, dm_w, "o-", color=COL_WHITE_TEAM, ms=3.5, lw=1.3, label="dM_min team_white (1 Hz)"
    )
    l3 = ax2.plot(
        t1, dm_l, "s-", color=COL_LIME_TEAM, ms=3.2, lw=1.3, label="dM_min team_lime (1 Hz)"
    )
    ax2.set_ylim(0, 6.7)
    ax2.set_ylabel("Zero-Shot GMM dM_min (full_raw)", color=COL_DM)
    ax.text(
        0.37,
        0.84,
        f"H₀ circle RMSE: {hq['reproj_error_m_frame0_anchor']:.3f} m\n"
        f"PyrLK med: {hq['reproj_error_m_median_frames_1_749'] * 100:.2f} cm "
        f"(p95: {hq['reproj_error_m_p95_frames_1_749'] * 100:.2f} cm)",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    lines = l1 + l2 + l3
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=7.0,
        loc="lower right",
    )
    ax.set_title("C. Homography Residual & Zero-Shot OOD Distance")

    # --- Panel D: Controlled 4.0 s real-CV dropout on trk_16 (12–16 s) ---
    ax = axes[1, 1]
    ax.spines["right"].set_visible(False)
    trj = ctrl["trajectory_xy"]
    tt = np.asarray(trj["t_s"], dtype=np.float64)
    gx = np.asarray(trj["gt_x"], dtype=np.float64)
    ix = np.asarray([np.nan if v is None else float(v) for v in trj["imp_x"]], dtype=np.float64)
    src = np.asarray(trj["source"], dtype=int)

    ax.axvspan(12.0, 16.0, color="#f1f5f9", zorder=0, label="Masked 4.0 s window")
    ax.plot(tt, gx, color="#222222", ls=":", lw=1.7, label="Real CV track (trk_16)")
    m_obs = src == 0
    m_ext = src == 2  # EstimateSource.EXTRAPOLATED
    m_mod = src == 3  # EstimateSource.MODEL_ESTIMATED
    # Split pre/post observed so lines don't bridge the masked gap
    ax.plot(
        tt[(tt < 12.0) & m_obs],
        ix[(tt < 12.0) & m_obs],
        color="#222222",
        lw=2.1,
        label="OBSERVED (NONE)",
    )
    ax.plot(tt[(tt >= 16.0) & m_obs], ix[(tt >= 16.0) & m_obs], color="#222222", lw=2.1)
    if m_ext.any():
        ax.plot(
            tt[m_ext],
            ix[m_ext],
            color=COL_CV,
            lw=2.3,
            label=f"const_vel ≤1.5 s (RMSE {ctrl['const_vel_rmse_le_1p5s_m']:.2f} m)",
        )
    if m_mod.any():
        ax.plot(
            tt[m_mod],
            ix[m_mod],
            color=COL_WHITE_TEAM,
            lw=2.3,
            label=f"MLP >1.5 s (RMSE {ctrl['mlp_rmse_gt_1p5s_m']:.2f} vs {ctrl['zero_anchor_rmse_gt_1p5s_m']:.2f} m)",
        )
    ax.set_xlim(11.0, 17.0)
    ax.set_xlabel("Clip Time (s)")
    ax.set_ylabel("Player world x (m)")
    ax.set_title("D. Controlled 4.0 s Dropout on Real CV Tracklet (trk_16)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.0, loc="upper left")

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG.relative_to(ROOT)} ({OUTPUT_PNG.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
