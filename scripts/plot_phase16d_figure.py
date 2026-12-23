"""Generate Phase 16D before-vs-after figure (fig13): stitching, dead-ID guard & ball timeline."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "reports/phase16d_cv_downstream.json"
OUTPUT_PNG = ROOT / "reports/figures/phase16/fig13_phase16d_before_after.png"

# Okabe-Ito colorblind-safe palette
COL_BEFORE = "#999999"
COL_AFTER = "#0072B2"
COL_INTERP = "#E69F00"
COL_INTERNAL = "#009E73"
COL_DEAD = "#D55E00"


def main() -> None:
    d = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    st = d["stitch_report"]
    bu = d["ball_upgrade"]
    dg = d["dead_id_guard"]
    tl = d["timelines"]

    t = np.asarray(tl["t_s"], dtype=np.float64)
    b_before = np.asarray(tl["ball_obs_before"], dtype=int)
    b_after = np.asarray(tl["ball_obs_after"], dtype=int)
    b_interp = np.asarray(tl["ball_interp_after"], dtype=int)
    bx_obs = np.asarray(
        [np.nan if v is None else float(v) for v in tl["ball_x_after"]], dtype=np.float64
    )
    bx_int = np.asarray(
        [np.nan if v is None else float(v) for v in tl["ball_x_interp"]], dtype=np.float64
    )

    plt.rcParams.update(
        {
            "font.size": 9.4,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(12.6, 7.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], hspace=0.40, wspace=0.25)
    fig.subplots_adjust(top=0.855, bottom=0.09, left=0.07, right=0.97)
    fig.suptitle(
        "Phase 16D: Real-CV Fixes — Tracklet Stitching, Dead-ID Guard & 2×2 Tiled Ball Detection",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.915,
        f"sample_clip.mp4 (30.0 s, 750 frames) | Slots: {st['n_slots_before']} → {st['n_slots_after']} "
        f"(0 overlaps) | Ball OBSERVED: {bu['before_observed_pct']:.1f}% → {bu['after_observed_pct']:.1f}% "
        f"(+{bu['after_interpolated_bridge_frames']} sidecar bridges) | Trailing dead-ID fills: 0",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )

    # --- Panel A: Track-slot fragmentation before vs after ---
    ax = fig.add_subplot(gs[0, 0])
    cats = ["team_white", "team_lime", "unknown", "Total"]
    bef = [
        st["team_slots_before"]["team_white"],
        st["team_slots_before"]["team_lime"],
        st["team_slots_before"]["unknown"],
        st["n_slots_before"],
    ]
    aft = [
        st["team_slots_after"]["team_white"],
        st["team_slots_after"]["team_lime"],
        st["team_slots_after"]["unknown"],
        st["n_slots_after"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(
        x - w / 2,
        bef,
        width=w,
        color=COL_BEFORE,
        edgecolor="white",
        label="Phase 16B/C (raw ByteTrack)",
        zorder=3,
    )
    b2 = ax.bar(
        x + w / 2,
        aft,
        width=w,
        color=COL_AFTER,
        edgecolor="white",
        label="Phase 16D (Hungarian stitched)",
        zorder=3,
    )
    for bar, v in zip(b1, bef, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.8,
            str(v),
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    for bar, v in zip(b2, aft, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.8,
            str(v),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Track Slots (30.0 s clip)")
    ax.set_ylim(0, 118)
    ax.set_title("A. Track-Slot Fragmentation (46 Merges, 0 Overlaps)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.6, loc="upper left")

    # --- Panel B: Dead-ID trailing fills vs internal gap fills ---
    ax = fig.add_subplot(gs[0, 1])
    lbls = [
        "CV trailing\n(dead IDs)",
        "MLP trailing\n(dead IDs)",
        "CV internal\n(kept)",
        "MLP internal\n(kept)",
    ]
    b_vals = [dg["before_cv_trailing_dead"], dg["before_mlp_trailing_dead"], 375, 0]
    a_vals = [
        dg["after_cv_trailing_dead"],
        dg["after_mlp_trailing_dead"],
        dg["after_cv_internal_kept"],
        dg["after_mlp_internal_kept"],
    ]
    xb = np.arange(len(lbls))
    bb1 = ax.bar(
        xb - w / 2,
        b_vals,
        width=w,
        color=COL_DEAD,
        alpha=0.82,
        edgecolor="white",
        label="Phase 16C (unguarded raw)",
        zorder=3,
    )
    bb2 = ax.bar(
        xb + w / 2,
        a_vals,
        width=w,
        color=COL_INTERNAL,
        edgecolor="white",
        label="Phase 16D (stitched + guarded)",
        zorder=3,
    )
    for bar, v in zip(bb1, b_vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(v, 1) * 1.08 + 20,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=7.1,
        )
    for bar, v in zip(bb2, a_vals, strict=True):
        txt = "0" if v == 0 else f"{v:,}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(v, 1) * 1.08 + 20,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Imputed Player-Frame Cells")
    ax.set_ylim(0, 18800)
    ax.set_title("B. Dead-ID Imputation Guard (Zero Trailing Extrapolation)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.6, loc="upper right")

    # --- Panel C (wide): Ball coverage timeline & world-x trajectory ---
    ax = fig.add_subplot(gs[1, :])
    ax.plot(
        t,
        bx_obs,
        color=COL_AFTER,
        lw=1.7,
        label=f"Phase 16D ball OBSERVED ({bu['after_observed_frames']}/750 = {bu['after_observed_pct']:.1f}%)",
    )
    ax.plot(
        t,
        bx_int,
        color=COL_INTERP,
        lw=1.9,
        ls="--",
        label=f"Sidecar INTERPOLATED ≤1.0 s ({bu['after_interpolated_bridge_frames']} fr, model_ball_xy)",
    )
    # Coverage strip along bottom showing Phase 16B vs 16D presence
    y_bef_strip = -40.5
    y_aft_strip = -45.5
    ax.scatter(
        t[b_before == 1],
        np.full(int(b_before.sum()), y_bef_strip),
        s=10,
        color=COL_BEFORE,
        marker="|",
        label=f"Phase 16B coverage ({bu['before_observed_frames']}/750 = {bu['before_observed_pct']:.1f}%)",
    )
    ax.scatter(
        t[b_after == 1],
        np.full(int(b_after.sum()), y_aft_strip),
        s=10,
        color=COL_AFTER,
        marker="|",
        label="Phase 16D OBSERVED strip",
    )
    ax.scatter(
        t[b_interp == 1],
        np.full(int(b_interp.sum()), y_aft_strip),
        s=10,
        color=COL_INTERP,
        marker="|",
        label="Phase 16D sidecar bridge strip",
    )
    ax.axhline(-36.8, color="#cccccc", lw=0.8)
    ax.text(
        -0.22,
        y_bef_strip,
        "16B",
        fontsize=7.2,
        color="#555555",
        va="center",
        ha="right",
        clip_on=False,
    )
    ax.text(
        -0.22,
        y_aft_strip,
        "16D",
        fontsize=7.2,
        color=COL_AFTER,
        fontweight="bold",
        va="center",
        ha="right",
        clip_on=False,
    )
    ax.set_xlim(0, 30.0)
    ax.set_ylim(-49.5, 57.0)
    ax.set_yticks([-20, 0, 20, 40])
    ax.set_xlabel("Clip Time (s)")
    ax.set_ylabel("Ball world x (m)")
    ax.set_title(
        "C. Ball World-x Trajectory & Frame-Level Coverage (Max Step Speed = 35.2 m/s, 207 Static FPs Rejected)"
    )
    ax.grid(alpha=0.25)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.6, loc="upper left", ncol=3
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG.relative_to(ROOT)} ({OUTPUT_PNG.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
