"""Generate Phase 16E figure (fig14): shot boundaries, re-anchors & ball/player timelines."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "reports/phase16e_cv_downstream.json"
OUTPUT_PNG = ROOT / "reports/figures/phase16/fig14_phase16e_cut_stress_test.png"


def main() -> None:
    if not INPUT_JSON.exists():
        raise SystemExit(
            f"Missing {INPUT_JSON}. Run scripts/run_phase16e_stress_test.py with "
            "data/raw/video/sample_clip_2.mp4 first."
        )
    d = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    tl = d["timelines"]
    sh = d["shots"]
    t = np.asarray(tl["t_s"], dtype=np.float64)
    tac = np.asarray(tl["tactical"], dtype=int)
    rep = np.asarray(
        [np.nan if v is None else float(v) for v in tl["reproj_error_m"]], dtype=np.float64
    )
    bobs = np.asarray(tl["ball_obs"], dtype=int)
    np_obs = np.asarray(tl["n_players_obs"], dtype=int)

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 8.6), dpi=300, sharex=True)
    fig.subplots_adjust(hspace=0.40, top=0.82, bottom=0.075, left=0.08, right=0.97)
    is_syn = bool(d.get("metadata", {}).get("synthetic", False))
    gt_eval = d.get("gt_evaluation")
    title_suffix = " (Synthetic Cut & Replay Stress Test)" if is_syn else ""
    fig.suptitle(
        f"Phase 16E: Camera-Cut, Replay Rejection & Re-Anchoring{title_suffix}",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )
    subtitle = (
        f"Shots: {sh['n_shots']} | Cuts: {len(sh['cut_indices'])} | "
        f"Tactical: {sh['n_tactical_frames']} fr | Rejected: {sh['n_rejected_frames']} fr | "
        f"H₀ valid: {int(d['audit']['homography_valid_pct'] * len(t) / 100.0 + 0.5)} fr "
        f"({d['audit']['homography_valid_pct']:.1f}%) | "
        f"Re-anchors: {len(sh['reanchor_frames'])} | "
        f"Cross-cut slots: {d['stitch_report'].get('n_slots_spanning_detected_cuts', 0)}"
    )
    if gt_eval is not None:
        c_ex = gt_eval["cuts_exact"]
        tac_c = gt_eval["tactical_classification"]
        subtitle += (
            f"\nGT Cut Exact P/R/F1: {c_ex['precision']:.2f}/{c_ex['recall']:.2f}/{c_ex['f1']:.2f} "
            f"| Tactical Acc: {tac_c['accuracy'] * 100:.1f}% "
            f"| GT cross-cut slots: {gt_eval['n_slots_spanning_gt_cuts']}"
        )
    fig.text(
        0.5,
        0.902,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#444444",
    )

    no_h = np.asarray(tl["no_homography"], dtype=int)
    tac_await = ((tac == 1) & (no_h == 1)).astype(int)

    for ax in axes:
        for idx_c, ci in enumerate(sh["cut_indices"]):
            ax.axvline(
                t[ci],
                color="#D55E00",
                ls="--",
                lw=1.1,
                alpha=0.85,
                label="Detected cut" if (ax is axes[0] and idx_c == 0) else None,
            )

    axes[0].fill_between(
        t, 0, tac, color="#009E73", alpha=0.35, step="post", label="Tactical wide-angle"
    )
    axes[0].fill_between(
        t,
        0,
        1 - tac,
        color="#D55E00",
        alpha=0.25,
        step="post",
        label="Non-tactical / replay (NO_HOMOGRAPHY)",
    )
    axes[0].set_ylim(-0.05, 1.15)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Reject", "Tactical"])
    axes[0].set_title("A. Shot Boundaries & Tactical-View Classification", loc="left", pad=10)
    axes[0].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=3,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    axes[1].fill_between(
        t,
        0,
        tac_await * 0.052,
        color="#999999",
        alpha=0.22,
        step="post",
        label="Tactical, awaiting H₀ anchor",
    )
    axes[1].plot(t, rep, color="#0072B2", lw=1.25, label="reproj_error_m (PyrLK)")
    ra = np.asarray(sh["reanchor_frames"], dtype=int)
    if ra.size > 0:
        axes[1].scatter(
            t[ra],
            np.zeros(ra.size),
            marker="^",
            s=46,
            color="#E69F00",
            edgecolor="#7A4F00",
            linewidth=0.6,
            zorder=5,
            label="H₀ re-anchor",
        )
    axes[1].set_ylim(-0.003, 0.054)
    axes[1].set_ylabel("Residual (m)")
    axes[1].set_title("B. Homography Residual & Per-Shot Re-Anchors", loc="left", pad=10)
    axes[1].grid(alpha=0.25)
    axes[1].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=3,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    axes[2].plot(t, np_obs, color="#0072B2", lw=1.3, label="Observed player tracks")
    axes[2].scatter(
        t[bobs == 1],
        np.full(int(bobs.sum()), -1.6),
        s=20,
        marker="|",
        linewidths=1.3,
        color="#E69F00",
        label=f"Ball OBSERVED ({int(bobs.sum())}/{len(t)} fr)",
    )
    axes[2].set_ylim(-3.4, 34.5)
    axes[2].set_xlabel("Clip Time (s)")
    axes[2].set_ylabel("Active Count")
    axes[2].set_title("C. Observed Players & Ball Coverage Across Scene Cuts", loc="left", pad=10)
    axes[2].grid(alpha=0.25)
    axes[2].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG.relative_to(ROOT)} ({OUTPUT_PNG.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
