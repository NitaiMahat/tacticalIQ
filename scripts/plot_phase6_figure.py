"""Generate publication-ready Phase 6 PNG figure from reports/phase6_role_bias_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "reports/phase6_role_bias_results.json"
OUT_DIR = ROOT / "reports/figures/phase6"

# Colorblind-safe Okabe-Ito palette (matches scripts/plot_phase4_figures.py)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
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


def _split_and_sort(results: list[dict]) -> tuple[list[dict], list[dict]]:
    rand = sorted(
        [r for r in results if r["kind"] == "random_dropout"],
        key=lambda r: r["empirical_dropout_pct"],
    )
    edge = sorted(
        [r for r in results if r["kind"] == "touchline_dropout"],
        key=lambda r: r["empirical_dropout_pct"],
    )
    return rand, edge


def plot_fig4_centroid_bias_and_role_flips(data: dict, out_path: Path) -> None:
    """Two-panel figure: centroid shift (mean & p95) and role flip rate vs dropout %."""
    meta = data["metadata"]
    rand, edge = _split_and_sort(data["results"])

    rx = [r["empirical_dropout_pct"] for r in rand]
    ex = [r["empirical_dropout_pct"] for r in edge]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # --- Panel A: Centroid shift ||dc|| (mean and p95) ---
    ax_l.plot(
        rx,
        [r["dc_norm_mean_m"] for r in rand],
        color=C_BLUE,
        linestyle="-",
        marker="o",
        markersize=6,
        linewidth=2.0,
        label="Random — mean ‖Δc‖₂",
    )
    ax_l.plot(
        rx,
        [r["dc_norm_p95_m"] for r in rand],
        color=C_BLUE,
        linestyle="--",
        marker="o",
        markersize=5.8,
        markerfacecolor="white",
        markeredgewidth=1.6,
        linewidth=1.8,
        label="Random — p95 ‖Δc‖₂",
    )
    ax_l.plot(
        ex,
        [r["dc_norm_mean_m"] for r in edge],
        color=C_ORANGE,
        linestyle="-",
        marker="^",
        markersize=6.5,
        linewidth=2.0,
        label="Edge (|y|) — mean ‖Δc‖₂",
    )
    ax_l.plot(
        ex,
        [r["dc_norm_p95_m"] for r in edge],
        color=C_ORANGE,
        linestyle="--",
        marker="^",
        markersize=6.3,
        markerfacecolor="white",
        markeredgewidth=1.6,
        linewidth=1.8,
        label="Edge (|y|) — p95 ‖Δc‖₂",
    )

    # Annotate edge thresholds softly on the p95 curve without overlap
    edge_offsets = {
        "edge_26m": (-12, 11),
        "edge_22m": (-18, 10),
        "edge_18m": (-22, 10),
    }
    for r in edge:
        dx, dy = edge_offsets.get(r["condition"], (0, 8))
        ax_l.annotate(
            f"{r['param']} ({r['dc_norm_p95_m']:.1f} m)",
            xy=(r["empirical_dropout_pct"], r["dc_norm_p95_m"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color=C_ORANGE,
            ha="center",
        )

    ax_l.set_xlabel("Empirical outfield player dropout (%)")
    ax_l.set_ylabel("Centroid shift ‖Δc‖₂ (m)")
    ax_l.set_title("A. Centroid Distortion (Mean & 95th Percentile)")
    ax_l.set_xlim(-1.2, 36.5)
    ax_l.set_ylim(-0.4, 14.6)
    ax_l.legend(fontsize=8.2, frameon=True, loc="upper left")

    # --- Panel B: Role flip rate (%) ---
    ax_r.plot(
        rx,
        [r["role_flip_rate_pct"] for r in rand],
        color=C_BLUE,
        linestyle="-",
        marker="o",
        markersize=6.2,
        linewidth=2.0,
        label="Random dropout",
    )
    ax_r.plot(
        ex,
        [r["role_flip_rate_pct"] for r in edge],
        color=C_ORANGE,
        linestyle="-",
        marker="^",
        markersize=6.7,
        linewidth=2.0,
        label="Touchline/edge dropout (|y|)",
    )

    # Compact point labels placed to avoid collisions between curves
    rand_offsets = {
        "rand_0": (1, 9),
        "rand_10": (6, -14),
        "rand_20": (6, -14),
        "rand_30": (-4, -14),
    }
    for r in rand:
        dx, dy = rand_offsets.get(r["condition"], (0, -12))
        ax_r.annotate(
            f"{r['role_flip_rate_pct']:.1f}%",
            xy=(r["empirical_dropout_pct"], r["role_flip_rate_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color=C_BLUE,
            ha="center",
        )

    edge_flip_offsets = {
        "edge_26m": (-6, 9),
        "edge_22m": (-8, 9),
        "edge_18m": (-12, 9),
    }
    for r in edge:
        dx, dy = edge_flip_offsets.get(r["condition"], (0, 9))
        ax_r.annotate(
            f"{r['param']}\n{r['role_flip_rate_pct']:.1f}%",
            xy=(r["empirical_dropout_pct"], r["role_flip_rate_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color=C_ORANGE,
            ha="center",
        )

    ax_r.set_xlabel("Empirical outfield player dropout (%)")
    ax_r.set_ylabel("Role flip rate among still-observed players (%)")
    ax_r.set_title("B. Hungarian Role-Assignment Instability")
    ax_r.set_xlim(-1.2, 36.5)
    ax_r.set_ylim(-2.0, 44.5)
    ax_r.legend(fontsize=8.5, frameon=True, loc="upper left")

    n_train = meta["template_n_train_frames"]
    n_eval = rand[0]["n_frames_evaluated"]
    fig.suptitle(
        "Centroid Bias & Hungarian Role Flips Under Dropout "
        f"(G1+G2 Template, n={n_train:,} → Unseen G3 EPTS, n={n_eval:,})",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        f"Seed={meta['seed']}; {meta['template_n_roles']}-role template; "
        "1 Hz estimated active-play frames; pitch dimensions assumed 105×68 m.",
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
    out_path = OUT_DIR / "fig4_centroid_bias_and_role_flips.png"
    plot_fig4_centroid_bias_and_role_flips(data, out_path)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
