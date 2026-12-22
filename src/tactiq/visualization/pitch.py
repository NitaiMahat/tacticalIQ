"""Reusable football pitch frame visualization preserving true aspect ratio and anomalies."""

from __future__ import annotations

from pathlib import Path

import matplotlib.axes
import matplotlib.figure
import numpy as np
from mplsoccer import Pitch

from tactiq.coordinates import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    identify_coordinate_system,
    transform_xy,
)
from tactiq.tracking import (
    DimensionSource,
    FrameFlag,
    ObservationStatus,
    TrackingData,
)

# Natural grass-green palette with colorblind-distinguishable team markers
HOME_COLOR = "#1f77b4"  # Crisp blue
AWAY_COLOR = "#e6550d"  # Warm orange-red
BALL_COLOR = "#ffffff"
BALL_EDGE = "#111111"
PITCH_GREEN = "#2f7d44"
PITCH_STRIPE = "#2a713d"
LINE_COLOR = "#f2f5f2"


def _resolve_pitch_dims(
    data: TrackingData,
    pitch_length_m: float | None,
    pitch_width_m: float | None,
) -> tuple[float, float, DimensionSource]:
    spec = data.coordinate_spec
    if pitch_length_m is not None or pitch_width_m is not None:
        if pitch_length_m is None or pitch_width_m is None:
            raise ValueError("Specify both pitch_length_m and pitch_width_m together")
        return float(pitch_length_m), float(pitch_width_m), "assumed"
    if spec.pitch_length_m is not None and spec.pitch_width_m is not None:
        return float(spec.pitch_length_m), float(spec.pitch_width_m), spec.pitch_dimensions_source
    return DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, "assumed"


def _short_player_label(player_id: str, jersey_number: int | str | None) -> str:
    if jersey_number is not None and str(jersey_number):
        return str(jersey_number)
    return player_id.replace("Player", "P")


def _compute_axis_limits(
    length_m: float,
    width_m: float,
    points_xy: np.ndarray,
    base_pad_m: float = 4.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Expand pitch limits symmetrically enough to keep all OOB points visible."""
    x_min, x_max = -base_pad_m, length_m + base_pad_m
    y_min, y_max = -base_pad_m, width_m + base_pad_m
    fin = np.isfinite(points_xy).all(axis=-1)
    if np.any(fin):
        pts = points_xy[fin]
        x_min = min(x_min, float(pts[:, 0].min()) - 2.5)
        x_max = max(x_max, float(pts[:, 0].max()) + 2.5)
        y_min = min(y_min, float(pts[:, 1].min()) - 2.5)
        y_max = max(y_max, float(pts[:, 1].max()) + 2.5)
    return (x_min, x_max), (y_min, y_max)


def create_pitch_figure(
    length_m: float,
    width_m: float,
    figsize: tuple[float, float] = (10.5, 7.2),
    pad_m: float = 5.5,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes, Pitch]:
    """Create a static mplsoccer pitch figure respecting physical aspect ratio."""
    pitch = Pitch(
        pitch_type="custom",
        pitch_length=length_m,
        pitch_width=width_m,
        pitch_color=PITCH_GREEN,
        stripe=True,
        stripe_color=PITCH_STRIPE,
        line_color=LINE_COLOR,
        linewidth=1.5,
        pad_left=pad_m,
        pad_right=pad_m,
        pad_bottom=pad_m,
        pad_top=pad_m,
        line_zorder=1,
    )
    fig, ax = pitch.draw(figsize=figsize)
    fig.set_facecolor("#f7f9f7")
    ax.set_aspect("equal", adjustable="box")
    return fig, ax, pitch


def _format_frame_title(
    match_id: str,
    period: int,
    frame_id: int,
    timestamp_s: float,
    flags: FrameFlag,
    ball_observed: bool,
    dim_source: DimensionSource,
    length_m: float,
    width_m: float,
    extra_title: str | None = None,
) -> tuple[str, str]:
    mins = int(timestamp_s // 60)
    secs = timestamp_s - 60 * mins
    main = f"{match_id}  |  Period {period}  |  Frame {frame_id}  |  t = {mins:02d}:{secs:05.2f} ({timestamp_s:.2f} s)"
    if extra_title:
        main = f"{extra_title}\n{main}"
    tags: list[str] = []
    if not ball_observed:
        tags.append("Ball missing (not plotted)")
    if flags & FrameFlag.TEAM_COUNT_GT_11:
        tags.append("TEAM_COUNT_GT_11")
    if flags & FrameFlag.TEAM_COUNT_LT_11:
        tags.append("TEAM_COUNT_LT_11")
    if flags & FrameFlag.OOB_PLAYER:
        tags.append("OOB player preserved")
    if flags & FrameFlag.OOB_BALL:
        tags.append("OOB ball preserved")
    dim_note = f"Pitch: {length_m:.0f}×{width_m:.0f} m ({dim_source})"
    sub = dim_note if not tags else f"{dim_note}  |  Flags: {', '.join(tags)}"
    return main, sub


def plot_frame(
    data: TrackingData,
    *,
    frame_id: int | None = None,
    index: int | None = None,
    show_labels: bool = True,
    show_legend: bool = True,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    save_path: Path | str | None = None,
    dpi: int = 160,
    highlight_oob: bool = True,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a single tracking frame without clipping or inventing missing positions.

    Specify exactly one of `frame_id` (provider ID) or `index` (0-based array index).
    """
    if (frame_id is None) == (index is None):
        raise ValueError("Specify exactly one of frame_id or index")

    snap = (
        data.get_frame_by_id(frame_id) if frame_id is not None else data.get_frame_by_index(index)
    )  # type: ignore[arg-type]
    source_sys = identify_coordinate_system(data.coordinate_spec)
    length_m, width_m, dim_source = _resolve_pitch_dims(data, pitch_length_m, pitch_width_m)

    # Convert this frame only (float64 intermediate -> float64 display; never mutates source)
    p_xy = transform_xy(
        snap.player_xy, source_sys, "metric_bottom_left", length_m, width_m, dtype=np.float64
    )
    b_xy = transform_xy(
        snap.ball_xy, source_sys, "metric_bottom_left", length_m, width_m, dtype=np.float64
    )

    if ax is None:
        fig, ax, _ = create_pitch_figure(length_m, width_m, pad_m=6.0)
    else:
        fig = ax.figure

    all_pts = np.vstack([p_xy, b_xy[None, :]])
    xlim, ylim = _compute_axis_limits(length_m, width_m, all_pts, base_pad_m=5.0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    team_colors = [HOME_COLOR, AWAY_COLOR, "#9467bd", "#17becf"]
    for t_idx, team in enumerate(data.teams):
        slots = data.team_slot_indices(team.team_id)
        obs = snap.player_obs_status[slots] == ObservationStatus.OBSERVED
        obs_slots = slots[obs]
        pts = p_xy[obs_slots]
        color = team_colors[t_idx % len(team_colors)]
        label = f"{team.raw_label or team.team_id} (n={len(obs_slots)})"

        if len(pts) > 0:
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=210,
                c=color,
                edgecolors="white",
                linewidths=1.3,
                zorder=4,
                label=label,
            )
            if highlight_oob:
                is_oob = (
                    (pts[:, 0] < 0.0)
                    | (pts[:, 0] > length_m)
                    | (pts[:, 1] < 0.0)
                    | (pts[:, 1] > width_m)
                )
                if np.any(is_oob):
                    ax.scatter(
                        pts[is_oob, 0],
                        pts[is_oob, 1],
                        s=340,
                        facecolors="none",
                        edgecolors="#ffeb3b",
                        linewidths=2.0,
                        linestyles="--",
                        zorder=5,
                        label="Out-of-bounds player"
                        if t_idx == 0
                        or not ax.get_legend_handles_labels()[1].count("Out-of-bounds player")
                        else None,
                    )
            if show_labels:
                for slot, (x, y) in zip(obs_slots, pts, strict=True):
                    pm = data.players[int(slot)]
                    txt = _short_player_label(pm.player_id, pm.jersey_number)
                    ax.text(
                        x,
                        y,
                        txt,
                        color="white",
                        fontsize=7.2,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=6,
                    )

    ball_obs = snap.ball_obs_status == ObservationStatus.OBSERVED
    if ball_obs:
        ax.scatter(
            [b_xy[0]],
            [b_xy[1]],
            s=85,
            c=BALL_COLOR,
            edgecolors=BALL_EDGE,
            linewidths=1.4,
            zorder=7,
            label="Ball",
        )
    else:
        ax.text(
            0.015,
            0.02,
            "Ball: MISSING (not plotted)",
            transform=ax.transAxes,
            fontsize=8.5,
            color="#fff3cd",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#333333",
                "alpha": 0.78,
                "edgecolor": "none",
            },
            zorder=8,
        )

    main_title, sub_title = _format_frame_title(
        data.metadata.match_id,
        snap.period,
        snap.frame_id,
        snap.timestamp_s,
        snap.flags,
        ball_obs,
        dim_source,
        length_m,
        width_m,
        extra_title=title,
    )
    ax.set_title(main_title, fontsize=11.5, fontweight="bold", pad=22)
    ax.text(
        0.5,
        1.012,
        sub_title,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#333333",
    )

    if show_legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=4,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            fontsize=8.5,
        )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig, ax
