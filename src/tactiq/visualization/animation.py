"""Reusable tracking interval animation reusing static pitch geometry."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.animation as manim
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from tactiq.coordinates import identify_coordinate_system, transform_xy
from tactiq.tracking import ObservationStatus, TrackingData
from tactiq.visualization.pitch import (
    AWAY_COLOR,
    BALL_COLOR,
    BALL_EDGE,
    HOME_COLOR,
    _compute_axis_limits,
    _resolve_pitch_dims,
    _short_player_label,
    create_pitch_figure,
)


def _split_trail_segments(
    xy_window: np.ndarray,
    obs_window: np.ndarray,
    period_window: np.ndarray,
) -> list[np.ndarray]:
    """Build contiguous observed same-period line segments (never bridge gaps or periods)."""
    segments: list[np.ndarray] = []
    n = len(xy_window)
    if n < 2:
        return segments
    valid = (obs_window == ObservationStatus.OBSERVED) & np.isfinite(xy_window).all(axis=1)
    start = None
    for i in range(n):
        if not valid[i]:
            if start is not None and i - start >= 2:
                segments.append(xy_window[start:i])
            start = None
            continue
        if start is None:
            start = i
        elif period_window[i] != period_window[i - 1]:
            if i - start >= 2:
                segments.append(xy_window[start:i])
            start = i
    if start is not None and n - start >= 2:
        segments.append(xy_window[start:n])
    return segments


def animate_interval(
    data: TrackingData,
    start_frame_id: int,
    end_frame_id: int,
    *,
    output_path: Path | str | None = None,
    playback_speed: float = 1.0,
    target_fps: float = 12.5,
    show_labels: bool = True,
    show_trails: bool = True,
    trail_duration_s: float = 2.0,
    show_ball: bool = True,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    dpi: int = 110,
) -> manim.FuncAnimation:
    """Create (and optionally save) an animation over `[start_frame_id, end_frame_id]`.

    Reuses static pitch geometry across frames, maintains timing from timestamps,
    and never interpolates missing values or bridges trails across missing frames,
    period boundaries, or player identity slots.
    """
    if playback_speed <= 0:
        raise ValueError("playback_speed must be positive")
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    if trail_duration_s < 0:
        raise ValueError("trail_duration_s must be non-negative")

    segment = data.slice_frames(start_frame_id, end_frame_id)
    if segment.n_frames < 2:
        raise ValueError("Animation interval must contain at least 2 frames")

    source_sys = identify_coordinate_system(segment.coordinate_spec)
    length_m, width_m, dim_source = _resolve_pitch_dims(segment, pitch_length_m, pitch_width_m)

    # Transform entire short slice once in float64 (never mutates source TrackingData)
    p_xy = transform_xy(
        segment.player_xy, source_sys, "metric_bottom_left", length_m, width_m, dtype=np.float64
    )
    b_xy = transform_xy(
        segment.ball_xy, source_sys, "metric_bottom_left", length_m, width_m, dtype=np.float64
    )
    p_obs = segment.player_obs_status
    b_obs = segment.ball_obs_status
    timestamps = segment.timestamps_s
    periods = segment.periods
    frame_ids = segment.frame_ids

    # Choose rendered frame indices matching target_fps * playback_speed
    native_dt = float(np.median(np.diff(timestamps)))
    effective_step_s = playback_speed / target_fps
    stride = max(1, round(effective_step_s / native_dt)) if native_dt > 0 else 1
    render_indices = np.arange(0, segment.n_frames, stride, dtype=np.intp)
    if render_indices[-1] != segment.n_frames - 1:
        render_indices = np.append(render_indices, segment.n_frames - 1)
    # Actual playback interval matching rendered frame spacing
    render_dt_s = float(np.median(np.diff(timestamps[render_indices]))) / playback_speed
    actual_fps = 1.0 / render_dt_s if render_dt_s > 0 else target_fps

    # Pre-compute trail lookback in native frames
    trail_steps = round(trail_duration_s / native_dt) if (show_trails and native_dt > 0) else 0

    # Static pitch figure reused across every frame
    fig, ax, _ = create_pitch_figure(length_m, width_m, figsize=(9.6, 6.5), pad_m=5.5)
    all_pts = np.vstack([p_xy.reshape(-1, 2), b_xy])
    xlim, ylim = _compute_axis_limits(length_m, width_m, all_pts, base_pad_m=4.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    team_palette = [HOME_COLOR, AWAY_COLOR, "#9467bd", "#17becf"]
    team_scatters = []
    team_trail_colls = []
    for t_idx, team in enumerate(segment.teams):
        color = team_palette[t_idx % len(team_palette)]
        scat = ax.scatter(
            [],
            [],
            s=190,
            c=color,
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
            label=team.raw_label or team.team_id,
        )
        team_scatters.append((team.team_id, segment.team_slot_indices(team.team_id), scat))
        lc = LineCollection([], colors=color, linewidths=1.4, alpha=0.52, zorder=3)
        ax.add_collection(lc)
        team_trail_colls.append(lc)

    ball_scat = ax.scatter(
        [],
        [],
        s=78,
        c=BALL_COLOR,
        edgecolors=BALL_EDGE,
        linewidths=1.3,
        zorder=7,
        label="Ball",
    )
    ball_trail_lc = LineCollection([], colors="#fff8dc", linewidths=1.2, alpha=0.65, zorder=6)
    ax.add_collection(ball_trail_lc)

    label_texts = []
    if show_labels:
        for pm in segment.players:
            t_artist = ax.text(
                0.0,
                0.0,
                _short_player_label(pm.player_id, pm.jersey_number),
                color="white",
                fontsize=6.7,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
                visible=False,
            )
            label_texts.append((pm.slot_index, t_artist))

    title_text = ax.set_title("", fontsize=10.8, fontweight="bold", pad=14)
    missing_ball_text = ax.text(
        0.015,
        0.02,
        "Ball: MISSING",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#fff3cd",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#333333",
            "alpha": 0.78,
            "edgecolor": "none",
        },
        zorder=8,
        visible=False,
    )
    ax.text(
        0.99,
        0.02,
        f"{length_m:.0f}×{width_m:.0f} m ({dim_source}) | {playback_speed:.1f}×",
        transform=ax.transAxes,
        ha="right",
        fontsize=7.6,
        color="#f2f5f2",
        alpha=0.9,
        zorder=8,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=8.3,
    )

    def _update(render_pos: int):
        idx = int(render_indices[render_pos])
        artists = []
        for t_i, (_, slots, scat) in enumerate(team_scatters):
            obs = p_obs[idx, slots] == ObservationStatus.OBSERVED
            obs_slots = slots[obs]
            pts = p_xy[idx, obs_slots]
            scat.set_offsets(pts if len(pts) else np.empty((0, 2)))
            artists.append(scat)

            if trail_steps > 0:
                lo = max(0, idx - trail_steps)
                segs = []
                for slot in slots:
                    segs.extend(
                        _split_trail_segments(
                            p_xy[lo : idx + 1, slot, :],
                            p_obs[lo : idx + 1, slot],
                            periods[lo : idx + 1],
                        )
                    )
                team_trail_colls[t_i].set_segments(segs)
            else:
                team_trail_colls[t_i].set_segments([])
            artists.append(team_trail_colls[t_i])

        if show_labels:
            for slot, t_artist in label_texts:
                if (
                    p_obs[idx, slot] == ObservationStatus.OBSERVED
                    and np.isfinite(p_xy[idx, slot]).all()
                ):
                    t_artist.set_position((float(p_xy[idx, slot, 0]), float(p_xy[idx, slot, 1])))
                    t_artist.set_visible(True)
                else:
                    t_artist.set_visible(False)
                artists.append(t_artist)

        if show_ball and b_obs[idx] == ObservationStatus.OBSERVED and np.isfinite(b_xy[idx]).all():
            ball_scat.set_offsets(b_xy[idx : idx + 1])
            missing_ball_text.set_visible(False)
        else:
            ball_scat.set_offsets(np.empty((0, 2)))
            missing_ball_text.set_visible(show_ball)
        artists.extend([ball_scat, missing_ball_text])

        if show_ball and trail_steps > 0:
            lo = max(0, idx - trail_steps)
            ball_segs = _split_trail_segments(
                b_xy[lo : idx + 1], b_obs[lo : idx + 1], periods[lo : idx + 1]
            )
            ball_trail_lc.set_segments(ball_segs)
        else:
            ball_trail_lc.set_segments([])
        artists.append(ball_trail_lc)

        ts = float(timestamps[idx])
        mins = int(ts // 60)
        secs = ts - 60 * mins
        title_text.set_text(
            f"{segment.metadata.match_id}  |  Period {int(periods[idx])}  |  "
            f"Frame {int(frame_ids[idx])}  |  t = {mins:02d}:{secs:05.2f} ({ts:.2f} s)"
        )
        artists.append(title_text)
        return artists

    anim = manim.FuncAnimation(
        fig,
        _update,
        frames=len(render_indices),
        interval=max(1.0, 1000.0 / actual_fps),
        blit=False,
        repeat=True,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        if suffix == ".mp4" and shutil.which("ffmpeg") is not None:
            writer: manim.AbstractMovieWriter = manim.FFMpegWriter(fps=actual_fps)
        else:
            if suffix == ".mp4":
                raise RuntimeError("ffmpeg is not installed; pass a .gif output path instead")
            writer = manim.PillowWriter(fps=actual_fps)
        anim.save(str(out), writer=writer, dpi=dpi)
        plt.close(fig)

    return anim
