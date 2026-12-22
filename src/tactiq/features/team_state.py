"""Per-team feature table construction from shape, kinematics, quality, and play state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tactiq.metrics.kinematics import MatchKinematics
from tactiq.metrics.team_shape import TeamShapeMetrics
from tactiq.quality.flags import KinematicQualityFlags
from tactiq.quality.play_state import PlayState, PlayStateResult
from tactiq.tracking import TrackingData

FEATURE_COLUMNS: tuple[str, ...] = (
    "centroid_x",
    "centroid_y",
    "width_trimmed",
    "length_trimmed",
    "spread",
    "convex_hull_area",
    "def_line_back4_mean",
    "mean_team_speed",
)


@dataclass(frozen=True)
class TeamStateMetadata:
    """Provenance and filtering counts for TeamStateFeatures."""

    match_id: str
    team_id: str
    feature_columns: tuple[str, ...]
    step: int
    require_active: bool
    exclude_pre_kickoff: bool
    exclude_implausible_player_speed: bool
    orient_attack_direction: bool
    uses_inferred_attack_direction: bool
    n_frames_total: int
    n_frames_after_subsample: int
    n_frames_after_filter: int
    n_dropped_nan: int
    n_rows: int


@dataclass(frozen=True)
class TeamStateFeatures:
    """Compact feature table with explicit temporal alignment columns."""

    table: pd.DataFrame
    frame_indices: np.ndarray  # 0-based indices into original TrackingData
    metadata: TeamStateMetadata


def _compute_mean_team_speed(
    kinematics: MatchKinematics,
    included_slots: tuple[int, ...],
    quality_flags: KinematicQualityFlags | None,
    exclude_implausible: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mean_speed [T], has_implausible [T])` over included outfield slots."""
    n_frames = kinematics.players.speed.shape[0]
    if not included_slots or n_frames == 0:
        return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool)
    slots_arr = np.asarray(included_slots, dtype=np.intp)
    sp = kinematics.players.speed[:, slots_arr]
    has_impl = np.zeros(n_frames, dtype=bool)
    if quality_flags is not None:
        has_impl = quality_flags.player_speed_implausible[:, slots_arr].any(axis=1)
        if exclude_implausible:
            sp = np.where(quality_flags.player_speed_implausible[:, slots_arr], np.nan, sp)
    fin = np.isfinite(sp)
    counts = fin.sum(axis=1)
    sums = np.where(fin, sp, 0.0).sum(axis=1)
    mean_sp = np.full(n_frames, np.nan, dtype=np.float64)
    ok = counts > 0
    mean_sp[ok] = sums[ok] / counts[ok]
    return mean_sp, has_impl


def build_team_state_features(
    tracking: TrackingData,
    shape: TeamShapeMetrics,
    kinematics: MatchKinematics,
    quality_flags: KinematicQualityFlags | None = None,
    play_state: PlayStateResult | None = None,
    *,
    team_id: str | None = None,
    step: int = 25,
    require_active: bool = True,
    exclude_pre_kickoff: bool = True,
    exclude_implausible_player_speed: bool = True,
    orient_attack_direction: bool = True,
    fixed_frame_indices: np.ndarray | None = None,
) -> TeamStateFeatures:
    """Build a compact per-team feature DataFrame without mutating any input arrays.

    When `orient_attack_direction=True` (default), `centroid_x` and `centroid_y`
    are rotated 180° for periods where the team attacks `-x` so `+x` consistently
    points toward the opponent's goal across halves and matches (explicitly flagged
    as `uses_inferred_attack_direction` when derived from `inferred_gk`).

    When `fixed_frame_indices` is supplied (e.g., paired masking evaluation), rows
    are extracted strictly at those exact frame indices without re-filtering by
    play state or speed flags (preserving NaNs where features became unavailable).
    """
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    resolved_team_id = shape.metadata.team_id if team_id is None else team_id
    if resolved_team_id != shape.metadata.team_id:
        raise ValueError(
            f"team_id={resolved_team_id!r} does not match shape.metadata.team_id="
            f"{shape.metadata.team_id!r}"
        )
    if not np.array_equal(tracking.frame_ids, shape.frame_ids):
        raise ValueError("tracking and shape frame_ids are not aligned")
    if not np.array_equal(tracking.frame_ids, kinematics.frame_ids):
        raise ValueError("tracking and kinematics frame_ids are not aligned")

    n_frames = tracking.n_frames
    team_meta = next((t for t in tracking.teams if t.team_id == resolved_team_id), None)
    if team_meta is None:
        raise KeyError(f"Unknown team_id: {resolved_team_id!r}")

    # Copy centroid so source shape arrays are never mutated
    cx = shape.centroid[:, 0].copy()
    cy = shape.centroid[:, 1].copy()
    uses_inferred_dir = shape.metadata.uses_inferred_attack_direction
    if orient_attack_direction:
        for period_val, dir_info in team_meta.attacking_direction_by_period:
            if dir_info.direction == "-x":
                pm = tracking.periods == period_val
                cx[pm] = -cx[pm]
                cy[pm] = -cy[pm]
            elif dir_info.direction == "unknown":
                pm = tracking.periods == period_val
                cx[pm] = np.nan
                cy[pm] = np.nan

    mean_speed, has_impl = _compute_mean_team_speed(
        kinematics,
        shape.metadata.included_slots,
        quality_flags,
        exclude_implausible=exclude_implausible_player_speed and (fixed_frame_indices is None),
    )

    if fixed_frame_indices is not None:
        sel = np.asarray(fixed_frame_indices, dtype=np.intp)
        n_sub = len(sel)
        n_filt = len(sel)
        n_drop_nan = 0
    else:
        sub_idx = np.arange(0, n_frames, step, dtype=np.intp)
        n_sub = len(sub_idx)
        keep = np.ones(n_sub, dtype=bool)
        if require_active and play_state is not None:
            keep &= play_state.states[sub_idx] == int(PlayState.ACTIVE_ESTIMATED)
        if exclude_pre_kickoff and quality_flags is not None:
            keep &= ~quality_flags.pre_kickoff_window[sub_idx]
        if exclude_implausible_player_speed and quality_flags is not None:
            keep &= ~has_impl[sub_idx]
        filt_idx = sub_idx[keep]
        n_filt = len(filt_idx)

        feat_mat = np.column_stack(
            [
                cx[filt_idx],
                cy[filt_idx],
                shape.width_trimmed[filt_idx],
                shape.length_trimmed[filt_idx],
                shape.spread[filt_idx],
                shape.convex_hull_area[filt_idx],
                shape.defensive_line_back4_mean[filt_idx],
                mean_speed[filt_idx],
            ]
        )
        finite_row = np.isfinite(feat_mat).all(axis=1)
        n_drop_nan = int((~finite_row).sum())
        sel = filt_idx[finite_row]

    table = pd.DataFrame(
        {
            "match_id": tracking.metadata.match_id,
            "team_id": resolved_team_id,
            "frame_id": tracking.frame_ids[sel].astype(np.int32),
            "period": tracking.periods[sel].astype(np.uint8),
            "timestamp_s": tracking.timestamps_s[sel].astype(np.float64),
            "centroid_x": cx[sel],
            "centroid_y": cy[sel],
            "width_trimmed": shape.width_trimmed[sel],
            "length_trimmed": shape.length_trimmed[sel],
            "spread": shape.spread[sel],
            "convex_hull_area": shape.convex_hull_area[sel],
            "def_line_back4_mean": shape.defensive_line_back4_mean[sel],
            "mean_team_speed": mean_speed[sel],
        }
    )

    meta = TeamStateMetadata(
        match_id=tracking.metadata.match_id,
        team_id=resolved_team_id,
        feature_columns=FEATURE_COLUMNS,
        step=step,
        require_active=require_active,
        exclude_pre_kickoff=exclude_pre_kickoff,
        exclude_implausible_player_speed=exclude_implausible_player_speed,
        orient_attack_direction=orient_attack_direction,
        uses_inferred_attack_direction=uses_inferred_dir,
        n_frames_total=n_frames,
        n_frames_after_subsample=n_sub,
        n_frames_after_filter=n_filt,
        n_dropped_nan=n_drop_nan,
        n_rows=len(table),
    )
    return TeamStateFeatures(table=table, frame_indices=sel.copy(), metadata=meta)


def build_match_team_state_features(
    tracking: TrackingData,
    shapes: dict[str, TeamShapeMetrics],
    kinematics: MatchKinematics,
    quality_flags: KinematicQualityFlags | None = None,
    play_state: PlayStateResult | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Concatenate per-team feature tables for all teams in a match."""
    frames = [
        build_team_state_features(
            tracking,
            shapes[team.team_id],
            kinematics,
            quality_flags,
            play_state,
            team_id=team.team_id,
            **kwargs,
        ).table
        for team in tracking.teams
    ]
    return pd.concat(frames, ignore_index=True)
