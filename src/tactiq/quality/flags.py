"""Non-destructive boolean quality flags for kinematics and pre-kickoff windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tactiq.metrics.kinematics import MatchKinematics
from tactiq.tracking import TrackingData

DEFAULT_PLAYER_SPEED_THRESHOLD_MPS = 12.0
DEFAULT_BALL_SPEED_THRESHOLD_MPS = 45.0


@dataclass(frozen=True)
class QualityFlagMetadata:
    """Configuration, kickoff provenance, and summary counts for KinematicQualityFlags."""

    match_id: str
    player_speed_threshold_mps: float
    ball_speed_threshold_mps: float
    kickoff_start_frames: tuple[tuple[int, int | None], ...]
    sentinel_notes: tuple[str, ...]
    totals: tuple[tuple[str, int], ...]
    by_period: tuple[tuple[int, tuple[tuple[str, int], ...]], ...]

    def totals_dict(self) -> dict[str, int]:
        return dict(self.totals)

    def period_summary_dict(self) -> dict[int, dict[str, int]]:
        return {p: dict(items) for p, items in self.by_period}


@dataclass(frozen=True)
class KinematicQualityFlags:
    """Read-only boolean quality flags aligned with TrackingData & MatchKinematics."""

    frame_ids: np.ndarray  # [T] int32
    timestamps_s: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    player_speed_implausible: np.ndarray  # [T, N] bool
    ball_speed_implausible: np.ndarray  # [T] bool
    pre_kickoff_window: np.ndarray  # [T] bool
    any_player_speed_implausible: np.ndarray  # [T] bool
    metadata: QualityFlagMetadata


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _is_valid_start_frame(val: object) -> bool:
    if pd.isna(val):
        return False
    try:
        return int(val) > 0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def compute_pre_kickoff_mask(
    tracking: TrackingData,
    *,
    events: pd.DataFrame | None = None,
) -> tuple[np.ndarray, dict[int, int | None], tuple[str, ...]]:
    """Flag frames in each period strictly before that period's first valid `KICK OFF` event.

    Uses `start_frame_id` directly so instantaneous kickoff records with a
    zero end-frame sentinel (e.g., Metrica Game 1 row 0: `end_frame_id=<NA>`,
    `end_frame_raw=0`, `is_zero_end_frame_sentinel=True`) are handled cleanly
    without being dropped or raising NA errors.
    """
    ev = tracking.events if events is None else events
    mask = np.zeros(tracking.n_frames, dtype=bool)
    kickoffs: dict[int, int | None] = {}
    notes: list[str] = []

    unique_periods = (
        sorted(int(p) for p in np.unique(tracking.periods)) if tracking.n_frames else []
    )
    if ev is None or len(ev) == 0:
        for p in unique_periods:
            kickoffs[p] = None
        notes.append("No events table available; pre_kickoff_window left all False.")
        return mask, kickoffs, tuple(notes)

    if (
        "subtype" not in ev.columns
        or "period" not in ev.columns
        or "start_frame_id" not in ev.columns
    ):
        for p in unique_periods:
            kickoffs[p] = None
        notes.append("Events table missing required columns; pre_kickoff_window left all False.")
        return mask, kickoffs, tuple(notes)

    ko_rows = ev[ev["subtype"].astype(str).str.contains("KICK OFF", case=False, na=False)]
    for p in unique_periods:
        p_ko = ko_rows[ko_rows["period"] == p].copy()
        valid_starts = [
            (idx, int(row["start_frame_id"]))
            for idx, row in p_ko.iterrows()
            if _is_valid_start_frame(row["start_frame_id"])
        ]
        if not valid_starts:
            kickoffs[p] = None
            notes.append(f"Period {p}: no valid KICK OFF event found; no frames flagged.")
            continue
        first_idx, first_frame = min(valid_starts, key=lambda pair: pair[1])
        kickoffs[p] = first_frame
        row = p_ko.loc[first_idx]
        if "is_zero_end_frame_sentinel" in p_ko.columns and bool(row["is_zero_end_frame_sentinel"]):
            notes.append(
                f"Period {p}: first KICK OFF at start_frame_id={first_frame} uses zero "
                f"end-frame sentinel (end_frame_id=<NA>, end_frame_raw={row.get('end_frame_raw')}); "
                "anchored strictly on start_frame_id."
            )
        p_mask = (tracking.periods == p) & (tracking.frame_ids < first_frame)
        mask |= p_mask

    return mask, kickoffs, tuple(notes)


def compute_quality_flags(
    tracking: TrackingData,
    kinematics: MatchKinematics,
    *,
    player_speed_threshold_mps: float = DEFAULT_PLAYER_SPEED_THRESHOLD_MPS,
    ball_speed_threshold_mps: float = DEFAULT_BALL_SPEED_THRESHOLD_MPS,
    events: pd.DataFrame | None = None,
) -> KinematicQualityFlags:
    """Build non-destructive boolean quality flags without modifying raw arrays.

    NaN speeds remain `False` (never falsely flagged as implausible).
    """
    if player_speed_threshold_mps <= 0.0:
        raise ValueError(
            f"player_speed_threshold_mps must be > 0, got {player_speed_threshold_mps}"
        )
    if ball_speed_threshold_mps <= 0.0:
        raise ValueError(f"ball_speed_threshold_mps must be > 0, got {ball_speed_threshold_mps}")
    if tracking.n_frames != kinematics.players.speed.shape[0]:
        raise ValueError("tracking and kinematics frame counts do not match")
    if tracking.n_players != kinematics.players.speed.shape[1]:
        raise ValueError("tracking and kinematics player counts do not match")
    if not np.array_equal(tracking.frame_ids, kinematics.frame_ids):
        raise ValueError("tracking and kinematics frame_ids are not aligned")

    p_speed = kinematics.players.speed
    b_speed = kinematics.ball.speed

    p_fin = np.isfinite(p_speed)
    p_impl = np.zeros(p_speed.shape, dtype=bool)
    p_impl[p_fin] = p_speed[p_fin] > player_speed_threshold_mps

    b_fin = np.isfinite(b_speed)
    b_impl = np.zeros(b_speed.shape, dtype=bool)
    b_impl[b_fin] = b_speed[b_fin] > ball_speed_threshold_mps

    any_p_impl = (
        p_impl.any(axis=1)
        if p_impl.ndim == 2 and p_impl.shape[1] > 0
        else np.zeros(tracking.n_frames, dtype=bool)
    )

    pre_ko, ko_map, sentinel_notes = compute_pre_kickoff_mask(tracking, events=events)

    totals = (
        ("n_frames", tracking.n_frames),
        ("pre_kickoff_frames", int(pre_ko.sum())),
        ("player_speed_implausible_player_frames", int(p_impl.sum())),
        ("player_speed_implausible_frames", int(any_p_impl.sum())),
        ("player_speed_implausible_in_pre_kickoff", int((any_p_impl & pre_ko).sum())),
        ("player_speed_implausible_outside_pre_kickoff", int((any_p_impl & ~pre_ko).sum())),
        ("ball_speed_implausible_frames", int(b_impl.sum())),
        ("ball_speed_implausible_in_pre_kickoff", int((b_impl & pre_ko).sum())),
        ("ball_speed_implausible_outside_pre_kickoff", int((b_impl & ~pre_ko).sum())),
    )

    by_period_list: list[tuple[int, tuple[tuple[str, int], ...]]] = []
    for p in sorted(int(val) for val in np.unique(tracking.periods)) if tracking.n_frames else []:
        pm = tracking.periods == p
        by_period_list.append(
            (
                p,
                (
                    ("n_frames", int(pm.sum())),
                    ("pre_kickoff_frames", int((pre_ko & pm).sum())),
                    ("player_speed_implausible_player_frames", int(p_impl[pm].sum())),
                    ("player_speed_implausible_frames", int((any_p_impl & pm).sum())),
                    ("ball_speed_implausible_frames", int((b_impl & pm).sum())),
                ),
            )
        )

    meta = QualityFlagMetadata(
        match_id=tracking.metadata.match_id,
        player_speed_threshold_mps=float(player_speed_threshold_mps),
        ball_speed_threshold_mps=float(ball_speed_threshold_mps),
        kickoff_start_frames=tuple(sorted(ko_map.items())),
        sentinel_notes=sentinel_notes,
        totals=totals,
        by_period=tuple(by_period_list),
    )
    return KinematicQualityFlags(
        frame_ids=_freeze(tracking.frame_ids.copy()),
        timestamps_s=_freeze(tracking.timestamps_s.copy()),
        periods=_freeze(tracking.periods.copy()),
        player_speed_implausible=_freeze(p_impl),
        ball_speed_implausible=_freeze(b_impl),
        pre_kickoff_window=_freeze(pre_ko),
        any_player_speed_implausible=_freeze(any_p_impl),
        metadata=meta,
    )
