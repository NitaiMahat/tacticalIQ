"""Conservative, explicitly estimated per-frame PlayState classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pandas as pd

from tactiq.quality.flags import compute_pre_kickoff_mask
from tactiq.tracking import ObservationStatus, TrackingData


class PlayState(IntEnum):
    """Estimated match play state per frame (never authoritative ground truth)."""

    UNKNOWN = 0
    PRE_KICKOFF = 1
    STOPPAGE_ESTIMATED = 2
    ACTIVE_ESTIMATED = 3


@dataclass(frozen=True)
class PlayStateMetadata:
    """Provenance and summary counts/percentages for PlayStateResult."""

    match_id: str
    is_estimated: bool
    method: str
    note: str
    counts: tuple[tuple[str, int], ...]
    percentages: tuple[tuple[str, float], ...]

    def counts_dict(self) -> dict[str, int]:
        return dict(self.counts)

    def percentages_dict(self) -> dict[str, float]:
        return dict(self.percentages)


@dataclass(frozen=True)
class PlayStateResult:
    """Read-only estimated per-frame PlayState aligned with TrackingData."""

    frame_ids: np.ndarray  # [T] int32
    timestamps_s: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    states: np.ndarray  # [T] uint8 (PlayState codes)
    metadata: PlayStateMetadata


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _is_stoppage_trigger(ev_type: str, ev_subtype: str) -> bool:
    """Return True for unambiguous stoppage-initiating events."""
    t = ev_type.upper()
    s = ev_subtype.upper()
    if t in ("BALL OUT", "FAULT RECEIVED", "CARD"):
        return True
    if t == "SHOT" and ("OUT" in s or "GOAL" in s):
        return True
    return t == "BALL LOST" and "END HALF" in s


def _is_active_trigger(ev_type: str, ev_subtype: str) -> bool:
    """Return True for events indicating active play or a restart."""
    t = ev_type.upper()
    s = ev_subtype.upper()
    if t in ("PASS", "RECOVERY", "CHALLENGE", "CARRY"):
        return True
    if t == "SHOT":
        return not ("OUT" in s or "GOAL" in s)
    if t == "BALL LOST":
        return "END HALF" not in s
    if t == "SET PIECE":
        return "RETAKEN" not in s
    return False


def _event_frame_int(val: object) -> int | None:
    if pd.isna(val):
        return None
    try:
        iv = int(val)  # type: ignore[arg-type]
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def estimate_play_state(
    tracking: TrackingData,
    *,
    events: pd.DataFrame | None = None,
    pre_kickoff_mask: np.ndarray | None = None,
) -> PlayStateResult:
    """Conservatively estimate per-frame PlayState from events and ball observation status.

    Rules (explicitly marked `is_estimated=True` — never ground truth):
    - Frames before a period's first valid `KICK OFF` event -> `PRE_KICKOFF`.
    - If events are absent for a match/period -> `UNKNOWN`.
    - Walk events in chronological order per period:
      * Stoppage triggers (`BALL OUT`, `FAULT RECEIVED`, `CARD`, `SHOT` with
        `OUT`/`GOAL`, `BALL LOST` with `END HALF`) transition to
        `STOPPAGE_ESTIMATED` starting right after the event's end frame (or
        start frame if `end_frame_id` is `<NA>`).
      * Active/restart triggers (`PASS`, `RECOVERY`, `CHALLENGE`, non-out/goal
        `SHOT`, non-end-half `BALL LOST`, non-retaken `SET PIECE`) transition
        to `ACTIVE_ESTIMATED` at `start_frame_id`.
    - Cross-check against `ball_obs_status`: if event state says
      `ACTIVE_ESTIMATED` but the ball is **not** `OBSERVED`, downgrade
      conservatively to `UNKNOWN` (avoid asserting active play during an
      unexplained ball dropout or unlogged stoppage).
    """
    n = tracking.n_frames
    states = np.full(n, PlayState.UNKNOWN, dtype=np.uint8)
    ev = tracking.events if events is None else events

    if pre_kickoff_mask is None:
        pre_ko, _, _ = compute_pre_kickoff_mask(tracking, events=ev)
    else:
        if pre_kickoff_mask.shape != (n,):
            raise ValueError(
                f"pre_kickoff_mask must have shape ({n},), got {pre_kickoff_mask.shape}"
            )
        pre_ko = np.asarray(pre_kickoff_mask, dtype=bool)

    if ev is not None and len(ev) > 0 and n > 0:
        for p in sorted(int(val) for val in np.unique(tracking.periods)):
            p_idx = np.flatnonzero(tracking.periods == p)
            p_fids = tracking.frame_ids[p_idx]
            p_ev = ev[ev["period"] == p]
            if len(p_ev) == 0:
                continue

            # Build per-period event-driven transitions: (frame_id, sort_priority, target_state)
            # priority 0 = restart/active at start_frame_id; priority 1 = stoppage after end_frame_id
            # (so simultaneous end-of-play events override an earlier active event at same frame)
            transitions: list[tuple[int, int, PlayState]] = []
            for _, row in p_ev.iterrows():
                ev_type = "" if pd.isna(row.get("type")) else str(row.get("type"))
                ev_sub = "" if pd.isna(row.get("subtype")) else str(row.get("subtype"))
                sf = _event_frame_int(row.get("start_frame_id"))
                ef = _event_frame_int(row.get("end_frame_id"))
                if sf is None:
                    continue

                if _is_stoppage_trigger(ev_type, ev_sub):
                    # Play stops after the ball-out/goal/end-half completes (or at fault/card start)
                    if ev_type.upper() in ("FAULT RECEIVED", "CARD"):
                        stop_f = sf
                    else:
                        base_end = ef if ef is not None else sf
                        stop_f = base_end + 1
                    transitions.append((stop_f, 1, PlayState.STOPPAGE_ESTIMATED))
                elif _is_active_trigger(ev_type, ev_sub):
                    transitions.append((sf, 0, PlayState.ACTIVE_ESTIMATED))

            transitions.sort(key=lambda item: (item[0], item[1]))
            # Apply transitions sequentially across period frames
            p_states = np.full(len(p_fids), PlayState.UNKNOWN, dtype=np.uint8)
            for t_frame, _, target in transitions:
                pos = int(np.searchsorted(p_fids, t_frame, side="left"))
                if pos < len(p_fids):
                    p_states[pos:] = np.uint8(target)

            # Conservative ball-observation cross-check:
            # active-play claim without an observed ball -> UNKNOWN
            p_ball_obs = tracking.ball_obs_status[p_idx] == ObservationStatus.OBSERVED
            unconfirmed_active = (p_states == PlayState.ACTIVE_ESTIMATED) & (~p_ball_obs)
            p_states[unconfirmed_active] = np.uint8(PlayState.UNKNOWN)

            states[p_idx] = p_states

    # Pre-kickoff mask always takes precedence over event-derived state
    states[pre_ko] = np.uint8(PlayState.PRE_KICKOFF)

    counts = tuple((s.name, int((states == int(s)).sum())) for s in PlayState)
    pcts = tuple(
        (s.name, (float((states == int(s)).sum()) / n * 100.0) if n > 0 else 0.0) for s in PlayState
    )
    meta = PlayStateMetadata(
        match_id=tracking.metadata.match_id,
        is_estimated=True,
        method="event_state_machine_with_ball_obs_crosscheck",
        note=(
            "All states are conservative heuristic ESTIMATES derived from events and "
            "ball_obs_status — never authoritative ground truth."
        ),
        counts=counts,
        percentages=pcts,
    )
    return PlayStateResult(
        frame_ids=_freeze(tracking.frame_ids.copy()),
        timestamps_s=_freeze(tracking.timestamps_s.copy()),
        periods=_freeze(tracking.periods.copy()),
        states=_freeze(states),
        metadata=meta,
    )
