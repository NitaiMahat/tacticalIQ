"""Provider-independent tracking data model (DEC-008 refined hybrid core)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Literal

import numpy as np
import pandas as pd


class ObservationStatus(IntEnum):
    """Per-entity observation availability at a given frame."""

    OBSERVED = 0
    MISSING = 1
    PARTIAL_PAIR = 2


class ParticipationStatus(IntEnum):
    """Authoritative on-pitch participation state (never inferred into confirmed)."""

    UNKNOWN = 0
    CONFIRMED_ACTIVE = 1
    CONFIRMED_INACTIVE = 2


class EstimateSource(IntEnum):
    """Provenance enum reserved for future reconstruction layers (unused in raw storage)."""

    NONE = 0
    INTERPOLATED = 1
    EXTRAPOLATED = 2
    MODEL_ESTIMATED = 3


class FrameFlag(IntFlag):
    """Non-destructive bitmask flags describing observed frame-level anomalies."""

    NONE = 0
    TEAM_COUNT_GT_11 = 1 << 0
    TEAM_COUNT_LT_11 = 1 << 1
    PERIOD_BOUNDARY = 1 << 2
    OOB_PLAYER = 1 << 3
    OOB_BALL = 1 << 4
    PARTIAL_PLAYER_PAIR = 1 << 5
    PARTIAL_BALL_PAIR = 1 << 6
    BALL_MISSING = 1 << 7


CoordinateUnit = Literal["normalized", "meters", "pixels"]
CoordinateOrigin = Literal["top_left", "bottom_left", "center"]
XDirection = Literal["right", "left"]
YDirection = Literal["down", "up"]
DimensionSource = Literal["provider_documented", "measured", "assumed", "unknown"]
DirectionSource = Literal["provider", "inferred_gk", "unknown"]


@dataclass(frozen=True)
class CoordinateSpec:
    """Explicit description of coordinate units, origin, axis orientation, and pitch scale."""

    unit: CoordinateUnit
    origin: CoordinateOrigin
    x_direction: XDirection
    y_direction: YDirection
    pitch_length_m: float | None = None
    pitch_width_m: float | None = None
    pitch_dimensions_source: DimensionSource = "unknown"
    nominal_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    is_clipped: bool = False
    is_direction_normalized: bool = False


@dataclass(frozen=True)
class AttackingDirectionInfo:
    """Period-level attacking direction with explicit provenance."""

    direction: Literal["+x", "-x", "unknown"]
    source: DirectionSource = "unknown"


@dataclass(frozen=True)
class TeamMetadata:
    """Team identity and optional per-period attacking direction metadata."""

    team_id: str
    raw_label: str
    name: str | None = None
    attacking_direction_by_period: tuple[tuple[int, AttackingDirectionInfo], ...] = ()

    def attacking_direction(self, period: int) -> AttackingDirectionInfo:
        """Return attacking direction info for a period, or unknown if absent."""
        for p, info in self.attacking_direction_by_period:
            if p == period:
                return info
        return AttackingDirectionInfo(direction="unknown", source="unknown")


@dataclass(frozen=True)
class PlayerMetadata:
    """Stable slot metadata linking array axis index to player and team identity."""

    slot_index: int
    player_id: str
    team_id: str
    jersey_number: int | str | None = None
    provider_label: str = ""
    role_hint: str | None = None
    role_source: DirectionSource = "unknown"


@dataclass(frozen=True)
class InferredSubstitutionSpan:
    """Unconfirmed substitution boundary inferred from complementary observation spans."""

    team_id: str
    out_player_id: str
    in_player_id: str
    boundary_frame_id: int
    overlap_frames: int
    gap_frames: int
    exact_coord_overlap: bool
    method: str = "complementary_observation_span"
    confirmed: bool = False


@dataclass(frozen=True)
class MatchMetadata:
    """Provenance and structural metadata for a loaded match."""

    match_id: str
    provider: str
    source_checksums: tuple[tuple[str, str], ...] = ()
    sampling_rate_hz: float | None = None
    nominal_dt_s: float | None = None
    schema_version: str = "1.0.0"
    ingestion_version: str = "0.1.0"
    source_format: str = ""
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrameSnapshot:
    """Read-only view of a single synchronized tracking frame."""

    index: int
    frame_id: int
    timestamp_s: float
    period: int
    flags: FrameFlag
    player_xy: np.ndarray
    player_obs_status: np.ndarray
    player_part_status: np.ndarray
    ball_xy: np.ndarray
    ball_obs_status: ObservationStatus


def classify_coord_pairs(xy: np.ndarray) -> np.ndarray:
    """Classify last-axis (x, y) pairs into ObservationStatus uint8 codes."""
    if xy.ndim < 1 or xy.shape[-1] != 2:
        raise ValueError(f"Expected coordinate array ending in size 2, got shape {xy.shape}")
    finite = np.isfinite(xy)
    both = finite[..., 0] & finite[..., 1]
    either = finite[..., 0] | finite[..., 1]
    status = np.full(xy.shape[:-1], ObservationStatus.MISSING, dtype=np.uint8)
    status[either & ~both] = ObservationStatus.PARTIAL_PAIR
    status[both] = ObservationStatus.OBSERVED
    return status


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    """Return a read-only view without copying when possible."""
    if not arr.flags.writeable:
        return arr
    view = arr.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class TrackingData:
    """Canonical in-memory tracking representation with read-only NumPy core.

    Arrays are made non-writeable on construction so transformations and
    visualizations cannot silently mutate source observations.
    """

    player_xy: np.ndarray
    player_obs_status: np.ndarray
    player_part_status: np.ndarray
    ball_xy: np.ndarray
    ball_obs_status: np.ndarray
    frame_ids: np.ndarray
    timestamps_s: np.ndarray
    periods: np.ndarray
    frame_flags: np.ndarray
    coordinate_spec: CoordinateSpec
    metadata: MatchMetadata
    teams: tuple[TeamMetadata, ...]
    players: tuple[PlayerMetadata, ...]
    events: pd.DataFrame | None = None
    inferred_substitutions: tuple[InferredSubstitutionSpan, ...] = ()
    _player_id_to_slot: dict[str, int] = field(init=False, repr=False, compare=False)
    _team_id_to_slots: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._validate()
        for name in (
            "player_xy",
            "player_obs_status",
            "player_part_status",
            "ball_xy",
            "ball_obs_status",
            "frame_ids",
            "timestamps_s",
            "periods",
            "frame_flags",
        ):
            object.__setattr__(self, name, _freeze_array(getattr(self, name)))

        id_to_slot = {p.player_id: p.slot_index for p in self.players}
        team_to_slots: dict[str, list[int]] = {t.team_id: [] for t in self.teams}
        for p in self.players:
            team_to_slots[p.team_id].append(p.slot_index)
        frozen_team_slots = {}
        for tid, slots in team_to_slots.items():
            arr = np.asarray(slots, dtype=np.intp)
            arr.flags.writeable = False
            frozen_team_slots[tid] = arr

        object.__setattr__(self, "_player_id_to_slot", id_to_slot)
        object.__setattr__(self, "_team_id_to_slots", frozen_team_slots)

    def _validate(self) -> None:
        if self.player_xy.ndim != 3 or self.player_xy.shape[2] != 2:
            raise ValueError(f"player_xy must have shape [T, N, 2], got {self.player_xy.shape}")
        n_frames, n_players, _ = self.player_xy.shape

        if self.player_xy.dtype not in (np.float32, np.float64):
            raise ValueError(
                f"player_xy dtype must be float32 or float64, got {self.player_xy.dtype}"
            )
        if self.ball_xy.dtype not in (np.float32, np.float64):
            raise ValueError(f"ball_xy dtype must be float32 or float64, got {self.ball_xy.dtype}")

        expected_shapes = {
            "player_obs_status": (n_frames, n_players),
            "player_part_status": (n_frames, n_players),
            "ball_xy": (n_frames, 2),
            "ball_obs_status": (n_frames,),
            "frame_ids": (n_frames,),
            "timestamps_s": (n_frames,),
            "periods": (n_frames,),
            "frame_flags": (n_frames,),
        }
        for name, shape in expected_shapes.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} must have shape {shape}, got {actual}")

        expected_dtypes = {
            "player_obs_status": np.uint8,
            "player_part_status": np.uint8,
            "ball_obs_status": np.uint8,
            "frame_ids": np.int32,
            "timestamps_s": np.float64,
            "periods": np.uint8,
            "frame_flags": np.uint16,
        }
        for name, dtype in expected_dtypes.items():
            actual_dt = getattr(self, name).dtype
            if actual_dt != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {actual_dt}")

        # Validate metadata alignment
        team_ids = [t.team_id for t in self.teams]
        if len(set(team_ids)) != len(team_ids):
            raise ValueError(f"Duplicate team_id in teams: {team_ids}")
        team_set = set(team_ids)

        if len(self.players) != n_players:
            raise ValueError(f"len(players)={len(self.players)} does not match N={n_players}")
        seen_player_ids: set[str] = set()
        for expected_idx, player in enumerate(self.players):
            if player.slot_index != expected_idx:
                raise ValueError(
                    f"Player {player.player_id} slot_index={player.slot_index} "
                    f"does not match position {expected_idx}"
                )
            if player.player_id in seen_player_ids:
                raise ValueError(f"Duplicate player_id: {player.player_id}")
            seen_player_ids.add(player.player_id)
            if player.team_id not in team_set:
                raise ValueError(
                    f"Player {player.player_id} references unknown team_id={player.team_id!r}"
                )

        # Validate frame IDs and timestamps (strictly increasing; do not silently sort)
        if n_frames > 0:
            if not np.all(np.isfinite(self.timestamps_s)):
                raise ValueError("timestamps_s must contain only finite values")
            if n_frames > 1:
                if not np.all(np.diff(self.frame_ids) > 0):
                    raise ValueError("frame_ids must be strictly increasing without duplicates")
                if not np.all(np.diff(self.timestamps_s) > 0):
                    raise ValueError("timestamps_s must be strictly increasing without duplicates")

        # Validate status enum bounds and exact coordinate-pair consistency
        valid_obs = {int(s) for s in ObservationStatus}
        valid_part = {int(s) for s in ParticipationStatus}
        if n_frames > 0:
            if n_players > 0:
                if not set(np.unique(self.player_obs_status)).issubset(valid_obs):
                    raise ValueError("player_obs_status contains invalid enum code")
                if not set(np.unique(self.player_part_status)).issubset(valid_part):
                    raise ValueError("player_part_status contains invalid enum code")
                expected_p_status = classify_coord_pairs(self.player_xy)
                if not np.array_equal(self.player_obs_status, expected_p_status):
                    raise ValueError("player_obs_status is inconsistent with player_xy finiteness")
            if not set(np.unique(self.ball_obs_status)).issubset(valid_obs):
                raise ValueError("ball_obs_status contains invalid enum code")
            expected_b_status = classify_coord_pairs(self.ball_xy)
            if not np.array_equal(self.ball_obs_status, expected_b_status):
                raise ValueError("ball_obs_status is inconsistent with ball_xy finiteness")

    @property
    def n_frames(self) -> int:
        return int(self.player_xy.shape[0])

    @property
    def n_players(self) -> int:
        return int(self.player_xy.shape[1])

    def team_slot_indices(self, team_id: str) -> np.ndarray:
        """Return read-only array of slot indices belonging to `team_id`."""
        if team_id not in self._team_id_to_slots:
            raise KeyError(
                f"Unknown team_id: {team_id!r}. Available: {list(self._team_id_to_slots)}"
            )
        return self._team_id_to_slots[team_id]

    def team_players(self, team_id: str) -> tuple[PlayerMetadata, ...]:
        """Return player metadata entries belonging to `team_id` in slot order."""
        return tuple(self.players[int(i)] for i in self.team_slot_indices(team_id))

    def player_slot_index(self, player_id: str) -> int:
        """Return slot index for `player_id`."""
        if player_id not in self._player_id_to_slot:
            raise KeyError(f"Unknown player_id: {player_id!r}")
        return self._player_id_to_slot[player_id]

    def team_xy(self, team_id: str) -> np.ndarray:
        """Return coordinates [T, N_team, 2] for one team (fancy-indexed copy)."""
        return self.player_xy[:, self.team_slot_indices(team_id), :]

    def observed_player_mask(self, team_id: str | None = None) -> np.ndarray:
        """Return boolean mask where player coordinates are complete observed pairs."""
        if team_id is None:
            return self.player_obs_status == ObservationStatus.OBSERVED
        return (
            self.player_obs_status[:, self.team_slot_indices(team_id)] == ObservationStatus.OBSERVED
        )

    def observed_ball_mask(self) -> np.ndarray:
        """Return boolean mask where ball coordinates are complete observed pairs."""
        return self.ball_obs_status == ObservationStatus.OBSERVED

    def frame_index(self, frame_id: int) -> int:
        """Translate a provider `frame_id` into its 0-based array index (O(log T))."""
        idx = int(np.searchsorted(self.frame_ids, frame_id))
        if idx >= self.n_frames or int(self.frame_ids[idx]) != frame_id:
            raise KeyError(f"frame_id {frame_id} not found in TrackingData")
        return idx

    def get_frame_by_index(self, idx: int) -> FrameSnapshot:
        """Return a zero-copy read-only view for 0-based array index `idx`."""
        if idx < -self.n_frames or idx >= self.n_frames:
            raise IndexError(f"Array index {idx} out of bounds for {self.n_frames} frames")
        norm_idx = idx if idx >= 0 else self.n_frames + idx
        return FrameSnapshot(
            index=norm_idx,
            frame_id=int(self.frame_ids[norm_idx]),
            timestamp_s=float(self.timestamps_s[norm_idx]),
            period=int(self.periods[norm_idx]),
            flags=FrameFlag(int(self.frame_flags[norm_idx])),
            player_xy=self.player_xy[norm_idx],
            player_obs_status=self.player_obs_status[norm_idx],
            player_part_status=self.player_part_status[norm_idx],
            ball_xy=self.ball_xy[norm_idx],
            ball_obs_status=ObservationStatus(int(self.ball_obs_status[norm_idx])),
        )

    def get_frame_by_id(self, frame_id: int) -> FrameSnapshot:
        """Return a zero-copy read-only view for provider `frame_id`."""
        return self.get_frame_by_index(self.frame_index(frame_id))

    def player_trajectory(self, player_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return zero-copy `(xy [T, 2], obs_status [T])` views for `player_id`."""
        slot = self.player_slot_index(player_id)
        return self.player_xy[:, slot, :], self.player_obs_status[:, slot]

    def slice_indices(self, start: int, stop: int) -> TrackingData:
        """Return a zero-copy sliced TrackingData covering array indices `[start, stop)`."""
        if start < 0 or stop > self.n_frames or start > stop:
            raise ValueError(f"Invalid slice bounds [{start}, {stop}) for {self.n_frames} frames")
        sl = slice(start, stop)
        sub_events = None
        if self.events is not None and stop > start:
            f_lo = int(self.frame_ids[start])
            f_hi = int(self.frame_ids[stop - 1])
            mask = (self.events["start_frame_id"] >= f_lo) & (self.events["start_frame_id"] <= f_hi)
            sub_events = self.events.loc[mask].copy()
        elif self.events is not None:
            sub_events = self.events.iloc[0:0].copy()
        return TrackingData(
            player_xy=self.player_xy[sl],
            player_obs_status=self.player_obs_status[sl],
            player_part_status=self.player_part_status[sl],
            ball_xy=self.ball_xy[sl],
            ball_obs_status=self.ball_obs_status[sl],
            frame_ids=self.frame_ids[sl],
            timestamps_s=self.timestamps_s[sl],
            periods=self.periods[sl],
            frame_flags=self.frame_flags[sl],
            coordinate_spec=self.coordinate_spec,
            metadata=self.metadata,
            teams=self.teams,
            players=self.players,
            events=sub_events,
            inferred_substitutions=self.inferred_substitutions,
        )

    def slice_frames(self, start_frame_id: int, end_frame_id: int) -> TrackingData:
        """Return a zero-copy subset for inclusive provider frame ID range."""
        if start_frame_id > end_frame_id:
            raise ValueError(f"start_frame_id ({start_frame_id}) > end_frame_id ({end_frame_id})")
        start = int(np.searchsorted(self.frame_ids, start_frame_id, side="left"))
        stop = int(np.searchsorted(self.frame_ids, end_frame_id, side="right"))
        return self.slice_indices(start, stop)

    def slice_time(self, start_time_s: float, end_time_s: float) -> TrackingData:
        """Return a zero-copy subset for inclusive timestamp range in seconds."""
        if start_time_s > end_time_s:
            raise ValueError(f"start_time_s ({start_time_s}) > end_time_s ({end_time_s})")
        start = int(np.searchsorted(self.timestamps_s, start_time_s, side="left"))
        stop = int(np.searchsorted(self.timestamps_s, end_time_s, side="right"))
        return self.slice_indices(start, stop)

    def _resolve_slots(
        self,
        team_id: str | None = None,
        player_ids: list[str] | tuple[str, ...] | None = None,
    ) -> np.ndarray:
        if team_id is not None and player_ids is not None:
            team_set = set(self.team_slot_indices(team_id).tolist())
            chosen = [self.player_slot_index(pid) for pid in player_ids]
            for pid, slot in zip(player_ids, chosen, strict=True):
                if slot not in team_set:
                    raise ValueError(f"Player {pid} does not belong to team {team_id!r}")
            return np.asarray(chosen, dtype=np.intp)
        if team_id is not None:
            return self.team_slot_indices(team_id)
        if player_ids is not None:
            return np.asarray([self.player_slot_index(pid) for pid in player_ids], dtype=np.intp)
        return np.arange(self.n_players, dtype=np.intp)

    def to_long_dataframe(
        self,
        frame_indices: np.ndarray | slice | None = None,
        team_id: str | None = None,
        player_ids: list[str] | tuple[str, ...] | None = None,
        observed_only: bool = False,
        categorical: bool = True,
    ) -> pd.DataFrame:
        """Materialize a tidy player-frame DataFrame on demand."""
        t_idx = (
            np.arange(self.n_frames, dtype=np.intp)
            if frame_indices is None
            else (
                np.arange(*frame_indices.indices(self.n_frames), dtype=np.intp)
                if isinstance(frame_indices, slice)
                else np.asarray(frame_indices, dtype=np.intp)
            )
        )
        slots = self._resolve_slots(team_id=team_id, player_ids=player_ids)
        n_t = len(t_idx)
        n_s = len(slots)

        xy_sub = self.player_xy[np.ix_(t_idx, slots)]
        obs_sub = self.player_obs_status[np.ix_(t_idx, slots)]
        part_sub = self.player_part_status[np.ix_(t_idx, slots)]

        if observed_only:
            row_i, col_j = np.nonzero(obs_sub == ObservationStatus.OBSERVED)
            sel_t = t_idx[row_i]
            sel_s = slots[col_j]
            x_col = xy_sub[row_i, col_j, 0]
            y_col = xy_sub[row_i, col_j, 1]
            obs_col = obs_sub[row_i, col_j]
            part_col = part_sub[row_i, col_j]
        else:
            sel_t = np.repeat(t_idx, n_s)
            sel_s = np.tile(slots, n_t)
            x_col = xy_sub[:, :, 0].reshape(-1)
            y_col = xy_sub[:, :, 1].reshape(-1)
            obs_col = obs_sub.reshape(-1)
            part_col = part_sub.reshape(-1)

        obs_labels = np.array([s.name.lower() for s in ObservationStatus], dtype=object)
        part_labels = np.array([s.name.lower() for s in ParticipationStatus], dtype=object)
        player_team_ids = np.array([p.team_id for p in self.players], dtype=object)
        player_ids_arr = np.array([p.player_id for p in self.players], dtype=object)

        if categorical:
            match_col = pd.Categorical.from_codes(
                np.zeros(len(sel_t), dtype=np.int8), categories=[self.metadata.match_id]
            )
            team_col = pd.Categorical.from_codes(
                np.searchsorted(sorted(t.team_id for t in self.teams), player_team_ids[sel_s]),
                categories=sorted(t.team_id for t in self.teams),
            )
            pid_cats = [p.player_id for p in self.players]
            pid_col = pd.Categorical.from_codes(sel_s, categories=pid_cats)
            obs_series = pd.Categorical.from_codes(obs_col, categories=obs_labels.tolist())
            part_series = pd.Categorical.from_codes(part_col, categories=part_labels.tolist())
        else:
            match_col = np.full(len(sel_t), self.metadata.match_id, dtype=object)
            team_col = player_team_ids[sel_s]
            pid_col = player_ids_arr[sel_s]
            obs_series = obs_labels[obs_col]
            part_series = part_labels[part_col]

        return pd.DataFrame(
            {
                "match_id": match_col,
                "period": self.periods[sel_t],
                "frame_id": self.frame_ids[sel_t],
                "timestamp_s": self.timestamps_s[sel_t],
                "team_id": team_col,
                "player_id": pid_col,
                "x": x_col,
                "y": y_col,
                "observation_status": obs_series,
                "participation_status": part_series,
            }
        )

    def to_wide_dataframe(
        self,
        frame_indices: np.ndarray | slice | None = None,
        team_id: str | None = None,
        include_ball: bool = True,
    ) -> pd.DataFrame:
        """Materialize a wide-format DataFrame on demand."""
        t_idx = (
            np.arange(self.n_frames, dtype=np.intp)
            if frame_indices is None
            else (
                np.arange(*frame_indices.indices(self.n_frames), dtype=np.intp)
                if isinstance(frame_indices, slice)
                else np.asarray(frame_indices, dtype=np.intp)
            )
        )
        slots = self._resolve_slots(team_id=team_id)
        cols: dict[str, np.ndarray] = {
            "period": self.periods[t_idx],
            "frame_id": self.frame_ids[t_idx],
            "timestamp_s": self.timestamps_s[t_idx],
        }
        for slot in slots:
            pid = self.players[int(slot)].player_id
            cols[f"{pid}_x"] = self.player_xy[t_idx, slot, 0]
            cols[f"{pid}_y"] = self.player_xy[t_idx, slot, 1]
        if include_ball:
            cols["ball_x"] = self.ball_xy[t_idx, 0]
            cols["ball_y"] = self.ball_xy[t_idx, 1]
        return pd.DataFrame(cols)

    def memory_breakdown(self) -> dict[str, int]:
        """Return exact byte sizes of resident NumPy arrays and optional events DataFrame."""
        sizes = {
            "player_xy": int(self.player_xy.nbytes),
            "player_obs_status": int(self.player_obs_status.nbytes),
            "player_part_status": int(self.player_part_status.nbytes),
            "ball_xy": int(self.ball_xy.nbytes),
            "ball_obs_status": int(self.ball_obs_status.nbytes),
            "frame_ids": int(self.frame_ids.nbytes),
            "timestamps_s": int(self.timestamps_s.nbytes),
            "periods": int(self.periods.nbytes),
            "frame_flags": int(self.frame_flags.nbytes),
        }
        sizes["arrays_total"] = sum(sizes.values())
        sizes["events_df"] = (
            int(self.events.memory_usage(deep=True).sum()) if self.events is not None else 0
        )
        sizes["total"] = sizes["arrays_total"] + sizes["events_df"]
        return sizes
