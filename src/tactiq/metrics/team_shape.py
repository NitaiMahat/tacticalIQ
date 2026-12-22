"""Per-team, per-frame spatial shape metrics in float64 metric_center coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from tactiq.coordinates import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    identify_coordinate_system,
    transform_xy,
)
from tactiq.tracking import (
    AttackingDirectionInfo,
    DimensionSource,
    ObservationStatus,
    TrackingData,
)


@dataclass(frozen=True)
class TeamShapeMetadata:
    """Provenance and configuration metadata for TeamShapeMetrics."""

    match_id: str
    team_id: str
    coordinate_system: str
    pitch_length_m: float
    pitch_width_m: float
    pitch_dimensions_source: DimensionSource
    exclude_inferred_gk: bool
    excluded_gk_slots: tuple[int, ...]
    included_slots: tuple[int, ...]
    min_players: int
    percentile_bounds: tuple[float, float]
    deduplicate_exact_overlaps: bool
    max_team_players: int
    overlap_deduped_frames: int
    colocated_normal_frames: int
    attacking_direction_by_period: tuple[tuple[int, AttackingDirectionInfo], ...]
    uses_inferred_attack_direction: bool
    dtype: str = "float64"


@dataclass(frozen=True)
class TeamShapeMetrics:
    """Read-only per-frame team shape arrays in meters / square meters (float64)."""

    frame_ids: np.ndarray  # [T] int32
    timestamps_s: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    centroid: np.ndarray  # [T, 2] float64 (m)
    width: np.ndarray  # [T] float64 (m, y-span max - min)
    length: np.ndarray  # [T] float64 (m, x-span max - min)
    width_trimmed: np.ndarray  # [T] float64 (m, percentile y-span)
    length_trimmed: np.ndarray  # [T] float64 (m, percentile x-span)
    spread: np.ndarray  # [T] float64 (m, mean distance to centroid)
    convex_hull_area: np.ndarray  # [T] float64 (m^2)
    defensive_line_deepest: np.ndarray  # [T] float64 (m from own goal line)
    defensive_line_back4_mean: np.ndarray  # [T] float64 (m from own goal line)
    n_observed: np.ndarray  # [T] uint8 (after optional overlap dedup)
    overlap_deduped: np.ndarray  # [T] bool
    metadata: TeamShapeMetadata


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _resolve_pitch_dims(
    data: TrackingData,
    pitch_length_m: float | None,
    pitch_width_m: float | None,
    pitch_dimensions_source: DimensionSource | None,
) -> tuple[float, float, DimensionSource]:
    spec = data.coordinate_spec
    if pitch_length_m is not None or pitch_width_m is not None:
        if pitch_length_m is None or pitch_width_m is None:
            raise ValueError("Provide both pitch_length_m and pitch_width_m together")
        src: DimensionSource = (
            pitch_dimensions_source if pitch_dimensions_source is not None else "assumed"
        )
        return float(pitch_length_m), float(pitch_width_m), src
    if spec.pitch_length_m is not None and spec.pitch_width_m is not None:
        src = (
            pitch_dimensions_source
            if pitch_dimensions_source is not None
            else spec.pitch_dimensions_source
        )
        return float(spec.pitch_length_m), float(spec.pitch_width_m), src
    src = pitch_dimensions_source if pitch_dimensions_source is not None else "assumed"
    return DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, src


def _convex_hull_area_2d(pts: np.ndarray) -> float:
    """Return 2D convex hull area in m^2 via scipy.spatial.ConvexHull, or NaN if degenerate."""
    if pts.shape[0] < 3:
        return float("nan")
    try:
        hull = ConvexHull(pts)
    except QhullError:
        return float("nan")
    # In 2D, SciPy stores polygon area in `hull.volume` and perimeter in `hull.area`.
    area = float(hull.volume)
    return area if (np.isfinite(area) and area > 0.0) else float("nan")


def compute_team_shape(
    data: TrackingData,
    team_id: str,
    *,
    exclude_inferred_gk: bool = True,
    min_players: int = 10,
    percentile_bounds: tuple[float, float] = (5.0, 95.0),
    deduplicate_exact_overlaps: bool = True,
    max_team_players: int = 11,
    compute_convex_hull: bool = True,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    pitch_dimensions_source: DimensionSource | None = None,
) -> TeamShapeMetrics:
    """Compute per-frame team shape metrics in float64 `metric_center` coordinates.

    Does not mutate `data` or its read-only arrays. Frames with fewer than
    `min_players` observed (deduplicated) included players yield `NaN` across
    spatial metrics. Defensive line metrics are measured as distance from the
    team's own goal line using `team.attacking_direction_by_period` (marked
    explicitly as inferred in metadata when `source == 'inferred_gk'`).
    """
    if min_players < 1:
        raise ValueError(f"min_players must be >= 1, got {min_players}")
    p_lo, p_hi = percentile_bounds
    if not (0.0 <= p_lo < p_hi <= 100.0):
        raise ValueError(
            f"percentile_bounds must satisfy 0 <= lo < hi <= 100, got {percentile_bounds}"
        )

    team_meta = next((t for t in data.teams if t.team_id == team_id), None)
    if team_meta is None:
        raise KeyError(f"Unknown team_id: {team_id!r}")

    team_slots = data.team_slot_indices(team_id)
    excluded_gk: list[int] = []
    included_slots: list[int] = []
    for raw_slot in team_slots:
        slot = int(raw_slot)
        pm = data.players[slot]
        if exclude_inferred_gk and pm.role_hint == "goalkeeper":
            excluded_gk.append(slot)
        else:
            included_slots.append(slot)

    source_sys = identify_coordinate_system(data.coordinate_spec)
    length_m, width_m, dim_source = _resolve_pitch_dims(
        data, pitch_length_m, pitch_width_m, pitch_dimensions_source
    )
    half_len = length_m / 2.0

    n_frames = data.n_frames
    centroid = np.full((n_frames, 2), np.nan, dtype=np.float64)
    width = np.full(n_frames, np.nan, dtype=np.float64)
    length = np.full(n_frames, np.nan, dtype=np.float64)
    width_trimmed = np.full(n_frames, np.nan, dtype=np.float64)
    length_trimmed = np.full(n_frames, np.nan, dtype=np.float64)
    spread = np.full(n_frames, np.nan, dtype=np.float64)
    hull_area = np.full(n_frames, np.nan, dtype=np.float64)
    def_deepest = np.full(n_frames, np.nan, dtype=np.float64)
    def_back4 = np.full(n_frames, np.nan, dtype=np.float64)
    n_observed = np.zeros(n_frames, dtype=np.uint8)
    overlap_deduped = np.zeros(n_frames, dtype=bool)

    uses_inferred_dir = any(
        info.source == "inferred_gk" for _, info in team_meta.attacking_direction_by_period
    )
    dir_map: dict[int, str] = {
        int(p): info.direction for p, info in team_meta.attacking_direction_by_period
    }

    if n_frames > 0 and included_slots:
        slots_arr = np.asarray(included_slots, dtype=np.intp)
        raw_sub = data.player_xy[:, slots_arr, :]
        obs_sub = data.player_obs_status[:, slots_arr] == ObservationStatus.OBSERVED
        # Convert selected slots once in float64 without touching source arrays
        xy_m = transform_xy(
            raw_sub, source_sys, "metric_center", length_m, width_m, dtype=np.float64
        )
        # Ensure non-OBSERVED entries (e.g., PARTIAL_PAIR) cannot enter aggregation
        xy_m[~obs_sub] = np.nan

        raw_counts = obs_sub.sum(axis=1)
        raw_team_obs = (data.player_obs_status[:, team_slots] == ObservationStatus.OBSERVED).sum(
            axis=1
        )
        # Only deduplicate exact-coordinate pairs when the team exceeds `max_team_players`
        # (suspected 1-frame substitution handoff overlaps). On ordinary <= max_team_players
        # frames, exact co-location reflects merged optical tracks / close contact, NOT an
        # extra player — preserve all players and count those frames diagnostically.
        n_observed[:] = raw_counts.astype(np.uint8)
        dup_frames: list[int] = []
        colocated_normal_count = 0
        for t in np.flatnonzero(raw_counts >= 2):
            pts = xy_m[t, obs_sub[t]]
            order = np.lexsort((pts[:, 1], pts[:, 0]))
            s_pts = pts[order]
            has_dup = bool(
                np.any((s_pts[1:, 0] == s_pts[:-1, 0]) & (s_pts[1:, 1] == s_pts[:-1, 1]))
            )
            if not has_dup:
                continue
            if deduplicate_exact_overlaps and int(raw_team_obs[t]) > max_team_players:
                dup_frames.append(int(t))
            else:
                colocated_normal_count += 1

        dup_mask = np.zeros(n_frames, dtype=bool)
        if dup_frames:
            dup_mask[dup_frames] = True

        # Vectorized path for all non-duplicate frames meeting min_players
        vec_valid = (~dup_mask) & (raw_counts >= min_players)
        if np.any(vec_valid):
            v_xy = xy_m[vec_valid]
            v_obs = obs_sub[vec_valid]
            v_counts = raw_counts[vec_valid].astype(np.float64)

            # Safe nan-aware reductions (only valid rows enter)
            v_xy_zero = np.where(v_obs[..., None], v_xy, 0.0)
            v_cent = v_xy_zero.sum(axis=1) / v_counts[:, None]
            centroid[vec_valid] = v_cent

            x_vals = v_xy[..., 0]
            y_vals = v_xy[..., 1]
            length[vec_valid] = np.nanmax(x_vals, axis=1) - np.nanmin(x_vals, axis=1)
            width[vec_valid] = np.nanmax(y_vals, axis=1) - np.nanmin(y_vals, axis=1)
            l_pct = np.nanpercentile(x_vals, [p_lo, p_hi], axis=1)
            w_pct = np.nanpercentile(y_vals, [p_lo, p_hi], axis=1)
            length_trimmed[vec_valid] = l_pct[1] - l_pct[0]
            width_trimmed[vec_valid] = w_pct[1] - w_pct[0]

            diff = v_xy - v_cent[:, None, :]
            dists = np.hypot(diff[..., 0], diff[..., 1])
            spread[vec_valid] = np.nansum(dists, axis=1) / v_counts

            # Defensive line distances relative to own goal line
            v_periods = data.periods[vec_valid]
            v_deep = np.full(int(vec_valid.sum()), np.nan, dtype=np.float64)
            v_b4 = np.full(int(vec_valid.sum()), np.nan, dtype=np.float64)
            for p_val in np.unique(v_periods):
                direction = dir_map.get(int(p_val), "unknown")
                if direction not in ("+x", "-x"):
                    continue
                pm = v_periods == p_val
                px = x_vals[pm]
                own_dist = (px + half_len) if direction == "+x" else (half_len - px)
                v_deep[pm] = np.nanmin(own_dist, axis=1)
                # NaNs sort to the end, so first 4 columns are smallest 4 distances
                own_sorted = np.sort(own_dist, axis=1)
                enough_b4 = (v_counts[pm] >= 4) & (own_sorted.shape[1] >= 4)
                if np.any(enough_b4):
                    b4_vals = np.full(int(pm.sum()), np.nan, dtype=np.float64)
                    b4_vals[enough_b4] = np.mean(own_sorted[enough_b4, :4], axis=1)
                    v_b4[pm] = b4_vals
            def_deepest[vec_valid] = v_deep
            def_back4[vec_valid] = v_b4

        # Exact per-frame path for frames containing duplicate coordinates
        for t in dup_frames:
            pts = xy_m[t, obs_sub[t]]
            unique_pts = np.unique(pts, axis=0)
            if unique_pts.shape[0] < pts.shape[0]:
                overlap_deduped[t] = True
            n_obs = unique_pts.shape[0]
            n_observed[t] = np.uint8(n_obs)
            if n_obs < min_players:
                continue
            cent = unique_pts.mean(axis=0)
            centroid[t] = cent
            length[t] = float(unique_pts[:, 0].max() - unique_pts[:, 0].min())
            width[t] = float(unique_pts[:, 1].max() - unique_pts[:, 1].min())
            l_lo, l_hi = np.percentile(unique_pts[:, 0], [p_lo, p_hi])
            w_lo, w_hi = np.percentile(unique_pts[:, 1], [p_lo, p_hi])
            length_trimmed[t] = float(l_hi - l_lo)
            width_trimmed[t] = float(w_hi - w_lo)
            spread[t] = float(
                np.mean(np.hypot(unique_pts[:, 0] - cent[0], unique_pts[:, 1] - cent[1]))
            )

            direction = dir_map.get(int(data.periods[t]), "unknown")
            if direction == "+x":
                own_dist = unique_pts[:, 0] + half_len
                def_deepest[t] = float(own_dist.min())
                if n_obs >= 4:
                    def_back4[t] = float(np.sort(own_dist)[:4].mean())
            elif direction == "-x":
                own_dist = half_len - unique_pts[:, 0]
                def_deepest[t] = float(own_dist.min())
                if n_obs >= 4:
                    def_back4[t] = float(np.sort(own_dist)[:4].mean())

            if compute_convex_hull:
                hull_area[t] = _convex_hull_area_2d(unique_pts)

        # Convex hull area for non-duplicate valid frames
        if compute_convex_hull and np.any(vec_valid):
            for t in np.flatnonzero(vec_valid):
                pts = xy_m[t, obs_sub[t]]
                hull_area[t] = _convex_hull_area_2d(pts)

    meta = TeamShapeMetadata(
        match_id=data.metadata.match_id,
        team_id=team_id,
        coordinate_system="metric_center",
        pitch_length_m=length_m,
        pitch_width_m=width_m,
        pitch_dimensions_source=dim_source,
        exclude_inferred_gk=exclude_inferred_gk,
        excluded_gk_slots=tuple(excluded_gk),
        included_slots=tuple(included_slots),
        min_players=min_players,
        percentile_bounds=(float(p_lo), float(p_hi)),
        deduplicate_exact_overlaps=deduplicate_exact_overlaps,
        max_team_players=max_team_players,
        overlap_deduped_frames=int(overlap_deduped.sum()),
        colocated_normal_frames=colocated_normal_count if (n_frames > 0 and included_slots) else 0,
        attacking_direction_by_period=team_meta.attacking_direction_by_period,
        uses_inferred_attack_direction=uses_inferred_dir,
        dtype="float64",
    )

    return TeamShapeMetrics(
        frame_ids=_freeze(data.frame_ids.copy()),
        timestamps_s=_freeze(data.timestamps_s.copy()),
        periods=_freeze(data.periods.copy()),
        centroid=_freeze(centroid),
        width=_freeze(width),
        length=_freeze(length),
        width_trimmed=_freeze(width_trimmed),
        length_trimmed=_freeze(length_trimmed),
        spread=_freeze(spread),
        convex_hull_area=_freeze(hull_area),
        defensive_line_deepest=_freeze(def_deepest),
        defensive_line_back4_mean=_freeze(def_back4),
        n_observed=_freeze(n_observed),
        overlap_deduped=_freeze(overlap_deduped),
        metadata=meta,
    )
