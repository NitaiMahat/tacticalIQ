"""Transparent, non-destructive missing-position imputation baselines.

All baselines:
  - Return a **new** read-only `ImputationResult` (never mutate input `TrackingData`).
  - Leave every input `ObservationStatus.OBSERVED` coordinate bit-for-bit untouched
    with `EstimateSource.NONE`.
  - Tag every filled coordinate with its exact `EstimateSource` enum code:
      * `INTERPOLATED`    — `temporal_linear_interpolation`
      * `EXTRAPOLATED`    — `constant_velocity_extrapolation`
      * `MODEL_ESTIMATED` — `role_template_fallback`
  - Never bridge period boundaries or exceed `max_gap_s`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.roles.matching import RoleTemplate, _solve_hungarian
from tactiq.tracking import (
    EstimateSource,
    ObservationStatus,
    ParticipationStatus,
    TrackingData,
    classify_coord_pairs,
)


@dataclass(frozen=True)
class ImputationMetadata:
    """Provenance and summary statistics for an imputation run."""

    method: str
    estimate_source: EstimateSource
    max_gap_s: float | None
    n_observed_input: int
    n_imputed: int
    n_remaining_missing: int
    uses_inferred_attack_direction: bool = False
    eligibility_rule: str = "observed_slots"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImputationResult:
    """Read-only imputed coordinate array plus explicit per-cell provenance."""

    player_xy: np.ndarray  # [T, N, 2] float64
    player_obs_status: np.ndarray  # [T, N] uint8 (classification of imputed player_xy)
    player_estimate_source: np.ndarray  # [T, N] uint8 (EstimateSource)
    metadata: ImputationMetadata

    def to_tracking_data(self, source: TrackingData) -> TrackingData:
        """Wrap imputed arrays into a new read-only TrackingData preserving metadata.

        NOTE: `player_obs_status` on the returned object marks finite pairs as
        `OBSERVED` for downstream compatibility with shape/kinematic calculators;
        always retain `self.player_estimate_source` alongside it to preserve
        estimation provenance (DEC-008).
        """
        return TrackingData(
            player_xy=self.player_xy.copy(),
            player_obs_status=self.player_obs_status.copy(),
            player_part_status=source.player_part_status.copy(),
            ball_xy=source.ball_xy.astype(np.float64, copy=True),
            ball_obs_status=source.ball_obs_status.copy(),
            frame_ids=source.frame_ids.copy(),
            timestamps_s=source.timestamps_s.copy(),
            periods=source.periods.copy(),
            frame_flags=source.frame_flags.copy(),
            coordinate_spec=source.coordinate_spec,
            metadata=source.metadata,
            teams=source.teams,
            players=source.players,
            events=None,
            inferred_substitutions=source.inferred_substitutions,
        )


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _base_arrays(tracking: TrackingData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xy = tracking.player_xy.astype(np.float64, copy=True)
    obs = tracking.player_obs_status == ObservationStatus.OBSERVED
    ts = tracking.timestamps_s.astype(np.float64, copy=False)
    periods = tracking.periods
    return xy, obs, ts, periods


def temporal_linear_interpolation(
    tracking: TrackingData,
    *,
    max_gap_s: float = 2.0,
) -> ImputationResult:
    """Linearly interpolate strictly internal gaps <= `max_gap_s` within each period.

    Leading/trailing gaps before the first or after the last observed frame of a
    period, gaps across period boundaries, and gaps where
    `timestamps_s[right] - timestamps_s[left] > max_gap_s` remain `NaN`.
    """
    if max_gap_s < 0.0:
        raise ValueError(f"max_gap_s must be >= 0, got {max_gap_s}")

    xy, obs, ts, periods = _base_arrays(tracking)
    est_src = np.full(obs.shape, EstimateSource.NONE, dtype=np.uint8)
    n_obs_in = int(obs.sum())
    n_imputed = 0

    unique_periods = np.unique(periods)
    period_slices = [np.flatnonzero(periods == p) for p in unique_periods]

    for p_idx in period_slices:
        if len(p_idx) < 3:
            continue
        p_ts = ts[p_idx]
        for slot in range(xy.shape[1]):
            rel_obs = np.flatnonzero(obs[p_idx, slot])
            if rel_obs.size < 2:
                continue
            for k in range(rel_obs.size - 1):
                lo = int(rel_obs[k])
                hi = int(rel_obs[k + 1])
                if hi - lo <= 1:
                    continue
                gap_s = float(p_ts[hi] - p_ts[lo])
                if gap_s > max_gap_s + 1e-12:
                    continue
                g_lo = int(p_idx[lo])
                g_hi = int(p_idx[hi])
                p0 = xy[g_lo, slot]
                p1 = xy[g_hi, slot]
                mid_idx = p_idx[lo + 1 : hi]
                alpha = ((ts[mid_idx] - p_ts[lo]) / gap_s)[:, None]
                xy[mid_idx, slot] = p0 + alpha * (p1 - p0)
                est_src[mid_idx, slot] = EstimateSource.INTERPOLATED
                n_imputed += len(mid_idx)

    new_obs = classify_coord_pairs(xy)
    n_rem = int((new_obs != ObservationStatus.OBSERVED).sum())
    return ImputationResult(
        player_xy=_freeze(xy),
        player_obs_status=_freeze(new_obs),
        player_estimate_source=_freeze(est_src),
        metadata=ImputationMetadata(
            method="temporal_linear_interpolation",
            estimate_source=EstimateSource.INTERPOLATED,
            max_gap_s=float(max_gap_s),
            n_observed_input=n_obs_in,
            n_imputed=n_imputed,
            n_remaining_missing=n_rem,
            notes=("Strictly internal same-period gaps with (t_right - t_left) <= max_gap_s.",),
        ),
    )


def constant_velocity_extrapolation(
    tracking: TrackingData,
    *,
    max_gap_s: float = 1.5,
    max_vel_baseline_gap_s: float = 0.5,
) -> ImputationResult:
    """Forward-extrapolate short gaps from the last observed velocity within each period.

    For each missing frame `t` following an observed anchor `t_last` in the same
    period, computes `v = (p[t_last] - p[t_prev]) / (ts[t_last] - ts[t_prev])`
    using the two most recent observed frames (requiring
    `0 < ts[t_last] - ts[t_prev] <= max_vel_baseline_gap_s`). Extrapolates
    `p[t_last] + v * (ts[t] - ts[t_last])` strictly while
    `ts[t] - ts[t_last] <= max_gap_s`, reverting to `NaN` beyond the cap.
    """
    if max_gap_s < 0.0:
        raise ValueError(f"max_gap_s must be >= 0, got {max_gap_s}")
    if max_vel_baseline_gap_s <= 0.0:
        raise ValueError(f"max_vel_baseline_gap_s must be > 0, got {max_vel_baseline_gap_s}")

    xy, obs, ts, periods = _base_arrays(tracking)
    est_src = np.full(obs.shape, EstimateSource.NONE, dtype=np.uint8)
    n_obs_in = int(obs.sum())
    n_imputed = 0

    unique_periods = np.unique(periods)
    for p in unique_periods:
        p_idx = np.flatnonzero(periods == p)
        if len(p_idx) < 3:
            continue
        p_ts = ts[p_idx]
        for slot in range(xy.shape[1]):
            rel_obs = np.flatnonzero(obs[p_idx, slot])
            if rel_obs.size < 2:
                continue
            for k in range(1, rel_obs.size):
                prev_r = int(rel_obs[k - 1])
                last_r = int(rel_obs[k])
                end_r = int(rel_obs[k + 1]) if k + 1 < rel_obs.size else len(p_idx)
                if end_r - last_r <= 1:
                    continue
                dt_vel = float(p_ts[last_r] - p_ts[prev_r])
                if dt_vel <= 0.0 or dt_vel > max_vel_baseline_gap_s + 1e-12:
                    continue
                g_prev = int(p_idx[prev_r])
                g_last = int(p_idx[last_r])
                vel = (xy[g_last, slot] - xy[g_prev, slot]) / dt_vel

                gap_slice = p_idx[last_r + 1 : end_r]
                horizons = ts[gap_slice] - p_ts[last_r]
                within = horizons <= max_gap_s + 1e-12
                if not np.any(within):
                    continue
                fill_idx = gap_slice[within]
                xy[fill_idx, slot] = xy[g_last, slot] + horizons[within, None] * vel
                est_src[fill_idx, slot] = EstimateSource.EXTRAPOLATED
                n_imputed += len(fill_idx)

    new_obs = classify_coord_pairs(xy)
    n_rem = int((new_obs != ObservationStatus.OBSERVED).sum())
    return ImputationResult(
        player_xy=_freeze(xy),
        player_obs_status=_freeze(new_obs),
        player_estimate_source=_freeze(est_src),
        metadata=ImputationMetadata(
            method="constant_velocity_extrapolation",
            estimate_source=EstimateSource.EXTRAPOLATED,
            max_gap_s=float(max_gap_s),
            n_observed_input=n_obs_in,
            n_imputed=n_imputed,
            n_remaining_missing=n_rem,
            notes=(
                (
                    f"Forward-only same-period extrapolation; max_vel_baseline_gap_s="
                    f"{max_vel_baseline_gap_s}; unclipped."
                ),
            ),
        ),
    )


def _default_eligible_mask(
    tracking: TrackingData,
    *,
    exclude_inferred_gk: bool,
) -> tuple[np.ndarray, str]:
    """Determine which missing slots are eligible for template filling without guessing bench."""
    n_frames, n_players = tracking.n_frames, tracking.n_players
    part = tracking.player_part_status
    outfield = np.ones(n_players, dtype=bool)
    if exclude_inferred_gk:
        for pm in tracking.players:
            if pm.role_hint == "goalkeeper":
                outfield[pm.slot_index] = False

    if np.any(part == ParticipationStatus.CONFIRMED_ACTIVE):
        elig = (part == ParticipationStatus.CONFIRMED_ACTIVE) & outfield[None, :]
        return elig, "confirmed_active_playing_time"

    # Fallback when ParticipationStatus is UNKNOWN (e.g., Metrica): use observed envelope
    elig = np.zeros((n_frames, n_players), dtype=bool)
    obs = tracking.player_obs_status == ObservationStatus.OBSERVED
    for s in np.flatnonzero(outfield):
        idx = np.flatnonzero(obs[:, s])
        if idx.size > 0:
            elig[idx[0] : idx[-1] + 1, s] = True
    return elig, "observed_span_envelope_heuristic"


def role_template_fallback(
    tracking: TrackingData,
    template: RoleTemplate,
    *,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    eligible_slot_mask: np.ndarray | None = None,
    min_observed_outfield: int = 1,
    frame_indices: np.ndarray | None = None,
) -> ImputationResult:
    """Fill missing outfield slots from the frozen Hungarian role template around `c_obs`.

    For each frame and team where `min_observed_outfield <= k < template.n_roles`:
      1. Solve rectangular `k × R` Hungarian assignment on the observed outfield players.
      2. Place the `R - k` unassigned template offsets relative to the *observed* team
         centroid `c_obs`, rotating back to world `metric_center` if attacking `-x`.
      3. Assign those coordinates to up to `R - k` missing eligible outfield slots,
         explicitly tagging each cell with `EstimateSource.MODEL_ESTIMATED`.
    """
    base = (
        tracking
        if identify_coordinate_system(tracking.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(tracking, "metric_center", dtype=np.float64)
    )
    xy, obs, _ts, periods = _base_arrays(base)
    est_src = np.full(obs.shape, EstimateSource.NONE, dtype=np.uint8)
    n_obs_in = int(obs.sum())
    n_imputed = 0

    if eligible_slot_mask is None:
        elig_mask, elig_rule = _default_eligible_mask(base, exclude_inferred_gk=exclude_inferred_gk)
    else:
        if eligible_slot_mask.shape != obs.shape:
            raise ValueError(
                f"eligible_slot_mask shape {eligible_slot_mask.shape} != expected {obs.shape}"
            )
        elig_mask = eligible_slot_mask.astype(bool, copy=False)
        elig_rule = "caller_supplied_mask"

    eval_idx = (
        np.arange(base.n_frames, dtype=np.intp)
        if frame_indices is None
        else np.asarray(frame_indices, dtype=np.intp)
    )
    n_roles = template.n_roles
    uses_inferred = False

    for team in base.teams:
        team_slots = [int(s) for s in base.team_slot_indices(team.team_id)]
        if exclude_inferred_gk:
            out_slots = [s for s in team_slots if base.players[s].role_hint != "goalkeeper"]
        else:
            out_slots = team_slots
        out_arr = np.asarray(out_slots, dtype=np.intp)
        dir_map: dict[int, str] = {}
        for p_num, info in team.attacking_direction_by_period:
            dir_map[p_num] = info.direction
            if info.source == "inferred_gk":
                uses_inferred = True

        for t in eval_idx:
            ti = int(t)
            obs_local = np.flatnonzero(obs[ti, out_arr])
            k = int(obs_local.size)
            if k < min_observed_outfield or k >= n_roles:
                continue
            missing_cand = out_arr[(~obs[ti, out_arr]) & elig_mask[ti, out_arr]]
            if missing_cand.size == 0:
                continue

            pts = xy[ti, out_arr[obs_local]].copy()
            flip = False
            if orient_attack_direction:
                direction = dir_map.get(int(periods[ti]), "unknown")
                if direction == "-x":
                    pts = -pts
                    flip = True
                elif direction == "unknown":
                    continue

            centroid = np.mean(pts, axis=0)
            rel = pts - centroid
            _, matched_roles, _ = _solve_hungarian(rel, template.positions)
            matched_set = {int(r) for r in matched_roles}
            unmatched_roles = [r for r in range(n_roles) if r not in matched_set]
            n_fill = min(len(unmatched_roles), int(missing_cand.size))
            if n_fill == 0:
                continue

            fill_oriented = centroid[None, :] + template.positions[unmatched_roles[:n_fill]]
            if flip:
                fill_oriented = -fill_oriented
            fill_slots = missing_cand[:n_fill]
            xy[ti, fill_slots] = fill_oriented
            est_src[ti, fill_slots] = EstimateSource.MODEL_ESTIMATED
            n_imputed += n_fill

    new_obs = classify_coord_pairs(xy)
    n_rem = int((new_obs != ObservationStatus.OBSERVED).sum())
    return ImputationResult(
        player_xy=_freeze(xy),
        player_obs_status=_freeze(new_obs),
        player_estimate_source=_freeze(est_src),
        metadata=ImputationMetadata(
            method="role_template_fallback",
            estimate_source=EstimateSource.MODEL_ESTIMATED,
            max_gap_s=None,
            n_observed_input=n_obs_in,
            n_imputed=n_imputed,
            n_remaining_missing=n_rem,
            uses_inferred_attack_direction=uses_inferred and orient_attack_direction,
            eligibility_rule=elig_rule,
            notes=(
                (
                    "Fills unassigned Hungarian template offsets around observed centroid c_obs; "
                    "cannot correct centroid bias caused by asymmetric missingness."
                ),
            ),
        ),
    )
