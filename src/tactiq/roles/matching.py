"""Permutation-invariant role assignment via Hungarian algorithm (linear_sum_assignment)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from tactiq.coordinates import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    identify_coordinate_system,
    transform_xy,
)
from tactiq.quality.play_state import PlayState, PlayStateResult
from tactiq.tracking import AttackingDirectionInfo, ObservationStatus, TrackingData


@dataclass(frozen=True)
class RoleTemplate:
    """Reference formation template in attacking-oriented centroid-relative meters."""

    positions: np.ndarray  # [n_roles, 2] float64, sorted canonically by (x, y)
    n_roles: int
    n_train_frames: int
    n_iters_run: int
    converged_shift_m: float
    train_match_ids: tuple[str, ...]
    uses_inferred_attack_direction: bool
    pitch_length_m: float
    pitch_width_m: float
    method: str = "kmeans_init_alternating_hungarian"


@dataclass(frozen=True)
class RoleAssignmentMetadata:
    """Provenance and configuration metadata for RoleAssignmentResult."""

    match_id: str
    team_id: str
    included_slots: tuple[int, ...]
    excluded_gk_slots: tuple[int, ...]
    n_roles: int
    exclude_inferred_gk: bool
    orient_attack_direction: bool
    max_team_players: int
    overlap_deduped_frames: int
    colocated_normal_frames: int
    uses_inferred_attack_direction: bool
    attacking_direction_by_period: tuple[tuple[int, AttackingDirectionInfo], ...]
    n_frames_evaluated: int
    n_complete_frames: int
    n_partial_frames: int
    n_empty_frames: int


@dataclass(frozen=True)
class RoleAssignmentResult:
    """Read-only per-frame role assignments preserving original player slot traceability."""

    frame_ids: np.ndarray  # [T] int32
    timestamps_s: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    role_xy: np.ndarray  # [T, R, 2] float64 centroid-relative (NaN if unassigned)
    role_abs_xy: np.ndarray  # [T, R, 2] float64 oriented absolute (NaN if unassigned)
    role_to_slot: np.ndarray  # [T, R] int32 original TrackingData slot (-1 if unassigned)
    slot_to_role: np.ndarray  # [T, N_inc] int32 assigned role_id (-1 if unobserved/deduped)
    centroid: np.ndarray  # [T, 2] float64 observed oriented centroid (NaN if k==0)
    n_observed: np.ndarray  # [T] uint8 deduplicated observed count
    overlap_deduped: np.ndarray  # [T] bool
    mean_assignment_dist_m: np.ndarray  # [T] float64 mean Euclidean cost
    metadata: RoleAssignmentMetadata


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _select_team_slots(
    data: TrackingData,
    team_id: str,
    exclude_inferred_gk: bool,
) -> tuple[list[int], list[int]]:
    team_slots = [int(s) for s in data.team_slot_indices(team_id)]
    included: list[int] = []
    excluded_gk: list[int] = []
    for slot in team_slots:
        if exclude_inferred_gk and data.players[slot].role_hint == "goalkeeper":
            excluded_gk.append(slot)
        else:
            included.append(slot)
    return included, excluded_gk


def _orient_and_extract_frame_players(
    xy_m_all: np.ndarray,
    obs_all: np.ndarray,
    team_obs_total: np.ndarray,
    periods: np.ndarray,
    included_slots: list[int],
    dir_map: dict[int, str],
    *,
    orient_attack_direction: bool,
    max_team_players: int,
) -> list[tuple[np.ndarray, np.ndarray, bool, bool]]:
    """Return per-frame `(active_slots, oriented_pts [k,2], overlap_deduped, colocated_normal)`.

    Applies the exact `team_obs_total > max_team_players` overlap deduplication rule
    without mutating any input array.
    """
    slots_arr = np.asarray(included_slots, dtype=np.intp)
    n_frames = xy_m_all.shape[0]
    extracted: list[tuple[np.ndarray, np.ndarray, bool, bool]] = []
    for t in range(n_frames):
        obs_t = obs_all[t]
        local_idx = np.flatnonzero(obs_t)
        if local_idx.size == 0:
            extracted.append(
                (np.empty(0, dtype=np.int32), np.empty((0, 2), dtype=np.float64), False, False)
            )
            continue

        pts = xy_m_all[t, local_idx].copy()
        active_slots = slots_arr[local_idx].astype(np.int32)

        deduped = False
        coloc_normal = False
        if pts.shape[0] >= 2:
            order = np.lexsort((pts[:, 1], pts[:, 0]))
            s_pts = pts[order]
            dup_flags = (s_pts[1:, 0] == s_pts[:-1, 0]) & (s_pts[1:, 1] == s_pts[:-1, 1])
            if np.any(dup_flags):
                if int(team_obs_total[t]) > max_team_players:
                    # Keep first occurrence per unique (x, y) in original slot order
                    keep_sorted = np.ones(len(order), dtype=bool)
                    keep_sorted[1:] = ~dup_flags
                    keep_orig = np.sort(order[keep_sorted])
                    pts = pts[keep_orig]
                    active_slots = active_slots[keep_orig]
                    deduped = True
                else:
                    coloc_normal = True

        if orient_attack_direction:
            direction = dir_map.get(int(periods[t]), "unknown")
            if direction == "-x":
                # Proper 180-degree rotation preserves left/right handedness
                pts = -pts
            elif direction == "unknown":
                pts = np.empty((0, 2), dtype=np.float64)
                active_slots = np.empty(0, dtype=np.int32)

        extracted.append((active_slots, pts, deduped, coloc_normal))
    return extracted


def _to_oriented_metric_center(
    data: TrackingData,
    included_slots: list[int],
    frame_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    source_sys = identify_coordinate_system(data.coordinate_spec)
    length_m = data.coordinate_spec.pitch_length_m or DEFAULT_PITCH_LENGTH_M
    width_m = data.coordinate_spec.pitch_width_m or DEFAULT_PITCH_WIDTH_M
    slots_arr = np.asarray(included_slots, dtype=np.intp)
    sub_xy = data.player_xy[np.ix_(frame_indices, slots_arr)]
    sub_obs = data.player_obs_status[np.ix_(frame_indices, slots_arr)] == ObservationStatus.OBSERVED
    xy_m = transform_xy(sub_xy, source_sys, "metric_center", length_m, width_m, dtype=np.float64)
    xy_m[~sub_obs] = np.nan
    return xy_m, sub_obs, float(length_m), float(width_m)


def _solve_hungarian(
    rel_pts: np.ndarray, template_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve (possibly rectangular k x R) assignment minimizing squared Euclidean distance."""
    diff = rel_pts[:, None, :] - template_pos[None, :, :]
    cost_sq = np.sum(diff * diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_sq)
    dists = np.sqrt(cost_sq[row_ind, col_ind])
    return row_ind, col_ind, dists


def fit_role_template(
    train_matches: list[tuple[TrackingData, PlayStateResult | None]]
    | tuple[tuple[TrackingData, PlayStateResult | None], ...],
    *,
    n_roles: int = 10,
    n_iters: int = 15,
    tol_m: float = 1e-4,
    step: int = 25,
    require_active: bool = True,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    max_team_players: int = 11,
    random_state: int = 42,
) -> RoleTemplate:
    """Learn a permutation-invariant centroid-relative formation template on training matches only.

    Initializes role anchors with K-Means on pooled centroid-relative coordinates
    (permutation invariant), then alternates exact Hungarian assignment and role
    mean updates across complete `n_roles`-outfield frames.
    """
    if n_roles < 1:
        raise ValueError(f"n_roles must be >= 1, got {n_roles}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    complete_rel_frames: list[np.ndarray] = []
    match_ids: list[str] = []
    uses_inferred_dir = False
    pitch_len = DEFAULT_PITCH_LENGTH_M
    pitch_wid = DEFAULT_PITCH_WIDTH_M

    for tracking, play_state in train_matches:
        match_ids.append(tracking.metadata.match_id)
        sub_idx = np.arange(0, tracking.n_frames, step, dtype=np.intp)
        if require_active and play_state is not None:
            sub_idx = sub_idx[play_state.states[sub_idx] == int(PlayState.ACTIVE_ESTIMATED)]
        if len(sub_idx) == 0:
            continue

        for team in tracking.teams:
            included, _ = _select_team_slots(tracking, team.team_id, exclude_inferred_gk)
            if not included:
                continue
            team_slots = tracking.team_slot_indices(team.team_id)
            team_obs_total = (
                tracking.player_obs_status[np.ix_(sub_idx, team_slots)]
                == ObservationStatus.OBSERVED
            ).sum(axis=1)
            dir_map = {int(p): info.direction for p, info in team.attacking_direction_by_period}
            if any(info.source == "inferred_gk" for _, info in team.attacking_direction_by_period):
                uses_inferred_dir = True

            xy_m, obs, pitch_len, pitch_wid = _to_oriented_metric_center(
                tracking, included, sub_idx
            )
            per_frame = _orient_and_extract_frame_players(
                xy_m,
                obs,
                team_obs_total,
                tracking.periods[sub_idx],
                included,
                dir_map,
                orient_attack_direction=orient_attack_direction,
                max_team_players=max_team_players,
            )
            for _, pts, _, _ in per_frame:
                if pts.shape[0] == n_roles:
                    cent = pts.mean(axis=0)
                    complete_rel_frames.append(pts - cent)

    if not complete_rel_frames:
        raise ValueError(f"No complete {n_roles}-player frames found in training matches")

    # Permutation-invariant initialization via K-Means on pooled relative points
    pooled = np.vstack(complete_rel_frames)
    km = KMeans(n_clusters=n_roles, n_init=10, random_state=random_state).fit(pooled)
    template = km.cluster_centers_.astype(np.float64, copy=True)

    # Alternating exact Hungarian assignment & role-mean update
    shift = float("inf")
    iters_run = 0
    for it in range(1, n_iters + 1):
        iters_run = it
        sums = np.zeros((n_roles, 2), dtype=np.float64)
        counts = np.zeros(n_roles, dtype=np.int64)
        for rel_pts in complete_rel_frames:
            row_ind, col_ind, _ = _solve_hungarian(rel_pts, template)
            sums[col_ind] += rel_pts[row_ind]
            counts[col_ind] += 1
        new_template = template.copy()
        nonzero = counts > 0
        new_template[nonzero] = sums[nonzero] / counts[nonzero, None]
        shift = float(
            np.max(
                np.hypot(new_template[:, 0] - template[:, 0], new_template[:, 1] - template[:, 1])
            )
        )
        template = new_template
        if shift < tol_m:
            break

    # Canonical ordering: deepest defensive (lowest x) to highest attacking (highest x), then y
    order = np.lexsort((template[:, 1], template[:, 0]))
    template = template[order]

    return RoleTemplate(
        positions=_freeze(template),
        n_roles=n_roles,
        n_train_frames=len(complete_rel_frames),
        n_iters_run=iters_run,
        converged_shift_m=shift,
        train_match_ids=tuple(match_ids),
        uses_inferred_attack_direction=uses_inferred_dir,
        pitch_length_m=pitch_len,
        pitch_width_m=pitch_wid,
    )


def assign_roles(
    tracking: TrackingData,
    template: RoleTemplate,
    team_id: str,
    *,
    frame_indices: np.ndarray | None = None,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    max_team_players: int = 11,
) -> RoleAssignmentResult:
    """Assign observed outfield players to `template` roles using Hungarian matching.

    When fewer than `template.n_roles` players are observed, solves rectangular
    `k x R` assignment and leaves unmatched roles explicitly as `-1` / `NaN`
    (never imputing missing players). Preserves original slot traceability in
    `role_to_slot` and `slot_to_role`.
    """
    team_meta = next((t for t in tracking.teams if t.team_id == team_id), None)
    if team_meta is None:
        raise KeyError(f"Unknown team_id: {team_id!r}")

    included, excluded_gk = _select_team_slots(tracking, team_id, exclude_inferred_gk)
    idx = (
        np.arange(tracking.n_frames, dtype=np.intp)
        if frame_indices is None
        else np.asarray(frame_indices, dtype=np.intp)
    )
    n_eval = len(idx)
    n_roles = template.n_roles
    n_inc = len(included)
    slot_to_local = {slot: loc for loc, slot in enumerate(included)}

    role_xy = np.full((n_eval, n_roles, 2), np.nan, dtype=np.float64)
    role_abs_xy = np.full((n_eval, n_roles, 2), np.nan, dtype=np.float64)
    role_to_slot = np.full((n_eval, n_roles), -1, dtype=np.int32)
    slot_to_role = np.full((n_eval, n_inc), -1, dtype=np.int32)
    centroid = np.full((n_eval, 2), np.nan, dtype=np.float64)
    n_observed = np.zeros(n_eval, dtype=np.uint8)
    overlap_deduped = np.zeros(n_eval, dtype=bool)
    mean_dist = np.full(n_eval, np.nan, dtype=np.float64)

    n_complete = 0
    n_partial = 0
    n_empty = 0
    coloc_normal_count = 0

    uses_inferred_dir = any(
        info.source == "inferred_gk" for _, info in team_meta.attacking_direction_by_period
    )
    dir_map = {int(p): info.direction for p, info in team_meta.attacking_direction_by_period}

    if n_eval > 0 and n_inc > 0:
        team_slots = tracking.team_slot_indices(team_id)
        team_obs_total = (
            tracking.player_obs_status[np.ix_(idx, team_slots)] == ObservationStatus.OBSERVED
        ).sum(axis=1)
        xy_m, obs, _, _ = _to_oriented_metric_center(tracking, included, idx)
        per_frame = _orient_and_extract_frame_players(
            xy_m,
            obs,
            team_obs_total,
            tracking.periods[idx],
            included,
            dir_map,
            orient_attack_direction=orient_attack_direction,
            max_team_players=max_team_players,
        )

        tmpl = template.positions
        for t, (active_slots, pts, deduped, coloc_norm) in enumerate(per_frame):
            overlap_deduped[t] = deduped
            if coloc_norm:
                coloc_normal_count += 1
            k = pts.shape[0]
            n_observed[t] = np.uint8(k)
            if k == 0:
                n_empty += 1
                continue
            if k >= n_roles:
                n_complete += 1
            else:
                n_partial += 1

            cent = pts.mean(axis=0)
            centroid[t] = cent
            rel_pts = pts - cent
            row_ind, col_ind, dists = _solve_hungarian(rel_pts, tmpl)
            mean_dist[t] = float(np.mean(dists))

            for r_i, c_j in zip(row_ind, col_ind, strict=True):
                slot_id = int(active_slots[r_i])
                role_xy[t, c_j] = rel_pts[r_i]
                role_abs_xy[t, c_j] = pts[r_i]
                role_to_slot[t, c_j] = np.int32(slot_id)
                slot_to_role[t, slot_to_local[slot_id]] = np.int32(c_j)

    meta = RoleAssignmentMetadata(
        match_id=tracking.metadata.match_id,
        team_id=team_id,
        included_slots=tuple(included),
        excluded_gk_slots=tuple(excluded_gk),
        n_roles=n_roles,
        exclude_inferred_gk=exclude_inferred_gk,
        orient_attack_direction=orient_attack_direction,
        max_team_players=max_team_players,
        overlap_deduped_frames=int(overlap_deduped.sum()),
        colocated_normal_frames=coloc_normal_count,
        uses_inferred_attack_direction=uses_inferred_dir,
        attacking_direction_by_period=team_meta.attacking_direction_by_period,
        n_frames_evaluated=n_eval,
        n_complete_frames=n_complete,
        n_partial_frames=n_partial,
        n_empty_frames=n_empty,
    )
    return RoleAssignmentResult(
        frame_ids=_freeze(tracking.frame_ids[idx].copy()),
        timestamps_s=_freeze(tracking.timestamps_s[idx].copy()),
        periods=_freeze(tracking.periods[idx].copy()),
        role_xy=_freeze(role_xy),
        role_abs_xy=_freeze(role_abs_xy),
        role_to_slot=_freeze(role_to_slot),
        slot_to_role=_freeze(slot_to_role),
        centroid=_freeze(centroid),
        n_observed=_freeze(n_observed),
        overlap_deduped=_freeze(overlap_deduped),
        mean_assignment_dist_m=_freeze(mean_dist),
        metadata=meta,
    )
