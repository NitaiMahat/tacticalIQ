"""Deterministic offline tracklet stitching and dead-ID imputation boundary guards (Phase 16D).

Zero external CV dependencies (pure NumPy + SciPy). Preserves DEC-008 invariants:
  - Never mutates input `TrackingData` or `BroadcastCVExtras`.
  - Never merges tracklets that overlap in time or have incompatible team labels.
  - Preserves every directly observed coordinate bit-for-bit (`EstimateSource.NONE`).
  - `filter_imputation_to_internal_gaps` guarantees zero extrapolation onto trailing
    dead tracklet ends or leading pre-entry frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from tactiq.imputation.baselines import ImputationMetadata, ImputationResult, _freeze
from tactiq.loading.broadcast_cv import BroadcastCVExtras
from tactiq.tracking import (
    EstimateSource,
    ObservationStatus,
    PlayerMetadata,
    TrackingData,
    classify_coord_pairs,
)

_BIG_COST = 1e6


@dataclass(frozen=True)
class StitchReport:
    """Summary statistics from offline tracklet stitching."""

    n_slots_before: int
    n_slots_after: int
    n_merges: int
    n_merges_by_team: dict[str, int]
    max_gap_s: float
    max_speed_mps: float
    max_merge_cost_m: float
    allow_unknown_cross_match: bool
    n_overlapping_pairs_after: int


@dataclass(frozen=True)
class DeadIdGuardResult:
    """Internal-gap-only filtered ImputationResult with exact reversion counts."""

    imputation: ImputationResult
    n_kept_internal: int
    n_reverted_leading: int
    n_reverted_trailing: int


def _endpoint_velocity(
    xy: np.ndarray, obs_idx: np.ndarray, ts: np.ndarray, *, max_dt_s: float = 0.4
) -> np.ndarray:
    """Estimate smoothed exit velocity from the tail of a tracklet (clipped to 10 m/s)."""
    if obs_idx.size < 2:
        return np.zeros(2, dtype=np.float64)
    t_end = float(ts[int(obs_idx[-1])])
    # Use earliest observed frame within max_dt_s before end for robustness to 1-frame jitter
    j = obs_idx.size - 2
    while j > 0 and (t_end - float(ts[int(obs_idx[j])])) < max_dt_s * 0.5:
        j -= 1
    dt = t_end - float(ts[int(obs_idx[j])])
    if dt <= 0.0 or dt > max_dt_s * 2.5:
        return np.zeros(2, dtype=np.float64)
    vel = (xy[int(obs_idx[-1])] - xy[int(obs_idx[j])]) / dt
    if not np.all(np.isfinite(vel)):
        return np.zeros(2, dtype=np.float64)
    spd = float(np.hypot(vel[0], vel[1]))
    if spd > 10.0:
        vel = vel * (10.0 / spd)
    return vel


def _find_root(parent: dict[int, int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _merge_chain_components(n_slots: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Build ordered tracklet chains from directed non-overlapping merge edges."""
    parent = {i: i for i in range(n_slots)}
    for u, v in edges:
        ru, rv = _find_root(parent, u), _find_root(parent, v)
        if ru != rv:
            parent[rv] = ru
    groups: dict[int, list[int]] = {}
    for i in range(n_slots):
        groups.setdefault(_find_root(parent, i), []).append(i)
    return list(groups.values())


@dataclass(frozen=True)
class ShotBoundaryResult:
    """Contiguous shot segmentation derived from per-frame histogram/luma signatures."""

    shot_ids: np.ndarray  # [T] int32 (0-based contiguous shot index)
    cut_indices: tuple[int, ...]  # frame indices where a new shot starts (t >= 1)
    hist_correlations: np.ndarray  # [T] float64 (Pearson corr vs prev frame; 1.0 at t=0)
    luma_diffs: np.ndarray  # [T] float64 (abs mean luma delta vs prev frame; 0.0 at t=0)


def detect_shot_boundaries(
    frame_hists: np.ndarray,
    frame_luma_means: np.ndarray | None = None,
    *,
    hist_corr_thresh: float = 0.65,
    luma_diff_thresh: float = 28.0,
    min_shot_frames: int = 1,
) -> ShotBoundaryResult:
    """Segment a video sequence into contiguous shots from per-frame descriptors.

    Marks a cut at frame `t >= 1` when either:
      - Pearson correlation between normalized `frame_hists[t-1]` and `frame_hists[t]`
        falls below `hist_corr_thresh`, OR
      - `frame_luma_means` is provided and `|luma[t] - luma[t-1]| > luma_diff_thresh`.

    Zero OpenCV dependency: works on any HSV/RGB/Lab histogram matrix `[T, B]`.
    """
    hists = np.asarray(frame_hists, dtype=np.float64)
    if hists.ndim != 2 or hists.shape[0] == 0:
        raise ValueError(f"frame_hists must have shape [T, B] with T > 0, got {hists.shape}")
    n_t = hists.shape[0]
    if frame_luma_means is not None:
        luma = np.asarray(frame_luma_means, dtype=np.float64)
        if luma.shape != (n_t,):
            raise ValueError(f"frame_luma_means shape {luma.shape} != ({n_t},)")
    else:
        luma = None

    corrs = np.ones(n_t, dtype=np.float64)
    ldiffs = np.zeros(n_t, dtype=np.float64)
    cuts: list[int] = []
    last_cut = 0

    centered = hists - hists.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)

    for t in range(1, n_t):
        denom = float(norms[t - 1] * norms[t])
        corr = float(np.dot(centered[t - 1], centered[t]) / denom) if denom > 1e-12 else 1.0
        corrs[t] = corr
        ld = abs(float(luma[t] - luma[t - 1])) if luma is not None else 0.0
        ldiffs[t] = ld
        is_cut = (corr < hist_corr_thresh) or (luma is not None and ld > luma_diff_thresh)
        if is_cut and (t - last_cut) >= min_shot_frames:
            cuts.append(t)
            last_cut = t

    shot_ids = np.zeros(n_t, dtype=np.int32)
    for k, c_idx in enumerate(cuts, start=1):
        shot_ids[c_idx:] = k
    return ShotBoundaryResult(
        shot_ids=_freeze(shot_ids),
        cut_indices=tuple(cuts),
        hist_correlations=_freeze(corrs),
        luma_diffs=_freeze(ldiffs),
    )


def stitch_tracklets(
    tracking: TrackingData,
    extras: BroadcastCVExtras,
    *,
    max_gap_s: float = 6.0,
    max_speed_mps: float = 9.5,
    base_slack_m: float = 2.0,
    max_merge_cost_m: float = 12.0,
    appearance_vectors: dict[int, np.ndarray] | None = None,
    appearance_weight: float = 0.0,
    max_appearance_dist: float | None = None,
    allow_unknown_cross_match: bool = False,
    shot_ids: np.ndarray | None = None,
    n_passes: int = 3,
) -> tuple[TrackingData, BroadcastCVExtras, StitchReport]:
    """Deterministically merge fragmented, non-overlapping tracklets via Hungarian matching.

    Constraints enforced on every merged pair `(A -> B)`:
      1. Strictly non-overlapping in time: `last_obs(A) < first_obs(B)` (zero shared frames).
      2. Team compatibility: identical `team_id` (or `unknown` cross-match only if
         `allow_unknown_cross_match=True` — defaults to `False` so referees/GKs stay isolated).
      3. Kinematic feasibility: `gap_s <= max_gap_s` and
         `||p_start(B) - p_end(A)||_2 <= base_slack_m + max_speed_mps * gap_s`.
      4. Optional appearance gate when `appearance_vectors` is supplied.

    Returns new read-only `(TrackingData, BroadcastCVExtras, StitchReport)`.
    """
    if max_gap_s <= 0.0 or max_speed_mps <= 0.0:
        raise ValueError("max_gap_s and max_speed_mps must be > 0")

    xy_orig = tracking.player_xy.astype(np.float64, copy=False)
    obs_orig = tracking.player_obs_status == ObservationStatus.OBSERVED
    ts = tracking.timestamps_s.astype(np.float64, copy=False)
    n_frames, n_slots_init = obs_orig.shape
    shots: np.ndarray | None = None
    if shot_ids is not None:
        shots = np.asarray(shot_ids, dtype=np.int32)
        if shots.shape != (n_frames,):
            raise ValueError(f"shot_ids shape {shots.shape} != expected ({n_frames},)")

    # Track initial chains: each slot starts as its own singleton chain
    chains: list[list[int]] = [[i] for i in range(n_slots_init)]
    chain_team: list[str] = [p.team_id for p in tracking.players]
    n_merges_by_team: dict[str, int] = {}
    total_merges = 0

    def _chain_app(slots_list: list[int]) -> np.ndarray | None:
        if appearance_vectors is None:
            return None
        vecs = [appearance_vectors[s] for s in slots_list if s in appearance_vectors]
        if not vecs:
            return None
        return np.median(np.vstack(vecs), axis=0)

    def _chain_obs(slots_list: list[int]) -> np.ndarray:
        m = np.zeros(n_frames, dtype=bool)
        for s in slots_list:
            m |= obs_orig[:, s]
        return np.flatnonzero(m)

    def _chain_xy_at(slots_list: list[int], t_idx: int) -> np.ndarray:
        for s in slots_list:
            if obs_orig[t_idx, s]:
                return xy_orig[t_idx, s]
        return np.full(2, np.nan, dtype=np.float64)

    for _pass in range(max(1, n_passes)):
        n_c = len(chains)
        if n_c < 2:
            break
        obs_idxs = [_chain_obs(ch) for ch in chains]
        starts = np.array([int(ix[0]) if ix.size else -1 for ix in obs_idxs], dtype=np.intp)
        ends = np.array([int(ix[-1]) if ix.size else -1 for ix in obs_idxs], dtype=np.intp)
        apps = [_chain_app(ch) for ch in chains]

        cost = np.full((n_c, n_c), _BIG_COST, dtype=np.float64)
        for i in range(n_c):
            if ends[i] < 0:
                continue
            t_end_i = float(ts[ends[i]])
            p_end_i = _chain_xy_at(chains[i], ends[i])
            if not np.all(np.isfinite(p_end_i)):
                continue
            # Estimate tail velocity using actual merged coordinates
            tail_ix = obs_idxs[i][-min(10, obs_idxs[i].size) :]
            if tail_ix.size >= 2:
                dt_v = float(ts[int(tail_ix[-1])] - ts[int(tail_ix[0])])
                if 0.0 < dt_v <= 1.0:
                    p_t0 = _chain_xy_at(chains[i], int(tail_ix[0]))
                    v_out = (p_end_i - p_t0) / dt_v if np.all(np.isfinite(p_t0)) else np.zeros(2)
                    spd = float(np.hypot(v_out[0], v_out[1]))
                    if spd > 10.0:
                        v_out = v_out * (10.0 / spd)
                else:
                    v_out = np.zeros(2)
            else:
                v_out = np.zeros(2)

            for j in range(n_c):
                if i == j or starts[j] < 0:
                    continue
                if ends[i] >= starts[j]:
                    continue  # strict non-overlap
                if shots is not None and int(shots[ends[i]]) != int(shots[starts[j]]):
                    continue  # never merge identities across camera cuts
                gap_s = float(ts[starts[j]] - t_end_i)
                if gap_s <= 0.0 or gap_s > max_gap_s + 1e-12:
                    continue

                ti, tj = chain_team[i], chain_team[j]
                if ti != tj and (not allow_unknown_cross_match or ("unknown" not in (ti, tj))):
                    continue

                p_start_j = _chain_xy_at(chains[j], starts[j])
                if not np.all(np.isfinite(p_start_j)):
                    continue
                d_raw = float(np.hypot(p_start_j[0] - p_end_i[0], p_start_j[1] - p_end_i[1]))
                if d_raw > base_slack_m + max_speed_mps * gap_s:
                    continue

                p_pred = p_end_i + v_out * min(gap_s, 1.5)
                d_pred = float(np.hypot(p_start_j[0] - p_pred[0], p_start_j[1] - p_pred[1]))
                d_spatial = min(d_raw, d_pred)

                app_cost = 0.0
                if apps[i] is not None and apps[j] is not None:
                    a_dist = float(np.linalg.norm(apps[i] - apps[j]))  # type: ignore[operator]
                    if max_appearance_dist is not None and a_dist > max_appearance_dist:
                        continue
                    app_cost = appearance_weight * a_dist

                total_cost = d_spatial + 0.35 * gap_s + app_cost
                if total_cost <= max_merge_cost_m:
                    cost[i, j] = total_cost

        row_ind, col_ind = linear_sum_assignment(cost)
        # Keep valid edges ensuring no cycle and strictly non-overlapping chains
        accepted: list[tuple[int, int]] = []
        used_in: set[int] = set()
        used_out: set[int] = set()
        candidates = sorted(
            (float(cost[r, c]), int(r), int(c))
            for r, c in zip(row_ind, col_ind, strict=True)
            if cost[r, c] < _BIG_COST * 0.5
        )
        for _cval, r, c in candidates:
            if r in used_out or c in used_in:
                continue
            accepted.append((r, c))
            used_out.add(r)
            used_in.add(c)
        if not accepted:
            break

        # Merge linked components (since ends[i] < starts[j], graph is strictly a DAG -> no cycles)
        groups = _merge_chain_components(n_c, accepted)
        # Verify every merged group has pairwise non-overlapping observed frames
        new_chains: list[list[int]] = []
        new_teams: list[str] = []
        merges_this_pass = 0
        for g in groups:
            # Sort members by start frame
            g_sorted = sorted(g, key=lambda ci: starts[ci] if starts[ci] >= 0 else n_frames)
            if len(g_sorted) > 1:
                # Re-verify zero frame overlap across full chain group
                seen_frames = np.zeros(n_frames, dtype=bool)
                safe = True
                for ci in g_sorted:
                    m_ci = np.zeros(n_frames, dtype=bool)
                    for s in chains[ci]:
                        m_ci |= obs_orig[:, s]
                    if np.any(seen_frames & m_ci):
                        safe = False
                        break
                    seen_frames |= m_ci
                if not safe:
                    for ci in g_sorted:
                        new_chains.append(chains[ci])
                        new_teams.append(chain_team[ci])
                    continue
                merged_slots = [s for ci in g_sorted for s in chains[ci]]
                resolved_team = next(
                    (chain_team[ci] for ci in g_sorted if chain_team[ci] != "unknown"), "unknown"
                )
                new_chains.append(merged_slots)
                new_teams.append(resolved_team)
                k_m = len(g_sorted) - 1
                merges_this_pass += k_m
                total_merges += k_m
                n_merges_by_team[resolved_team] = n_merges_by_team.get(resolved_team, 0) + k_m
            else:
                ci = g_sorted[0]
                new_chains.append(chains[ci])
                new_teams.append(chain_team[ci])
        chains = new_chains
        chain_team = new_teams
        if merges_this_pass == 0:
            break

    # Assemble new read-only TrackingData & BroadcastCVExtras ordered deterministically
    order = sorted(
        range(len(chains)),
        key=lambda ci: (
            chain_team[ci],
            int(np.flatnonzero(np.any(obs_orig[:, chains[ci]], axis=1))[0])
            if np.any(obs_orig[:, chains[ci]])
            else n_frames,
            chains[ci][0],
        ),
    )
    chains = [chains[ci] for ci in order]
    chain_team = [chain_team[ci] for ci in order]

    n_new = len(chains)
    dt_xy = tracking.player_xy.dtype
    new_xy = np.full((n_frames, n_new, 2), np.nan, dtype=dt_xy)
    new_part = np.zeros((n_frames, n_new), dtype=np.uint8)
    new_bbox = np.full((n_frames, n_new, 4), np.nan, dtype=extras.player_bbox_xyxy.dtype)
    new_conf = np.full((n_frames, n_new), np.nan, dtype=extras.player_det_conf.dtype)
    new_mxy = np.full((n_frames, n_new, 2), np.nan, dtype=extras.model_player_xy.dtype)
    new_esrc = np.full((n_frames, n_new), EstimateSource.NONE, dtype=np.uint8)
    new_players: list[PlayerMetadata] = []
    n_overlap_after = 0

    for new_i, (slot_list, tid) in enumerate(zip(chains, chain_team, strict=True)):
        filled = np.zeros(n_frames, dtype=bool)
        for s in slot_list:
            m_s = obs_orig[:, s]
            if np.any(filled & m_s):
                n_overlap_after += 1
            take = m_s & (~filled)
            new_xy[take, new_i] = tracking.player_xy[take, s]
            new_part[take, new_i] = tracking.player_part_status[take, s]
            new_bbox[take, new_i] = extras.player_bbox_xyxy[take, s]
            new_conf[take, new_i] = extras.player_det_conf[take, s]
            filled |= take
            # Also carry over non-conflicting sidecar model predictions if any
            m_ext = (~filled) & (extras.player_estimate_source[:, s] != EstimateSource.NONE)
            new_mxy[m_ext, new_i] = extras.model_player_xy[m_ext, s]
            new_esrc[m_ext, new_i] = extras.player_estimate_source[m_ext, s]

        label = "+".join(tracking.players[s].player_id for s in slot_list)
        new_players.append(
            PlayerMetadata(
                slot_index=new_i,
                player_id=f"st_{new_i:02d}"
                if len(slot_list) > 1
                else tracking.players[slot_list[0]].player_id,
                team_id=tid,
                provider_label=label,
                role_hint=tracking.players[slot_list[0]].role_hint,
                role_source=tracking.players[slot_list[0]].role_source,
            )
        )

    new_obs = classify_coord_pairs(new_xy)
    new_tr = TrackingData(
        player_xy=new_xy,
        player_obs_status=new_obs,
        player_part_status=new_part,
        ball_xy=tracking.ball_xy.copy(),
        ball_obs_status=tracking.ball_obs_status.copy(),
        frame_ids=tracking.frame_ids.copy(),
        timestamps_s=tracking.timestamps_s.copy(),
        periods=tracking.periods.copy(),
        frame_flags=tracking.frame_flags.copy(),
        coordinate_spec=tracking.coordinate_spec,
        metadata=tracking.metadata,
        teams=tracking.teams,
        players=tuple(new_players),
        events=None,
    )
    new_ex = BroadcastCVExtras(
        homography_matrix=extras.homography_matrix.copy(),
        homography_valid=extras.homography_valid.copy(),
        reproj_error_m=extras.reproj_error_m.copy(),
        reproj_error_px=extras.reproj_error_px.copy(),
        homography_inliers=extras.homography_inliers.copy(),
        homography_flags=extras.homography_flags.copy(),
        camera_present=extras.camera_present.copy(),
        camera_polygon=extras.camera_polygon.copy(),
        player_bbox_xyxy=new_bbox,
        player_det_conf=new_conf,
        model_player_xy=new_mxy,
        player_estimate_source=new_esrc,
        ball_det_conf=extras.ball_det_conf.copy(),
        model_ball_xy=extras.model_ball_xy.copy(),
        ball_estimate_source=extras.ball_estimate_source.copy(),
    )
    report = StitchReport(
        n_slots_before=n_slots_init,
        n_slots_after=n_new,
        n_merges=total_merges,
        n_merges_by_team=n_merges_by_team,
        max_gap_s=float(max_gap_s),
        max_speed_mps=float(max_speed_mps),
        max_merge_cost_m=float(max_merge_cost_m),
        allow_unknown_cross_match=allow_unknown_cross_match,
        n_overlapping_pairs_after=n_overlap_after,
    )
    return new_tr, new_ex, report


def filter_imputation_to_internal_gaps(
    imp_result: ImputationResult,
    source_tracking: TrackingData,
) -> DeadIdGuardResult:
    """Revert any imputed cell outside each slot's `[first_obs, last_obs]` interval.

    Guarantees strictly zero extrapolation onto trailing dead tracklet ends or
    leading pre-entry frames while preserving every `OBSERVED` cell untouched.
    """
    obs = source_tracking.player_obs_status == ObservationStatus.OBSERVED
    xy = imp_result.player_xy.astype(np.float64, copy=True)
    src = imp_result.player_estimate_source.copy()
    n_frames, n_slots = obs.shape

    n_rev_lead = n_rev_trail = n_kept = 0
    for s in range(n_slots):
        idx = np.flatnonzero(obs[:, s])
        imputed_s = (~obs[:, s]) & (src[:, s] != EstimateSource.NONE)
        if not np.any(imputed_s):
            continue
        if idx.size == 0:
            xy[imputed_s, s] = np.nan
            src[imputed_s, s] = EstimateSource.NONE
            n_rev_trail += int(imputed_s.sum())
            continue
        first_o = int(idx[0])
        last_o = int(idx[-1])
        lead_mask = np.zeros(n_frames, dtype=bool)
        lead_mask[:first_o] = imputed_s[:first_o]
        trail_mask = np.zeros(n_frames, dtype=bool)
        trail_mask[last_o + 1 :] = imputed_s[last_o + 1 :]
        keep_mask = imputed_s & (~lead_mask) & (~trail_mask)

        xy[lead_mask | trail_mask, s] = np.nan
        src[lead_mask | trail_mask, s] = EstimateSource.NONE
        n_rev_lead += int(lead_mask.sum())
        n_rev_trail += int(trail_mask.sum())
        n_kept += int(keep_mask.sum())

    new_obs = classify_coord_pairs(xy)
    n_rem = int((new_obs != ObservationStatus.OBSERVED).sum())
    guarded = ImputationResult(
        player_xy=_freeze(xy),
        player_obs_status=_freeze(new_obs),
        player_estimate_source=_freeze(src),
        metadata=ImputationMetadata(
            method=f"{imp_result.metadata.method}_internal_only",
            estimate_source=imp_result.metadata.estimate_source,
            max_gap_s=imp_result.metadata.max_gap_s,
            n_observed_input=imp_result.metadata.n_observed_input,
            n_imputed=n_kept,
            n_remaining_missing=n_rem,
            uses_inferred_attack_direction=imp_result.metadata.uses_inferred_attack_direction,
            eligibility_rule="internal_observed_span_only",
            notes=(
                (
                    f"Dead-ID guard reverted leading={n_rev_lead}, trailing={n_rev_trail}; "
                    f"kept internal={n_kept}."
                ),
            ),
        ),
    )
    return DeadIdGuardResult(
        imputation=guarded,
        n_kept_internal=n_kept,
        n_reverted_leading=n_rev_lead,
        n_reverted_trailing=n_rev_trail,
    )
