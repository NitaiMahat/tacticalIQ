"""Reproducible degradation benchmark evaluating baseline robustness under partial observability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.discovery.baseline import (
    CrossMatchModel,
    min_mahalanobis_distances,
    predictive_entropy,
)
from tactiq.features.team_state import build_team_state_features
from tactiq.metrics.kinematics import (
    EntityKinematics,
    MatchKinematics,
    compute_kinematics,
    smooth_savgol_preserving_nans,
)
from tactiq.metrics.team_shape import compute_team_shape
from tactiq.tracking import ObservationStatus, TrackingData, classify_coord_pairs

DegradationKind = Literal["random_dropout", "touchline_dropout", "gaussian_noise"]


@dataclass(frozen=True)
class DegradationCondition:
    """One reproducible degradation experiment setting."""

    name: str
    kind: DegradationKind
    dropout_prob: float = 0.0
    y_threshold_m: float | None = None
    noise_sigma_m: float = 0.0


@dataclass(frozen=True)
class MaskingBenchmarkRow:
    """Measured degradation metrics vs the unmasked reference on paired timestamps."""

    condition: str
    kind: str
    param: str
    empirical_dropout_pct: float
    n_ref: int
    n_evaluated: int
    coverage_pct: float
    kmeans_ari: float
    kmeans_agreement_pct: float
    gmm_ari: float
    gmm_agreement_pct: float
    ref_gmm_mean_entropy: float
    deg_gmm_mean_entropy: float
    entropy_delta: float
    mean_n_observed: float
    ref_mean_min_mahalanobis: float
    deg_mean_min_mahalanobis: float
    mahalanobis_delta: float
    shape_mae: dict[str, float]
    shape_bias: dict[str, float]


def _extract_neighborhood_tracking(
    tracking: TrackingData,
    ref_frame_indices: np.ndarray,
    *,
    radius: int = 1,
) -> tuple[TrackingData, np.ndarray]:
    """Slice only unique `{t-radius .. t+radius}` frames for exact local kinematics."""
    n = tracking.n_frames
    needed = set()
    for t in ref_frame_indices:
        ti = int(t)
        lo = max(0, ti - radius)
        hi = min(n, ti + radius + 1)
        needed.update(range(lo, hi))
    keep = np.asarray(sorted(needed), dtype=np.intp)
    pos_map = {int(orig): i for i, orig in enumerate(keep)}
    new_ref_indices = np.asarray([pos_map[int(t)] for t in ref_frame_indices], dtype=np.intp)

    sub = TrackingData(
        player_xy=tracking.player_xy[keep].copy(),
        player_obs_status=tracking.player_obs_status[keep].copy(),
        player_part_status=tracking.player_part_status[keep].copy(),
        ball_xy=tracking.ball_xy[keep].copy(),
        ball_obs_status=tracking.ball_obs_status[keep].copy(),
        frame_ids=tracking.frame_ids[keep].copy(),
        timestamps_s=tracking.timestamps_s[keep].copy(),
        periods=tracking.periods[keep].copy(),
        frame_flags=tracking.frame_flags[keep].copy(),
        coordinate_spec=tracking.coordinate_spec,
        metadata=tracking.metadata,
        teams=tracking.teams,
        players=tracking.players,
        events=None,
        inferred_substitutions=tracking.inferred_substitutions,
    )
    return sub, new_ref_indices


def apply_degradation(
    tracking: TrackingData,
    condition: DegradationCondition,
    *,
    seed: int = 42,
    exclude_inferred_gk: bool = True,
) -> tuple[TrackingData, float]:
    """Return a degraded **copy** of `tracking` in `metric_center` and empirical dropout %."""
    if identify_coordinate_system(tracking.coordinate_spec) == "metric_center":
        base = tracking
    else:
        base = transform_tracking_coordinates(tracking, "metric_center", dtype=np.float64)

    p_xy = base.player_xy.astype(np.float64, copy=True)
    obs = base.player_obs_status == ObservationStatus.OBSERVED

    # Optionally target outfield players only (matching team-shape evaluation)
    target_mask = np.zeros(p_xy.shape[:2], dtype=bool)
    for pm in base.players:
        if not (exclude_inferred_gk and pm.role_hint == "goalkeeper"):
            target_mask[:, pm.slot_index] = True
    eligible = obs & target_mask
    n_eligible = int(eligible.sum())

    rng = np.random.default_rng(seed)
    dropped = np.zeros(p_xy.shape[:2], dtype=bool)

    if condition.kind == "random_dropout":
        if not (0.0 <= condition.dropout_prob <= 1.0):
            raise ValueError(f"dropout_prob must be in [0, 1], got {condition.dropout_prob}")
        if condition.dropout_prob > 0.0:
            draws = rng.random(size=p_xy.shape[:2])
            dropped = eligible & (draws < condition.dropout_prob)
            p_xy[dropped] = np.nan
    elif condition.kind == "touchline_dropout":
        if condition.y_threshold_m is None or condition.y_threshold_m < 0.0:
            raise ValueError(
                f"touchline_dropout requires y_threshold_m >= 0, got {condition.y_threshold_m}"
            )
        dropped = eligible & (np.abs(p_xy[..., 1]) > condition.y_threshold_m)
        p_xy[dropped] = np.nan
    elif condition.kind == "gaussian_noise":
        if condition.noise_sigma_m < 0.0:
            raise ValueError(f"noise_sigma_m must be >= 0, got {condition.noise_sigma_m}")
        if condition.noise_sigma_m > 0.0:
            noise = rng.normal(0.0, condition.noise_sigma_m, size=p_xy.shape)
            p_xy[eligible] = p_xy[eligible] + noise[eligible]
    else:
        raise ValueError(f"Unknown degradation kind: {condition.kind!r}")

    emp_dropout_pct = (float(dropped.sum()) / n_eligible * 100.0) if n_eligible > 0 else 0.0
    new_obs = classify_coord_pairs(p_xy)

    degraded = TrackingData(
        player_xy=p_xy,
        player_obs_status=new_obs,
        player_part_status=base.player_part_status.copy(),
        ball_xy=base.ball_xy.astype(np.float64, copy=True),
        ball_obs_status=base.ball_obs_status.copy(),
        frame_ids=base.frame_ids.copy(),
        timestamps_s=base.timestamps_s.copy(),
        periods=base.periods.copy(),
        frame_flags=base.frame_flags.copy(),
        coordinate_spec=base.coordinate_spec,
        metadata=base.metadata,
        teams=base.teams,
        players=base.players,
        events=None,
        inferred_substitutions=base.inferred_substitutions,
    )
    return degraded, emp_dropout_pct


def _apply_savgol_to_kinematics(
    kin: MatchKinematics,
    *,
    window_length: int,
    polyorder: int,
) -> MatchKinematics:
    """Smooth player (vx, vy) vectors without bridging NaNs or period boundaries."""
    v_smooth = smooth_savgol_preserving_nans(
        kin.players.velocity,
        periods=kin.periods,
        frame_ids=kin.frame_ids,
        window_length=window_length,
        polyorder=polyorder,
        short_segment_policy="keep_raw",
    )
    sp_smooth = np.hypot(v_smooth[..., 0], v_smooth[..., 1])
    sp_smooth.flags.writeable = False
    players_s = EntityKinematics(
        velocity=v_smooth,
        speed=sp_smooth,
        acceleration=kin.players.acceleration,
        accel_magnitude=kin.players.accel_magnitude,
    )
    return MatchKinematics(
        frame_ids=kin.frame_ids,
        timestamps_s=kin.timestamps_s,
        periods=kin.periods,
        players=players_s,
        ball=kin.ball,
        metadata=kin.metadata,
    )


def _extract_features_at_indices(
    tracking: TrackingData,
    team_ref_indices: dict[str, np.ndarray],
    *,
    min_players: int,
    exclude_inferred_gk: bool,
    orient_attack_direction: bool,
    savgol_window: int | None = None,
    savgol_polyorder: int = 2,
) -> tuple[pd.DataFrame, np.ndarray]:
    kin = compute_kinematics(tracking)
    if savgol_window is not None:
        kin = _apply_savgol_to_kinematics(
            kin, window_length=savgol_window, polyorder=savgol_polyorder
        )
    parts: list[pd.DataFrame] = []
    n_obs_parts: list[np.ndarray] = []
    for team in tracking.teams:
        idx = team_ref_indices.get(team.team_id)
        if idx is None or len(idx) == 0:
            continue
        shape = compute_team_shape(
            tracking,
            team.team_id,
            exclude_inferred_gk=exclude_inferred_gk,
            min_players=min_players,
        )
        feats = build_team_state_features(
            tracking,
            shape,
            kin,
            quality_flags=None,
            play_state=None,
            team_id=team.team_id,
            orient_attack_direction=orient_attack_direction,
            exclude_implausible_player_speed=False,
            fixed_frame_indices=idx,
        )
        parts.append(feats.table)
        n_obs_parts.append(shape.n_observed[idx].astype(np.float64))
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    n_obs_arr = np.concatenate(n_obs_parts) if n_obs_parts else np.empty(0, dtype=np.float64)
    return table, n_obs_arr


def run_masking_benchmark(
    tracking: TrackingData,
    reference_model: CrossMatchModel,
    reference_df: pd.DataFrame,
    conditions: list[DegradationCondition],
    *,
    min_players_eval: int = 3,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    savgol_window: int | None = None,
    savgol_polyorder: int = 2,
    seed: int = 42,
) -> list[MaskingBenchmarkRow]:
    """Evaluate frozen `reference_model` on degraded copies of `tracking`.

    Computes shape MAE/bias, K-Means/GMM ARI and assignment agreement %, mean
    GMM predictive entropy, mean observed outfield count, and mean minimum GMM
    component Mahalanobis distance on paired valid timestamps.
    """
    # Map reference frame_id -> original TrackingData index
    ref_indices_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in tracking.teams:
        t_rows = reference_df[reference_df["team_id"] == team.team_id]
        if len(t_rows) == 0:
            continue
        orig_idx = np.asarray(
            [tracking.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_indices_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)

    radius = (savgol_window // 2 + 1) if savgol_window is not None else 1
    union_ref = np.unique(np.concatenate(all_needed)) if all_needed else np.empty(0, dtype=np.intp)
    compact_base, _ = _extract_neighborhood_tracking(tracking, union_ref, radius=radius)
    # Build mapping from original frame_id -> compact index
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(tracking.frame_ids[i])) for i in idxs],
            dtype=np.intp,
        )
        for tid, idxs in ref_indices_by_team.items()
    }

    # Build aligned unmasked reference table in compact metric_center float64
    compact_metric = (
        compact_base
        if identify_coordinate_system(compact_base.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(compact_base, "metric_center", dtype=np.float64)
    )
    ref_table, _ = _extract_features_at_indices(
        compact_metric,
        compact_idx_by_team,
        min_players=min_players_eval,
        exclude_inferred_gk=exclude_inferred_gk,
        orient_attack_direction=orient_attack_direction,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )
    feature_cols = list(reference_model.feature_columns)
    ref_km, ref_gm, ref_probs = reference_model.predict(ref_table)
    ref_ent = predictive_entropy(ref_probs)
    ref_mahal = min_mahalanobis_distances(reference_model, ref_table)
    n_ref = len(ref_table)

    rows: list[MaskingBenchmarkRow] = []
    for cond in conditions:
        degraded, emp_drop = apply_degradation(
            compact_metric, cond, seed=seed, exclude_inferred_gk=exclude_inferred_gk
        )
        deg_table, deg_n_obs = _extract_features_at_indices(
            degraded,
            compact_idx_by_team,
            min_players=min_players_eval,
            exclude_inferred_gk=exclude_inferred_gk,
            orient_attack_direction=orient_attack_direction,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
        )
        deg_mat = deg_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
        ref_mat = ref_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
        valid = np.isfinite(deg_mat).all(axis=1) & np.isfinite(ref_mat).all(axis=1)
        n_eval = int(valid.sum())
        cov_pct = (n_eval / n_ref * 100.0) if n_ref > 0 else 0.0

        if n_eval > 0:
            deg_valid_df = deg_table.loc[valid].reset_index(drop=True)
            deg_km, deg_gm, deg_probs = reference_model.predict(deg_valid_df)
            deg_ent = predictive_entropy(deg_probs)
            deg_mahal = min_mahalanobis_distances(reference_model, deg_valid_df)
            r_km = ref_km[valid]
            r_gm = ref_gm[valid]
            r_ent_mean = float(np.mean(ref_ent[valid]))
            d_ent_mean = float(np.mean(deg_ent))
            r_mahal_mean = float(np.mean(ref_mahal[valid]))
            d_mahal_mean = float(np.mean(deg_mahal))
            mean_n_obs = float(np.mean(deg_n_obs[valid]))

            km_ari = float(adjusted_rand_score(r_km, deg_km))
            km_agree = float(np.mean(r_km == deg_km) * 100.0)
            gm_ari = float(adjusted_rand_score(r_gm, deg_gm))
            gm_agree = float(np.mean(r_gm == deg_gm) * 100.0)

            diff = deg_mat[valid] - ref_mat[valid]
            shape_mae = {
                col: float(np.mean(np.abs(diff[:, i]))) for i, col in enumerate(feature_cols)
            }
            shape_bias = {col: float(np.mean(diff[:, i])) for i, col in enumerate(feature_cols)}
        else:
            r_ent_mean = d_ent_mean = float("nan")
            r_mahal_mean = d_mahal_mean = mean_n_obs = float("nan")
            km_ari = km_agree = gm_ari = gm_agree = float("nan")
            shape_mae = {col: float("nan") for col in feature_cols}
            shape_bias = {col: float("nan") for col in feature_cols}

        if cond.kind == "random_dropout":
            param = f"p={cond.dropout_prob:.2f}"
        elif cond.kind == "touchline_dropout":
            param = f"|y|>{cond.y_threshold_m:.1f}m"
        else:
            param = f"sigma={cond.noise_sigma_m:.1f}m"

        rows.append(
            MaskingBenchmarkRow(
                condition=cond.name,
                kind=cond.kind,
                param=param,
                empirical_dropout_pct=emp_drop,
                n_ref=n_ref,
                n_evaluated=n_eval,
                coverage_pct=cov_pct,
                kmeans_ari=km_ari,
                kmeans_agreement_pct=km_agree,
                gmm_ari=gm_ari,
                gmm_agreement_pct=gm_agree,
                ref_gmm_mean_entropy=r_ent_mean,
                deg_gmm_mean_entropy=d_ent_mean,
                entropy_delta=d_ent_mean - r_ent_mean,
                mean_n_observed=mean_n_obs,
                ref_mean_min_mahalanobis=r_mahal_mean,
                deg_mean_min_mahalanobis=d_mahal_mean,
                mahalanobis_delta=d_mahal_mean - r_mahal_mean,
                shape_mae=shape_mae,
                shape_bias=shape_bias,
            )
        )
    return rows
