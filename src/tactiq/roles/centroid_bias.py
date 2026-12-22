"""Quantify centroid shift and role-assignment flips caused by player missingness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.experiments.masking_benchmark import (
    DegradationCondition,
    _extract_neighborhood_tracking,
    apply_degradation,
)
from tactiq.roles.matching import RoleTemplate, assign_roles
from tactiq.tracking import TrackingData


@dataclass(frozen=True)
class CentroidBiasRow:
    """Measured centroid shift and role flip rate vs complete unmasked reference."""

    condition: str
    kind: str
    param: str
    empirical_dropout_pct: float
    n_frames_evaluated: int
    mean_n_observed: float
    dx_bias_m: float
    dy_bias_m: float
    dx_mae_m: float
    dy_mae_m: float
    dc_norm_mean_m: float
    dc_norm_median_m: float
    dc_norm_p95_m: float
    n_player_frames_compared: int
    n_role_flips: int
    role_flip_rate_pct: float


def evaluate_centroid_and_role_stability(
    tracking: TrackingData,
    template: RoleTemplate,
    ref_frame_indices_by_team: dict[str, np.ndarray],
    conditions: list[DegradationCondition],
    *,
    seed: int = 42,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    max_team_players: int = 11,
) -> list[CentroidBiasRow]:
    """Measure centroid shift (`dx`, `dy`, `||dc||_2`) and role flip rate under dropout.

    Role flip rate counts the percentage of still-observed players whose assigned
    `role_id` changes solely because other players dropped out and shifted the
    observed centroid / rectangular assignment.
    """
    all_needed = [idxs for idxs in ref_frame_indices_by_team.values() if len(idxs) > 0]
    union_ref = np.unique(np.concatenate(all_needed)) if all_needed else np.empty(0, dtype=np.intp)
    compact_base, _ = _extract_neighborhood_tracking(tracking, union_ref, radius=0)
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(tracking.frame_ids[i])) for i in idxs],
            dtype=np.intp,
        )
        for tid, idxs in ref_frame_indices_by_team.items()
        if len(idxs) > 0
    }
    compact_metric = (
        compact_base
        if identify_coordinate_system(compact_base.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(compact_base, "metric_center", dtype=np.float64)
    )

    ref_assignments = {
        tid: assign_roles(
            compact_metric,
            template,
            tid,
            frame_indices=c_idx,
            exclude_inferred_gk=exclude_inferred_gk,
            orient_attack_direction=orient_attack_direction,
            max_team_players=max_team_players,
        )
        for tid, c_idx in compact_idx_by_team.items()
    }

    rows: list[CentroidBiasRow] = []
    for cond in conditions:
        degraded, emp_drop = apply_degradation(
            compact_metric, cond, seed=seed, exclude_inferred_gk=exclude_inferred_gk
        )
        dx_parts: list[np.ndarray] = []
        dy_parts: list[np.ndarray] = []
        dc_parts: list[np.ndarray] = []
        n_obs_parts: list[np.ndarray] = []
        total_compared = 0
        total_flips = 0

        for tid, c_idx in compact_idx_by_team.items():
            ref_res = ref_assignments[tid]
            deg_res = assign_roles(
                degraded,
                template,
                tid,
                frame_indices=c_idx,
                exclude_inferred_gk=exclude_inferred_gk,
                orient_attack_direction=orient_attack_direction,
                max_team_players=max_team_players,
            )
            valid_f = np.isfinite(ref_res.centroid).all(axis=1) & np.isfinite(deg_res.centroid).all(
                axis=1
            )
            if np.any(valid_f):
                dc = deg_res.centroid[valid_f] - ref_res.centroid[valid_f]
                dx_parts.append(dc[:, 0])
                dy_parts.append(dc[:, 1])
                dc_parts.append(np.hypot(dc[:, 0], dc[:, 1]))
                n_obs_parts.append(deg_res.n_observed[valid_f].astype(np.float64))

            # Compare assigned role_id for every player still observed in BOTH ref and deg
            both_obs = (ref_res.slot_to_role >= 0) & (deg_res.slot_to_role >= 0)
            total_compared += int(both_obs.sum())
            total_flips += int(
                (ref_res.slot_to_role[both_obs] != deg_res.slot_to_role[both_obs]).sum()
            )

        if dc_parts:
            dx = np.concatenate(dx_parts)
            dy = np.concatenate(dy_parts)
            dc_norm = np.concatenate(dc_parts)
            n_obs = np.concatenate(n_obs_parts)
            n_frames_eval = len(dc_norm)
            mean_n_obs = float(np.mean(n_obs))
            dx_bias = float(np.mean(dx))
            dy_bias = float(np.mean(dy))
            dx_mae = float(np.mean(np.abs(dx)))
            dy_mae = float(np.mean(np.abs(dy)))
            dc_mean = float(np.mean(dc_norm))
            dc_med = float(np.median(dc_norm))
            dc_p95 = float(np.percentile(dc_norm, 95))
        else:
            n_frames_eval = 0
            mean_n_obs = dx_bias = dy_bias = dx_mae = dy_mae = dc_mean = dc_med = dc_p95 = float(
                "nan"
            )

        flip_rate = (total_flips / total_compared * 100.0) if total_compared > 0 else float("nan")
        if cond.kind == "random_dropout":
            param = f"p={cond.dropout_prob:.2f}"
        elif cond.kind == "touchline_dropout":
            param = f"|y|>{cond.y_threshold_m:.1f}m"
        else:
            param = f"sigma={cond.noise_sigma_m:.1f}m"

        rows.append(
            CentroidBiasRow(
                condition=cond.name,
                kind=cond.kind,
                param=param,
                empirical_dropout_pct=emp_drop,
                n_frames_evaluated=n_frames_eval,
                mean_n_observed=mean_n_obs,
                dx_bias_m=dx_bias,
                dy_bias_m=dy_bias,
                dx_mae_m=dx_mae,
                dy_mae_m=dy_mae,
                dc_norm_mean_m=dc_mean,
                dc_norm_median_m=dc_med,
                dc_norm_p95_m=dc_p95,
                n_player_frames_compared=total_compared,
                n_role_flips=total_flips,
                role_flip_rate_pct=flip_rate,
            )
        )
    return rows
