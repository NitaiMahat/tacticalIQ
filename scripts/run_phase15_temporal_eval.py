"""Phase 15: Targeted > 1.5 s masked temporal modeling & provenance audit.

Evaluates a lightweight, zero-PyTorch heteroscedastic masked temporal MLP predicting
displacement `(dx, dy)` and predictive uncertainty `(sx, sy)` strictly on multi-second
gaps `(1.5, 15.0] s` where bounded `const_vel (1.5 s)` stops extrapolating.

Leakage guarantees:
  - Deterministic match-level SkillCorner split: 14 train / 3 val / 3 held-out test.
  - Training/validation samples drawn strictly from `OBSERVED` (`is_detected=True`)
    camera-present frames — zero `EXTRAPOLATED` coordinates ever enter model inputs.
  - Early stopping & post-hoc variance calibration (`calibration_scale`) fit strictly
    on the 3 validation matches; test matches remain completely unseen.
  - Every `const_vel` cell retains `EstimateSource.EXTRAPOLATED`; every MLP cell is
    tagged `EstimateSource.MODEL_ESTIMATED`; every `OBSERVED` cell stays `NONE`.

Two independent testbeds:
  A. 3 held-out SkillCorner matches (10 Hz, native camera exits vs EXTRAPOLATED ref).
  B. Unseen Metrica Game 3 EPTS (25 Hz, `edge_18m` + contiguous `camera_polygon`
     vs true optical tracking positions — zero-shot cross-provider transfer).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from tactiq.coordinates import transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.imputation import (
    MaskedTemporalMLP,
    TemporalTrainingConfig,
    apply_temporal_model_imputation,
    build_masked_training_samples,
    constant_velocity_extrapolation,
)
from tactiq.loading import load_metrica_epts_match, load_metrica_match, load_skillcorner_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.metrics.kinematics import EntityKinematics, MatchKinematics
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.roles import assign_roles, fit_role_template
from tactiq.tracking import EstimateSource, ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
OUTPUT_JSON = ROOT / "reports/phase15_temporal_eval.json"

SEED = 42
K_CLUSTERS = 4
METRICA_STEP = 25
SC_STEP = 10
MIN_PLAYERS_EVAL = 3
CV_MAX_GAP_S = 1.5
CV_VEL_BASE_GAP_S = 0.5
MODEL_MIN_GAP_S = 1.5
MODEL_MAX_GAP_S = 15.0
N_TRAIN_MATCHES = 14
N_VAL_MATCHES = 3
SAMPLES_PER_TRAIN_MATCH = 5000
SAMPLES_PER_VAL_MATCH = 4000
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")

# 2D isotropic Gaussian rayleigh radial thresholds for 68% and 90% coverage
_CHI2_2D_R68 = float(np.sqrt(-2.0 * np.log(1.0 - 0.68)))
_CHI2_2D_R90 = float(np.sqrt(-2.0 * np.log(1.0 - 0.90)))


def _prepare_metrica(game_num: int):
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    mid = f"metrica_game_{game_num}"
    if game_num in (1, 2):
        match = load_metrica_match(gdir, match_id=mid, verify_checksums=True)
    else:
        match = load_metrica_epts_match(gdir, match_id=mid, verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    df = build_match_team_state_features(match, shapes, kin, flags, ps, step=METRICA_STEP)
    return match, ps, df


def _build_extrapolated_reference(tr_det: TrackingData, extras) -> TrackingData:
    xy = tr_det.player_xy.astype(np.float64, copy=True)
    ext_mask = extras.player_estimate_source == EstimateSource.EXTRAPOLATED
    xy[ext_mask] = extras.extrapolated_player_xy[ext_mask].astype(np.float64)
    return TrackingData(
        player_xy=xy,
        player_obs_status=classify_coord_pairs(xy),
        player_part_status=tr_det.player_part_status.copy(),
        ball_xy=tr_det.ball_xy.astype(np.float64, copy=True),
        ball_obs_status=tr_det.ball_obs_status.copy(),
        frame_ids=tr_det.frame_ids.copy(),
        timestamps_s=tr_det.timestamps_s.copy(),
        periods=tr_det.periods.copy(),
        frame_flags=tr_det.frame_flags.copy(),
        coordinate_spec=tr_det.coordinate_spec,
        metadata=tr_det.metadata,
        teams=tr_det.teams,
        players=tr_det.players,
        events=None,
    )


def _align_phases_mask(tracking: TrackingData, phases_df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of frames falling inside any annotated `phases_of_play` interval."""
    active = np.zeros(tracking.n_frames, dtype=bool)
    fids = tracking.frame_ids
    periods = tracking.periods
    for row in phases_df.itertuples(index=False):
        pnum = int(row.period)
        lo = int(np.searchsorted(fids, int(row.frame_start), side="left"))
        hi = int(np.searchsorted(fids, int(row.frame_end), side="left"))
        if hi <= lo:
            continue
        pmask = periods[lo:hi] == pnum
        if np.any(pmask):
            active[lo:hi] |= pmask
    return active


def _slice_eval_tracking(tr: TrackingData, union_idx: np.ndarray) -> TrackingData:
    return TrackingData(
        player_xy=tr.player_xy[union_idx].copy(),
        player_obs_status=tr.player_obs_status[union_idx].copy(),
        player_part_status=tr.player_part_status[union_idx].copy(),
        ball_xy=tr.ball_xy[union_idx].copy(),
        ball_obs_status=tr.ball_obs_status[union_idx].copy(),
        frame_ids=tr.frame_ids[union_idx].copy(),
        timestamps_s=tr.timestamps_s[union_idx].copy(),
        periods=tr.periods[union_idx].copy(),
        frame_flags=tr.frame_flags[union_idx].copy(),
        coordinate_spec=tr.coordinate_spec,
        metadata=tr.metadata,
        teams=tr.teams,
        players=tr.players,
        events=None,
    )


def _slice_kin(kin: MatchKinematics, union_idx: np.ndarray) -> MatchKinematics:
    return MatchKinematics(
        frame_ids=kin.frame_ids[union_idx],
        timestamps_s=kin.timestamps_s[union_idx],
        periods=kin.periods[union_idx],
        players=EntityKinematics(
            velocity=kin.players.velocity[union_idx],
            speed=kin.players.speed[union_idx],
            acceleration=kin.players.acceleration[union_idx],
            accel_magnitude=kin.players.accel_magnitude[union_idx],
        ),
        ball=EntityKinematics(
            velocity=kin.ball.velocity[union_idx],
            speed=kin.ball.speed[union_idx],
            acceleration=kin.ball.acceleration[union_idx],
            accel_magnitude=kin.ball.accel_magnitude[union_idx],
        ),
        metadata=kin.metadata,
    )


def _extract_fast(
    tracking: TrackingData,
    union_idx: np.ndarray,
    idx_in_union: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute kinematics on full timeline and ConvexHull shape on 1 Hz eval slice."""
    kin_full = compute_kinematics(tracking)
    tr_sub = _slice_eval_tracking(tracking, union_idx)
    kin_sub = _slice_kin(kin_full, union_idx)
    parts: list[pd.DataFrame] = []
    n_obs: dict[str, np.ndarray] = {}
    for team in tracking.teams:
        u_idx = idx_in_union[team.team_id]
        shape = compute_team_shape(
            tr_sub, team.team_id, exclude_inferred_gk=True, min_players=MIN_PLAYERS_EVAL
        )
        feats = build_team_state_features(
            tr_sub,
            shape,
            kin_sub,
            quality_flags=None,
            play_state=None,
            team_id=team.team_id,
            orient_attack_direction=True,
            exclude_implausible_player_speed=False,
            fixed_frame_indices=u_idx,
        )
        parts.append(feats.table)
        n_obs[team.team_id] = shape.n_observed[u_idx].astype(np.float64)
    return pd.concat(parts, ignore_index=True), n_obs


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    fin = np.isfinite(scores)
    if fin.sum() < 2 or len(np.unique(y_true[fin])) < 2:
        return None
    return float(roc_auc_score(y_true[fin], scores[fin]))


def _compute_calibration_metrics(
    err_xy: np.ndarray,
    sig_xy_raw: np.ndarray,
    cal_scale: float,
    horizons_s: np.ndarray,
) -> dict[str, object]:
    """Compute accuracy, correlation, and 2D Gaussian coverage overall and by horizon."""
    sig_xy_cal = sig_xy_raw * cal_scale
    err_n = np.hypot(err_xy[:, 0], err_xy[:, 1])
    sig_raw_n = np.hypot(sig_xy_raw[:, 0], sig_xy_raw[:, 1])
    sig_cal_n = np.hypot(sig_xy_cal[:, 0], sig_xy_cal[:, 1])
    # Standardized Mahalanobis radius (diagonal Gaussian)
    z_cal = np.hypot(
        err_xy[:, 0] / np.maximum(sig_xy_cal[:, 0], 1e-6),
        err_xy[:, 1] / np.maximum(sig_xy_cal[:, 1], 1e-6),
    )
    z_raw = np.hypot(
        err_xy[:, 0] / np.maximum(sig_xy_raw[:, 0], 1e-6),
        err_xy[:, 1] / np.maximum(sig_xy_raw[:, 1], 1e-6),
    )

    def _bucket(mask: np.ndarray) -> dict[str, float | int]:
        e = err_n[mask]
        sr = sig_raw_n[mask]
        sc = sig_cal_n[mask]
        zr = z_raw[mask]
        zc = z_cal[mask]
        if e.size < 2:
            return {"n": int(e.size)}
        pr = float(np.corrcoef(sc, e)[0, 1]) if np.std(sc) > 1e-9 and np.std(e) > 1e-9 else 0.0
        sp = float(spearmanr(sc, e).statistic)
        return {
            "n": int(e.size),
            "rmse_m": float(np.sqrt(np.mean(e * e))),
            "mae_m": float(np.mean(e)),
            "mean_sigma_raw_m": float(np.mean(sr)),
            "mean_sigma_cal_m": float(np.mean(sc)),
            "rms_z_raw": float(np.sqrt(np.mean(zr * zr) / 2.0)),
            "rms_z_cal": float(np.sqrt(np.mean(zc * zc) / 2.0)),
            "cov68_raw": float(np.mean(zr <= _CHI2_2D_R68)),
            "cov68_cal": float(np.mean(zc <= _CHI2_2D_R68)),
            "cov90_raw": float(np.mean(zr <= _CHI2_2D_R90)),
            "cov90_cal": float(np.mean(zc <= _CHI2_2D_R90)),
            "pearson_r_sigma_err": pr,
            "spearman_rho_sigma_err": sp if np.isfinite(sp) else 0.0,
        }

    buckets = {
        "overall_1.5_15s": _bucket(np.ones(len(err_n), dtype=bool)),
        "h_1.5_3.0s": _bucket((horizons_s > 1.5) & (horizons_s <= 3.0)),
        "h_3.0_6.0s": _bucket((horizons_s > 3.0) & (horizons_s <= 6.0)),
        "h_6.0_15.0s": _bucket((horizons_s > 6.0) & (horizons_s <= 15.0)),
    }
    return buckets


def _points_in_convex_quad(pts: np.ndarray, quad: np.ndarray) -> np.ndarray:
    a = quad
    b = np.roll(quad, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None, :, :]
    cross = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]
    return np.all(cross >= 0.0, axis=1) | np.all(cross <= 0.0, axis=1)


def _outfield_mask(tracking: TrackingData) -> np.ndarray:
    m = np.zeros((tracking.n_frames, tracking.n_players), dtype=bool)
    for pm in tracking.players:
        if pm.role_hint != "goalkeeper":
            m[:, pm.slot_index] = True
    return m


def _apply_contiguous_camera_polygon(
    base_metric: TrackingData,
    sc_polys: np.ndarray,
    sc_ball_x: np.ndarray,
    *,
    start_offset: int = 0,
) -> tuple[TrackingData, float]:
    p_xy = base_metric.player_xy.astype(np.float64, copy=True)
    obs = base_metric.player_obs_status == ObservationStatus.OBSERVED
    eligible = obs & _outfield_mask(base_metric)
    ball_xy = base_metric.ball_xy.astype(np.float64, copy=False)
    ball_obs = base_metric.ball_obs_status == ObservationStatus.OBSERVED

    n_sc = len(sc_polys)
    dropped = np.zeros(p_xy.shape[:2], dtype=bool)
    for t in range(base_metric.n_frames):
        elig_t = np.flatnonzero(eligible[t])
        if elig_t.size == 0:
            continue
        sc_i = (start_offset + int(t / 2.5)) % n_sc
        anchor_x = float(ball_xy[t, 0]) if ball_obs[t] else float(np.mean(p_xy[t, elig_t, 0]))
        quad = sc_polys[sc_i].copy()
        quad[:, 0] += anchor_x - float(sc_ball_x[sc_i])
        inside = _points_in_convex_quad(p_xy[t, elig_t], quad)
        dropped[t, elig_t[~inside]] = True

    p_xy[dropped] = np.nan
    emp_drop_pct = float(dropped.sum()) / float(eligible.sum()) * 100.0
    degraded = TrackingData(
        player_xy=p_xy,
        player_obs_status=classify_coord_pairs(p_xy),
        player_part_status=base_metric.player_part_status.copy(),
        ball_xy=base_metric.ball_xy.astype(np.float64, copy=True),
        ball_obs_status=base_metric.ball_obs_status.copy(),
        frame_ids=base_metric.frame_ids.copy(),
        timestamps_s=base_metric.timestamps_s.copy(),
        periods=base_metric.periods.copy(),
        frame_flags=base_metric.frame_flags.copy(),
        coordinate_spec=base_metric.coordinate_spec,
        metadata=base_metric.metadata,
        teams=base_metric.teams,
        players=base_metric.players,
        events=None,
        inferred_substitutions=base_metric.inferred_substitutions,
    )
    return degraded, emp_drop_pct


def _eval_roles_subset(
    ref_metric: TrackingData,
    cand_metric: TrackingData,
    template,
    eval_idx_by_team: dict[str, np.ndarray],
    gt_1p5_row_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    dcs_all: list[np.ndarray] = []
    wy_all: list[np.ndarray] = []
    dcs_gt: list[np.ndarray] = []
    wy_gt: list[np.ndarray] = []
    n_cmp_all = n_flip_all = 0
    n_cmp_gt = n_flip_gt = 0
    offset = 0

    for team in ref_metric.teams:
        idx = eval_idx_by_team[team.team_id]
        row_gt = gt_1p5_row_mask[offset : offset + len(idx)]
        offset += len(idx)
        r_res = assign_roles(
            ref_metric, template, team.team_id, frame_indices=idx, exclude_inferred_gk=True
        )
        c_res = assign_roles(
            cand_metric, template, team.team_id, frame_indices=idx, exclude_inferred_gk=True
        )
        ok = (
            (r_res.n_observed == template.n_roles)
            & np.all(np.isfinite(r_res.centroid), axis=1)
            & np.all(np.isfinite(c_res.centroid), axis=1)
        )
        if not ok.any():
            continue
        sign = np.ones(len(idx), dtype=np.float64)
        for p in np.unique(ref_metric.periods[idx]):
            if team.attacking_direction(int(p)).direction == "-x":
                sign[ref_metric.periods[idx] == p] = -1.0
        dc = c_res.centroid - r_res.centroid
        r_role = r_res.slot_to_role
        c_role = c_res.slot_to_role
        both = (r_role >= 0) & (c_role >= 0)

        dcs_all.append(dc[ok])
        wy_all.append(dc[ok, 1] * sign[ok])
        b_ok = both[ok]
        n_cmp_all += int(b_ok.sum())
        n_flip_all += int((r_role[ok][b_ok] != c_role[ok][b_ok]).sum())

        ok_gt = ok & row_gt
        if ok_gt.any():
            dcs_gt.append(dc[ok_gt])
            wy_gt.append(dc[ok_gt, 1] * sign[ok_gt])
            b_gt = both[ok_gt]
            n_cmp_gt += int(b_gt.sum())
            n_flip_gt += int((r_role[ok_gt][b_gt] != c_role[ok_gt][b_gt]).sum())

    def _pack(dcs, wys, nc, nf) -> dict[str, float]:
        if not dcs:
            return {
                "n_frames": 0,
                "dc_norm_mean_m": float("nan"),
                "dc_norm_p95_m": float("nan"),
                "dy_world_bias_m": float("nan"),
                "role_flip_rate_pct": float("nan"),
            }
        adc = np.concatenate(dcs, axis=0)
        awy = np.concatenate(wys, axis=0)
        norms = np.hypot(adc[:, 0], adc[:, 1])
        return {
            "n_frames": len(norms),
            "dc_norm_mean_m": float(np.mean(norms)),
            "dc_norm_p95_m": float(np.percentile(norms, 95)),
            "dy_world_bias_m": float(np.mean(awy)),
            "role_flip_rate_pct": (nf / nc * 100.0) if nc > 0 else float("nan"),
        }

    return {
        "overall": _pack(dcs_all, wy_all, n_cmp_all, n_flip_all),
        "gt_1p5s_frames": _pack(dcs_gt, wy_gt, n_cmp_gt, n_flip_gt),
    }


def _evaluate_suite_on_match(
    name: str,
    ref_tr: TrackingData,
    det_tr: TrackingData,
    cv_res,
    tm_res,
    models: dict[str, tuple[object, list[str]]],
    template,
    eval_idx_by_team: dict[str, np.ndarray],
) -> dict[str, object]:
    """Compare unimputed, const_vel (1.5 s), and temporal_model (>1.5 s) vs ref_tr."""
    union_idx = np.unique(np.concatenate(list(eval_idx_by_team.values())))
    u_map = {int(orig): i for i, orig in enumerate(union_idx)}
    idx_in_union = {
        tid: np.asarray([u_map[int(i)] for i in idxs], dtype=np.intp)
        for tid, idxs in eval_idx_by_team.items()
    }

    cv_tr = cv_res.to_tracking_data(det_tr)
    tm_tr = tm_res.imputation.to_tracking_data(det_tr)

    # Identify rows containing at least one MODEL_ESTIMATED (>1.5 s) filled slot
    gt_flags_parts: list[np.ndarray] = []
    raw_miss_parts: list[np.ndarray] = []
    sigma_sum_parts: list[np.ndarray] = []
    n_drop_total = n_drop_gt15 = n_fill_cv = n_fill_tm_extra = 0
    for team in ref_tr.teams:
        idx = eval_idx_by_team[team.team_id]
        out_slots = np.asarray(
            [
                s
                for s in ref_tr.team_slot_indices(team.team_id)
                if ref_tr.players[s].role_hint != "goalkeeper"
            ],
            dtype=np.intp,
        )
        r_obs = ref_tr.player_obs_status[idx[:, None], out_slots[None, :]] == (
            ObservationStatus.OBSERVED
        )
        d_obs = det_tr.player_obs_status[idx[:, None], out_slots[None, :]] == (
            ObservationStatus.OBSERVED
        )
        miss_d = r_obs & (~d_obs)
        src_tm = tm_res.imputation.player_estimate_source[idx[:, None], out_slots[None, :]]
        is_ext = (src_tm == EstimateSource.EXTRAPOLATED) & miss_d
        is_mod = (src_tm == EstimateSource.MODEL_ESTIMATED) & miss_d
        gt_flags_parts.append(np.any(is_mod, axis=1))
        raw_miss_parts.append(np.sum(miss_d, axis=1).astype(np.float64))

        sig_slice = tm_res.uncertainty_sigma_m[idx[:, None], out_slots[None, :]]
        sig_fin = np.where(np.isfinite(sig_slice), sig_slice, 0.0)
        sigma_sum_parts.append(np.sum(np.where(is_mod, sig_fin, 0.0), axis=1))

        n_drop_total += int(miss_d.sum())
        n_drop_gt15 += int((miss_d & (~is_ext)).sum())
        n_fill_cv += int(is_ext.sum())
        n_fill_tm_extra += int(is_mod.sum())

    gt_row_mask = np.concatenate(gt_flags_parts)
    raw_miss_cnt = np.concatenate(raw_miss_parts)
    sigma_sum_row = np.concatenate(sigma_sum_parts)

    # Pointwise error & calibration strictly on MODEL_ESTIMATED cells overlapping ref_tr
    mod_all = (
        (tm_res.imputation.player_estimate_source == EstimateSource.MODEL_ESTIMATED)
        & (ref_tr.player_obs_status == ObservationStatus.OBSERVED)
        & np.isfinite(tm_res.uncertainty_sigma_m)
    )
    # Restrict to camera-present eval union frames for fair comparison with tactical eval
    eval_mask_2d = np.zeros(mod_all.shape, dtype=bool)
    eval_mask_2d[union_idx, :] = True
    mod_eval = mod_all & eval_mask_2d
    if mod_eval.any():
        e_vec = tm_res.imputation.player_xy[mod_eval] - ref_tr.player_xy[mod_eval]
        e_norm = np.hypot(e_vec[:, 0], e_vec[:, 1])
        s_vec = tm_res.uncertainty_sigma_m[mod_eval]
        pr = float(np.corrcoef(s_vec, e_norm)[0, 1]) if np.std(s_vec) > 1e-9 else 0.0
        sp = float(spearmanr(s_vec, e_norm).statistic)
        pointwise_vs_ref = {
            "n_cells": int(mod_eval.sum()),
            "rmse_m": float(np.sqrt(np.mean(e_norm * e_norm))),
            "mae_m": float(np.mean(e_norm)),
            "mean_sigma_cal_m": float(np.mean(s_vec)),
            "pearson_r_sigma_err": pr,
            "spearman_rho_sigma_err": sp if np.isfinite(sp) else 0.0,
        }
    else:
        pointwise_vs_ref = {"n_cells": 0}

    ref_df, ref_n_map = _extract_fast(ref_tr, union_idx, idx_in_union)
    ref_n = np.concatenate([ref_n_map[t.team_id] for t in ref_tr.teams])

    methods_out: dict[str, object] = {}
    for m_name, cand_tr, fill_pct in (
        ("unimputed", det_tr, 0.0),
        (
            "const_vel",
            cv_tr,
            (n_fill_cv / n_drop_total * 100.0) if n_drop_total > 0 else 0.0,
        ),
        (
            "temporal_model",
            tm_tr,
            ((n_fill_cv + n_fill_tm_extra) / n_drop_total * 100.0) if n_drop_total > 0 else 0.0,
        ),
    ):
        cand_df, cand_n_map = _extract_fast(cand_tr, union_idx, idx_in_union)
        cand_n = np.concatenate([cand_n_map[t.team_id] for t in ref_tr.teams])
        post_miss_cnt = np.maximum(0.0, ref_n - cand_n)
        roles = _eval_roles_subset(ref_tr, cand_tr, template, eval_idx_by_team, gt_row_mask)

        clustering: dict[str, dict[str, object]] = {}
        for v_name, (model, fcols) in models.items():
            rmat = ref_df.loc[:, fcols].to_numpy(dtype=np.float64)
            cmat = cand_df.loc[:, fcols].to_numpy(dtype=np.float64)
            r_fin = np.isfinite(rmat).all(axis=1)
            both_fin = r_fin & np.isfinite(cmat).all(axis=1)

            v_pack: dict[str, object] = {}
            for s_name, s_mask in (
                ("overall", np.ones(len(ref_df), dtype=bool)),
                ("gt_1p5s_frames", gt_row_mask),
            ):
                den = int((r_fin & s_mask).sum())
                valid = both_fin & s_mask
                if valid.sum() < 5 or den == 0:
                    v_pack[s_name] = {"n_eval": int(valid.sum())}
                    continue
                r_v = ref_df.loc[valid].reset_index(drop=True)
                c_v = cand_df.loc[valid].reset_index(drop=True)
                rk, rg, _ = model.predict(r_v)
                ck, cg, _ = model.predict(c_v)
                is_err = (cg != rg).astype(np.int8)
                dm = min_mahalanobis_distances(model, c_v)
                # Provenance-aware uncertainty: still-missing penalty + model sigma sum
                uncert_comb = post_miss_cnt[valid] + (
                    sigma_sum_row[valid] / 10.0 if m_name == "temporal_model" else 0.0
                )
                v_pack[s_name] = {
                    "n_eval": int(valid.sum()),
                    "cov_pct": float(valid.sum() / den * 100.0),
                    "kmeans_ari": float(adjusted_rand_score(rk, ck)),
                    "gmm_ari": float(adjusted_rand_score(rg, cg)),
                    "dm_min": float(np.mean(dm)),
                    "auc_post": _safe_auroc(is_err, post_miss_cnt[valid]),
                    "auc_raw": _safe_auroc(is_err, raw_miss_cnt[valid]),
                    "auc_dm": _safe_auroc(is_err, dm),
                    "auc_sigma_plus_miss": (
                        _safe_auroc(is_err, uncert_comb) if m_name == "temporal_model" else None
                    ),
                }
            clustering[v_name] = v_pack

        methods_out[m_name] = {
            "fill_total_pct": round(fill_pct, 2),
            "roles": roles,
            "clustering": clustering,
        }

    return {
        "name": name,
        "n_team_frames_overall": len(ref_df),
        "n_team_frames_gt_1p5s": int(gt_row_mask.sum()),
        "n_dropped_total_cells": n_drop_total,
        "n_dropped_gt_1p5s_cells": n_drop_gt15,
        "n_filled_const_vel_cells": n_fill_cv,
        "n_filled_temporal_model_cells": n_fill_tm_extra,
        "pointwise_model_vs_ref": pointwise_vs_ref,
        "methods": methods_out,
    }


def _aggregate_sc_test_matches(per_match: list[dict[str, object]]) -> dict[str, object]:
    """Mean across the 3 held-out SkillCorner test matches for compact reporting."""
    out: dict[str, object] = {}
    for m_name in ("unimputed", "const_vel", "temporal_model"):
        m_agg: dict[str, object] = {
            "fill_total_pct_mean": float(
                np.mean([float(r["methods"][m_name]["fill_total_pct"]) for r in per_match])
            ),
            "roles": {},
            "clustering": {},
        }
        for scope in ("overall", "gt_1p5s_frames"):
            rk = ("dc_norm_mean_m", "dc_norm_p95_m", "dy_world_bias_m", "role_flip_rate_pct")
            m_agg["roles"][scope] = {  # type: ignore[index]
                k: float(
                    np.nanmean([float(r["methods"][m_name]["roles"][scope][k]) for r in per_match])
                )
                for k in rk
            }
        for v_name in ("full_raw", "shape_only"):
            m_agg["clustering"][v_name] = {}  # type: ignore[index]
            for scope in ("overall", "gt_1p5s_frames"):
                ck = (
                    "cov_pct",
                    "kmeans_ari",
                    "gmm_ari",
                    "dm_min",
                    "auc_post",
                    "auc_raw",
                    "auc_dm",
                    "auc_sigma_plus_miss",
                )
                s_dict: dict[str, float | None] = {}
                for k in ck:
                    vals = [
                        r["methods"][m_name]["clustering"][v_name][scope].get(k) for r in per_match
                    ]
                    fin = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
                    s_dict[k] = float(np.mean(fin)) if fin else None
                m_agg["clustering"][v_name][scope] = s_dict  # type: ignore[index]
        out[m_name] = m_agg
    return out


def _print_suite_table(title: str, res: dict[str, object], scope: str = "gt_1p5s_frames") -> None:
    print(f"\n  [{title} | scope={scope}]")
    hdr = (
        f"    {'method':<15} {'fill%':>5} {'v':<5} {'KM_ARI':>6} {'GM_ARI':>6} "
        f"{'dM':>5} {'AUC_p':>6} {'AUC_r':>6} {'AUC_dM':>6} {'AUC_σ':>6} "
        f"{'||dc||':>6} {'p95':>6} {'flip%':>6}"
    )
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    methods = res.get("methods", res)
    for m_name in ("unimputed", "const_vel", "temporal_model"):
        m = methods[m_name]
        fill = m["fill_total_pct"] if "fill_total_pct" in m else m["fill_total_pct_mean"]
        rl = m["roles"][scope]
        for v_name in ("full_raw", "shape_only"):
            c = m["clustering"][v_name][scope]
            if "kmeans_ari" not in c:
                continue
            vs = "full" if v_name == "full_raw" else "shap"
            ap = f"{c['auc_post']:.3f}" if c["auc_post"] is not None else "  n/a"
            ar = f"{c['auc_raw']:.3f}" if c["auc_raw"] is not None else "  n/a"
            ad = f"{c['auc_dm']:.3f}" if c["auc_dm"] is not None else "  n/a"
            asg = (
                f"{c['auc_sigma_plus_miss']:.3f}"
                if c.get("auc_sigma_plus_miss") is not None
                else "  n/a"
            )
            print(
                f"    {m_name:<15} {fill:5.1f} {vs:<5} {c['kmeans_ari']:6.3f} {c['gmm_ari']:6.3f} "
                f"{c['dm_min']:5.2f} {ap:>6} {ar:>6} {ad:>6} {asg:>6} "
                f"{rl['dc_norm_mean_m']:6.2f} {rl['dc_norm_p95_m']:6.2f} {rl['role_flip_rate_pct']:6.2f}"
            )


def main() -> None:
    t0 = time.perf_counter()

    # 1. Deterministic match-level split across 20 SkillCorner matches
    all_ids = sorted(p.name.removeprefix("match_") for p in SC_ROOT.glob("match_*") if p.is_dir())
    assert len(all_ids) == 20, f"Expected 20 SkillCorner matches, found {len(all_ids)}"
    perm = np.random.default_rng(SEED).permutation(len(all_ids))
    train_ids = sorted(all_ids[int(i)] for i in perm[:N_TRAIN_MATCHES])
    val_ids = sorted(
        all_ids[int(i)] for i in perm[N_TRAIN_MATCHES : N_TRAIN_MATCHES + N_VAL_MATCHES]
    )
    test_ids = sorted(all_ids[int(i)] for i in perm[N_TRAIN_MATCHES + N_VAL_MATCHES :])
    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))
    print(f"SkillCorner match split (seed={SEED}):")
    print(f"  train ({len(train_ids)}): {train_ids}")
    print(f"  val   ({len(val_ids)}): {val_ids}")
    print(f"  test  ({len(test_ids)}): {test_ids}")

    # 2. Build strictly OBSERVED-only masked training & val samples
    print("\nSampling OBSERVED-only masked (> 1.5 s) displacement pairs...")
    ts0 = time.perf_counter()
    x_tr_parts, y_tr_parts, h_tr_parts = [], [], []
    for i, mid in enumerate(train_ids):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, hi = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            max_samples=SAMPLES_PER_TRAIN_MATCH,
            seed=SEED + i,
        )
        x_tr_parts.append(xi)
        y_tr_parts.append(yi)
        h_tr_parts.append(hi)
    X_train = np.concatenate(x_tr_parts, axis=0)
    y_train = np.concatenate(y_tr_parts, axis=0)
    h_train = np.concatenate(h_tr_parts, axis=0)

    x_va_parts, y_va_parts = [], []
    for i, mid in enumerate(val_ids):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _hi = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            max_samples=SAMPLES_PER_VAL_MATCH,
            seed=100 + SEED + i,
        )
        x_va_parts.append(xi)
        y_va_parts.append(yi)
    X_val = np.concatenate(x_va_parts, axis=0)
    y_val = np.concatenate(y_va_parts, axis=0)
    print(
        f"  Sampled X_train={X_train.shape}, X_val={X_val.shape} "
        f"in {time.perf_counter() - ts0:.1f}s (h=[{h_train.min():.1f}, {h_train.max():.1f}]s)"
    )

    # 3. Train heteroscedastic MaskedTemporalMLP (pure NumPy)
    print("\nTraining MaskedTemporalMLP (hidden=64, Gaussian NLL, lateral flip aug)...")
    tm_t0 = time.perf_counter()
    cfg = TemporalTrainingConfig(
        hidden_dim=64,
        learning_rate=2e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=45,
        patience=8,
        augment_lateral_flip=True,
        seed=SEED,
    )
    temporal_model = MaskedTemporalMLP(hidden_dim=cfg.hidden_dim, seed=cfg.seed)
    history = temporal_model.fit(X_train, y_train, X_val, y_val, cfg)
    print(
        f"  Trained in {time.perf_counter() - tm_t0:.1f}s | "
        f"best_epoch={history.best_epoch}/{len(history.val_nll)} | "
        f"val_nll={history.val_nll[history.best_epoch - 1]:.3f} | "
        f"val_rmse={history.val_rmse_m[history.best_epoch - 1]:.2f}m | "
        f"cal_scale={history.calibration_scale:.3f}"
    )

    # 4. Evaluate calibration strictly on held-out 3 SkillCorner test matches (OBSERVED-only)
    print(
        "\nEvaluating OBSERVED-only displacement accuracy & uncertainty calibration on 3 test matches..."
    )
    x_te_parts, y_te_parts, h_te_parts = [], [], []
    sc_test_loaded = []
    for i, mid in enumerate(test_ids):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=True,
        )
        sc_test_loaded.append((mid, tr, ex))
        xi, yi, hi = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            max_samples=SAMPLES_PER_VAL_MATCH,
            seed=200 + SEED + i,
        )
        x_te_parts.append(xi)
        y_te_parts.append(yi)
        h_te_parts.append(hi)
    X_test = np.concatenate(x_te_parts, axis=0)
    y_test = np.concatenate(y_te_parts, axis=0)
    h_test = np.concatenate(h_te_parts, axis=0)
    mu_te, sig_raw_te = temporal_model.predict(X_test, calibrated=False)
    calib_test = _compute_calibration_metrics(
        mu_te - y_test, sig_raw_te, temporal_model.calibration_scale, h_test
    )
    # Zero-anchor baseline (predict dx=dy=0) on exact same test pairs
    zero_err = np.hypot(y_test[:, 0], y_test[:, 1])
    zero_baseline = {
        "overall_1.5_15s": {
            "rmse_m": float(np.sqrt(np.mean(zero_err * zero_err))),
            "mae_m": float(np.mean(zero_err)),
        },
        "h_1.5_3.0s": {
            "rmse_m": float(np.sqrt(np.mean(zero_err[(h_test > 1.5) & (h_test <= 3.0)] ** 2)))
        },
        "h_3.0_6.0s": {
            "rmse_m": float(np.sqrt(np.mean(zero_err[(h_test > 3.0) & (h_test <= 6.0)] ** 2)))
        },
        "h_6.0_15.0s": {
            "rmse_m": float(np.sqrt(np.mean(zero_err[(h_test > 6.0) & (h_test <= 15.0)] ** 2)))
        },
    }
    ov_c = calib_test["overall_1.5_15s"]
    print(
        f"  Held-out test OBSERVED-only (n={ov_c['n']}): "
        f"model RMSE={ov_c['rmse_m']:.2f}m (MAE={ov_c['mae_m']:.2f}m) vs "
        f"zero-anchor RMSE={zero_baseline['overall_1.5_15s']['rmse_m']:.2f}m | "
        f"Pearson r={ov_c['pearson_r_sigma_err']:.3f}, Spearman ρ={ov_c['spearman_rho_sigma_err']:.3f} | "
        f"cov68={ov_c['cov68_raw']:.3f}->{ov_c['cov68_cal']:.3f}, "
        f"cov90={ov_c['cov90_raw']:.3f}->{ov_c['cov90_cal']:.3f}"
    )

    # 5. Fit frozen Metrica G1+G2 k=4 models & 10-role Hungarian template
    print("\nLoading Metrica Games 1–3 and fitting frozen G1+G2 models + role template...")
    m1, ps1, df1 = _prepare_metrica(1)
    m2, ps2, df2 = _prepare_metrica(2)
    m3, _ps3, df3 = _prepare_metrica(3)
    m3_metric = transform_tracking_coordinates(m3, "metric_center", dtype=np.float64)
    train_df = pd.concat([df1, df2], ignore_index=True)
    models = {}
    for v_name, cols in (("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)):
        ev = evaluate_cross_match(
            train_df, df3, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        models[v_name] = (ev.model, list(cols))
    template = fit_role_template(
        [(m1, ps1), (m2, ps2)],
        n_roles=10,
        n_iters=15,
        step=METRICA_STEP,
        require_active=True,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
        random_state=SEED,
    )

    # 6. Testbed A: 3 held-out SkillCorner test matches (native camera exits vs EXTRAPOLATED ref)
    print("\n=== TESTBED A: 3 Held-Out SkillCorner Test Matches ===")
    sc_test_results: list[dict[str, object]] = []
    for mid, tr_det, ex in sc_test_loaded:
        tr_ref = _build_extrapolated_reference(tr_det, ex)
        cv_res = constant_velocity_extrapolation(
            tr_det, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
        )
        tm_res = apply_temporal_model_imputation(
            tr_det,
            temporal_model,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            base_result=cv_res,
        )
        active_ph = _align_phases_mask(tr_det, ex.phases_of_play)
        sub_idx = np.arange(0, tr_det.n_frames, SC_STEP, dtype=np.intp)
        eval_idx = sub_idx[ex.camera_present[sub_idx] & active_ph[sub_idx]]
        eval_idx_by_team = {t.team_id: eval_idx for t in tr_det.teams}

        m_res = _evaluate_suite_on_match(
            f"skillcorner_{mid}", tr_ref, tr_det, cv_res, tm_res, models, template, eval_idx_by_team
        )
        sc_test_results.append(m_res)
        pw = m_res["pointwise_model_vs_ref"]
        print(
            f"  {mid}: overall_n={m_res['n_team_frames_overall']}, "
            f"gt1.5s_n={m_res['n_team_frames_gt_1p5s']}, "
            f"filled_cv={m_res['n_filled_const_vel_cells']}, "
            f"filled_mlp={m_res['n_filled_temporal_model_cells']}, "
            f"vs_EXTRAP RMSE={pw.get('rmse_m', float('nan')):.2f}m "
            f"(r={pw.get('pearson_r_sigma_err', float('nan')):.3f})"
        )
    sc_test_agg = _aggregate_sc_test_matches(sc_test_results)
    _print_suite_table("SkillCorner 3-test mean", sc_test_agg, "gt_1p5s_frames")
    _print_suite_table("SkillCorner 3-test mean", sc_test_agg, "overall")

    # 7. Testbed B: Unseen Metrica G3 EPTS continuous 25 Hz (edge_18m + camera_polygon)
    print("\n=== TESTBED B: Unseen Metrica Game 3 EPTS (25 Hz, Optical Ground Truth) ===")
    sc_polys, sc_bxs = [], []
    for mid, tr_det, ex in sc_test_loaded:
        ok = ex.camera_present & (tr_det.ball_obs_status == ObservationStatus.OBSERVED)
        idx = np.flatnonzero(ok)
        sc_polys.append(ex.camera_polygon[idx].astype(np.float64))
        sc_bxs.append(tr_det.ball_xy[idx, 0].astype(np.float64))
    poly_pool = np.concatenate(sc_polys, axis=0)
    bx_pool = np.concatenate(sc_bxs, axis=0)
    rng_offset = int(np.random.default_rng(SEED).integers(0, len(poly_pool)))

    deg_edge, drop_edge = apply_degradation(
        m3_metric,
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        seed=SEED,
        exclude_inferred_gk=True,
    )
    deg_poly, drop_poly = _apply_contiguous_camera_polygon(
        m3_metric, poly_pool, bx_pool, start_offset=rng_offset
    )
    ref_idx_by_team = {
        t.team_id: np.asarray(
            [m3.frame_index(int(fid)) for fid in df3[df3["team_id"] == t.team_id]["frame_id"]],
            dtype=np.intp,
        )
        for t in m3.teams
    }

    g3_results: dict[str, dict[str, object]] = {}
    for reg_name, deg_tr, drop_pct in (
        ("edge_18m", deg_edge, drop_edge),
        ("camera_polygon", deg_poly, drop_poly),
    ):
        rt = time.perf_counter()
        cv_res = constant_velocity_extrapolation(
            deg_tr, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
        )
        tm_res = apply_temporal_model_imputation(
            deg_tr,
            temporal_model,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            base_result=cv_res,
        )
        res = _evaluate_suite_on_match(
            f"metrica_g3_{reg_name}",
            m3_metric,
            deg_tr,
            cv_res,
            tm_res,
            models,
            template,
            ref_idx_by_team,
        )
        res["full_match_dropout_pct"] = round(drop_pct, 3)
        g3_results[reg_name] = res
        pw = res["pointwise_model_vs_ref"]
        print(
            f"\n  G3 {reg_name} (drop={drop_pct:.2f}%, {time.perf_counter() - rt:.1f}s): "
            f"vs_GT RMSE={pw.get('rmse_m', float('nan')):.2f}m "
            f"(r={pw.get('pearson_r_sigma_err', float('nan')):.3f})"
        )
        _print_suite_table(f"G3 {reg_name}", res, "gt_1p5s_frames")
        _print_suite_table(f"G3 {reg_name}", res, "overall")

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase15_masked_temporal_model",
            "environment": platform.platform(),
            "implementation": "pure_numpy_heteroscedastic_mlp_adam",
            "pytorch_available": False,
            "seed": SEED,
            "min_gap_s": MODEL_MIN_GAP_S,
            "max_gap_s": MODEL_MAX_GAP_S,
            "cv_max_gap_s": CV_MAX_GAP_S,
            "split": {
                "train_ids": train_ids,
                "val_ids": val_ids,
                "test_ids": test_ids,
            },
            "training": {
                "hidden_dim": cfg.hidden_dim,
                "best_epoch": history.best_epoch,
                "epochs_run": len(history.val_nll),
                "train_nll_history": list(history.train_nll),
                "val_nll_history": list(history.val_nll),
                "val_rmse_history_m": list(history.val_rmse_m),
                "calibration_scale": history.calibration_scale,
                "n_train_samples_augmented": history.n_train_samples,
                "n_val_samples": history.n_val_samples,
            },
            "runtime_s": round(runtime_s, 2),
        },
        "observed_only_test_calibration": {
            "zero_anchor_baseline": zero_baseline,
            "temporal_model_buckets": calib_test,
        },
        "skillcorner_heldout_test": {
            "per_match": sc_test_results,
            "mean_across_3_test_matches": sc_test_agg,
        },
        "metrica_g3_zero_shot_replay": g3_results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
