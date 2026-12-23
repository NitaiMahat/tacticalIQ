"""Phase 9: Evaluate transparent missing-position imputation baselines (G1+G2 -> G3 EPTS).

Compares four treatments on full continuous 25 Hz Metrica Game 3 under three
degradation regimes (seed=42):
  1. unimputed (`detected_only`, leaving dropped slots NaN)
  2. temporal_linear_interpolation (internal same-period gaps <= 2.0 s)
  3. constant_velocity_extrapolation (forward same-period gaps <= 1.5 s)
  4. role_template_fallback (frozen G1+G2 10-role Hungarian offsets around c_obs)

Degradation regimes:
  - `rand_20`: i.i.d. 20% random outfield dropout (short ~0.05 s optical-flicker gaps)
  - `edge_18m`: deterministic |y| > 18 m touchline dropout (real multi-second excursions)
  - `camera_polygon`: contiguous real 10 Hz SkillCorner broadcast trapezoid sequence
    (1996435/2015213/2017461 pooled, stepped at 2.5 G3 frames = 10 Hz -> 25 Hz) anchored
    on G3 ball_x (falls back to observed outfield centroid x when ball is missing).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
    constant_velocity_extrapolation,
    role_template_fallback,
    temporal_linear_interpolation,
)
from tactiq.loading import load_metrica_epts_match, load_metrica_match, load_skillcorner_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.roles import assign_roles, fit_role_template
from tactiq.tracking import ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
SC_MATCH_IDS = ("1996435", "2015213", "2017461")
OUTPUT_JSON = ROOT / "reports/phase9_imputation_eval.json"

SEED = 42
K_CLUSTERS = 4
STEP = 25
MIN_PLAYERS_EVAL = 3
LINEAR_MAX_GAP_S = 2.0
CV_MAX_GAP_S = 1.5
CV_VEL_BASE_GAP_S = 0.5
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")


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
    df = build_match_team_state_features(match, shapes, kin, flags, ps, step=STEP)
    return match, ps, df


def _load_sc_contiguous_polygons() -> tuple[np.ndarray, np.ndarray]:
    """Build contiguous 10 Hz pool of camera-present, ball-observed SkillCorner trapezoids."""
    polys: list[np.ndarray] = []
    bxs: list[np.ndarray] = []
    for mid in SC_MATCH_IDS:
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        ok = ex.camera_present & (tr.ball_obs_status == ObservationStatus.OBSERVED)
        idx = np.flatnonzero(ok)
        polys.append(ex.camera_polygon[idx].astype(np.float64))
        bxs.append(tr.ball_xy[idx, 0].astype(np.float64))
    return np.concatenate(polys, axis=0), np.concatenate(bxs, axis=0)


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
    """Mask full 25 Hz match with contiguous 10 Hz SkillCorner trapezoids (2.5-frame step)."""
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
        if ball_obs[t]:
            anchor_x = float(ball_xy[t, 0])
        else:
            anchor_x = float(np.mean(p_xy[t, elig_t, 0]))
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


def _extract_1hz_features(
    tracking: TrackingData,
    ref_idx_by_team: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, np.ndarray]:
    kin = compute_kinematics(tracking)
    parts: list[pd.DataFrame] = []
    n_obs_parts: list[np.ndarray] = []
    for team in tracking.teams:
        idx = ref_idx_by_team[team.team_id]
        shape = compute_team_shape(
            tracking, team.team_id, exclude_inferred_gk=True, min_players=MIN_PLAYERS_EVAL
        )
        feats = build_team_state_features(
            tracking,
            shape,
            kin,
            quality_flags=None,
            play_state=None,
            team_id=team.team_id,
            orient_attack_direction=True,
            exclude_implausible_player_speed=False,
            fixed_frame_indices=idx,
        )
        parts.append(feats.table)
        n_obs_parts.append(shape.n_observed[idx].astype(np.float64))
    return pd.concat(parts, ignore_index=True), np.concatenate(n_obs_parts)


def _eval_roles(
    ref_metric: TrackingData,
    cand_metric: TrackingData,
    template,
    ref_idx_by_team: dict[str, np.ndarray],
) -> dict[str, float]:
    dcs: list[np.ndarray] = []
    dc_wys: list[np.ndarray] = []
    n_cmp = 0
    n_flips = 0
    for team in ref_metric.teams:
        idx = ref_idx_by_team[team.team_id]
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
        dc = c_res.centroid[ok] - r_res.centroid[ok]
        dcs.append(dc)
        sign = np.ones(len(idx), dtype=np.float64)
        for p in np.unique(ref_metric.periods[idx]):
            if team.attacking_direction(int(p)).direction == "-x":
                sign[ref_metric.periods[idx] == p] = -1.0
        dc_wys.append(dc[:, 1] * sign[ok])
        r_role = r_res.slot_to_role[ok]
        c_role = c_res.slot_to_role[ok]
        both = (r_role >= 0) & (c_role >= 0)
        n_cmp += int(both.sum())
        n_flips += int((r_role[both] != c_role[both]).sum())
    all_dc = np.concatenate(dcs, axis=0)
    all_wy = np.concatenate(dc_wys, axis=0)
    norms = np.hypot(all_dc[:, 0], all_dc[:, 1])
    return {
        "dy_world_bias_m": float(np.mean(all_wy)),
        "dc_norm_mean_m": float(np.mean(norms)),
        "dc_norm_p95_m": float(np.percentile(norms, 95)),
        "role_flip_rate_pct": (n_flips / n_cmp * 100.0) if n_cmp > 0 else 0.0,
    }


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS)...")
    m1, ps1, df1 = _prepare_metrica(1)
    m2, ps2, df2 = _prepare_metrica(2)
    m3, _ps3, df3 = _prepare_metrica(3)
    m3_metric = transform_tracking_coordinates(m3, "metric_center", dtype=np.float64)

    print("Loading contiguous SkillCorner camera-polygon sequence...")
    sc_polys, sc_ball_x = _load_sc_contiguous_polygons()

    # Frozen G1+G2 models (k=4, seed=42) & 10-role Hungarian template
    train_df = pd.concat([df1, df2], ignore_index=True)
    variants: list[tuple[str, tuple[str, ...]]] = [
        ("full_raw", FEATURE_COLUMNS),
        ("shape_only", SHAPE_ONLY_COLUMNS),
    ]
    models = {}
    for v_name, cols in variants:
        ev = evaluate_cross_match(
            train_df, df3, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        models[v_name] = (ev.model, list(cols))

    template = fit_role_template(
        [(m1, ps1), (m2, ps2)],
        n_roles=10,
        n_iters=15,
        step=STEP,
        require_active=True,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
        random_state=SEED,
    )

    ref_idx_by_team = {
        t.team_id: np.asarray(
            [m3.frame_index(int(fid)) for fid in df3[df3["team_id"] == t.team_id]["frame_id"]],
            dtype=np.intp,
        )
        for t in m3.teams
    }
    ref_table, _ = _extract_1hz_features(m3_metric, ref_idx_by_team)
    ref_preds = {v_name: model.predict(ref_table)[:2] for v_name, (model, _) in models.items()}
    ref_obs_outfield = (m3_metric.player_obs_status == ObservationStatus.OBSERVED) & _outfield_mask(
        m3_metric
    )

    # Three full-match 25 Hz degradation conditions
    rng_offset = int(np.random.default_rng(SEED).integers(0, len(sc_polys)))
    deg_rand, drop_rand = apply_degradation(
        m3_metric,
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        seed=SEED,
        exclude_inferred_gk=True,
    )
    deg_edge, drop_edge = apply_degradation(
        m3_metric,
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        seed=SEED,
        exclude_inferred_gk=True,
    )
    deg_poly, drop_poly = _apply_contiguous_camera_polygon(
        m3_metric, sc_polys, sc_ball_x, start_offset=rng_offset
    )

    regimes = [
        ("rand_20", deg_rand, drop_rand),
        ("edge_18m", deg_edge, drop_edge),
        ("camera_polygon", deg_poly, drop_poly),
    ]

    all_results: dict[str, dict[str, object]] = {}
    for reg_name, deg_tr, drop_pct in regimes:
        print(f"\n=== REGIME: {reg_name} (full-match drop={drop_pct:.2f}%) ===")
        # Build all 4 treatments (raw_missing_count kept for provenance comparison)
        raw_table_tmp, raw_n_obs = _extract_1hz_features(deg_tr, ref_idx_by_team)
        raw_missing_count = np.maximum(0.0, 10.0 - raw_n_obs)

        # Count dropped player-frames strictly on 1 Hz evaluated frames
        eval_union = np.unique(np.concatenate(list(ref_idx_by_team.values())))
        dropped_at_eval = ref_obs_outfield[eval_union] & (
            deg_tr.player_obs_status[eval_union] != ObservationStatus.OBSERVED
        )
        n_dropped_eval = int(dropped_at_eval.sum())

        imp_lin = temporal_linear_interpolation(deg_tr, max_gap_s=LINEAR_MAX_GAP_S)
        imp_cv = constant_velocity_extrapolation(
            deg_tr, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
        )
        # Oracle-eligibility mask = slots truly observed in unmasked G3 (documents upper bound)
        imp_rt = role_template_fallback(
            deg_tr,
            template,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
            eligible_slot_mask=ref_obs_outfield,
        )

        treatments = [
            ("unimputed", deg_tr, 0),
            (
                "linear_interp",
                imp_lin.to_tracking_data(deg_tr),
                int((imp_lin.player_estimate_source[eval_union] > 0)[dropped_at_eval].sum()),
            ),
            (
                "const_vel",
                imp_cv.to_tracking_data(deg_tr),
                int((imp_cv.player_estimate_source[eval_union] > 0)[dropped_at_eval].sum()),
            ),
            (
                "role_template",
                imp_rt.to_tracking_data(deg_tr),
                int((imp_rt.player_estimate_source[eval_union] > 0)[dropped_at_eval].sum()),
            ),
        ]

        reg_out: dict[str, object] = {
            "full_match_dropout_pct": round(drop_pct, 3),
            "n_dropped_eval_player_frames": n_dropped_eval,
            "methods": {},
        }
        hdr = (
            f"  {'method':<14} {'fill%':>6} {'v':<5} {'KM_ARI':>6} {'GM_ARI':>6} "
            f"{'dM_min':>6} {'AUC_p':>6} {'AUC_r':>6} {'||dc||':>6} {'p95':>6} {'dy_w':>6} {'flip%':>6}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        for m_name, cand_tr, n_filled in treatments:
            cand_table, cand_n_obs = (
                (raw_table_tmp, raw_n_obs)
                if m_name == "unimputed"
                else _extract_1hz_features(cand_tr, ref_idx_by_team)
            )
            post_missing = np.maximum(0.0, 10.0 - cand_n_obs)
            role_stats = _eval_roles(m3_metric, cand_tr, template, ref_idx_by_team)
            fill_pct = (n_filled / n_dropped_eval * 100.0) if n_dropped_eval > 0 else 0.0

            m_out: dict[str, object] = {
                "filled_eval_pct": round(fill_pct, 2),
                "roles": role_stats,
                "clustering": {},
            }
            for v_name, (model, fcols) in models.items():
                r_mat = ref_table.loc[:, fcols].to_numpy(dtype=np.float64)
                c_mat = cand_table.loc[:, fcols].to_numpy(dtype=np.float64)
                valid = np.isfinite(r_mat).all(axis=1) & np.isfinite(c_mat).all(axis=1)
                c_valid = cand_table.loc[valid].reset_index(drop=True)
                c_km, c_gm, _ = model.predict(c_valid)
                r_km, r_gm = ref_preds[v_name]
                is_err = (c_gm != r_gm[valid]).astype(np.int8)
                dm = min_mahalanobis_distances(model, c_valid)
                km_ari = float(adjusted_rand_score(r_km[valid], c_km))
                gm_ari = float(adjusted_rand_score(r_gm[valid], c_gm))
                auc_post = _safe_auroc(is_err, post_missing[valid])
                auc_raw = _safe_auroc(is_err, raw_missing_count[valid])
                dm_mean = float(np.mean(dm))

                m_out["clustering"][v_name] = {  # type: ignore[index]
                    "n_eval": int(valid.sum()),
                    "kmeans_ari": km_ari,
                    "gmm_ari": gm_ari,
                    "deg_mean_min_mahalanobis": dm_mean,
                    "auroc_missing_post_impute": auc_post,
                    "auroc_missing_raw_provenance": auc_raw,
                }
                vshort = "full" if v_name == "full_raw" else "shap"
                ap_s = f"{auc_post:.3f}" if auc_post is not None else "  n/a"
                ar_s = f"{auc_raw:.3f}" if auc_raw is not None else "  n/a"
                print(
                    f"  {m_name:<14} {fill_pct:6.1f} {vshort:<5} {km_ari:6.3f} {gm_ari:6.3f} "
                    f"{dm_mean:6.2f} {ap_s:>6} {ar_s:>6} "
                    f"{role_stats['dc_norm_mean_m']:6.2f} {role_stats['dc_norm_p95_m']:6.2f} "
                    f"{role_stats['dy_world_bias_m']:+6.2f} {role_stats['role_flip_rate_pct']:6.2f}"
                )
            reg_out["methods"][m_name] = m_out  # type: ignore[index]
        all_results[reg_name] = reg_out

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase9_imputation_baselines_g12_to_g3",
            "environment": platform.platform(),
            "seed": SEED,
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "linear_max_gap_s": LINEAR_MAX_GAP_S,
            "cv_max_gap_s": CV_MAX_GAP_S,
            "cv_vel_baseline_gap_s": CV_VEL_BASE_GAP_S,
            "role_template_eligibility": "oracle_ref_obs_outfield (upper bound)",
            "camera_polygon_mode": "contiguous_10hz_pooled_2.5_frame_step",
            "runtime_s": round(runtime_s, 2),
        },
        "results": all_results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
