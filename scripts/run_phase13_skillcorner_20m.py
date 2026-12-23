"""Phase 13: Scale SkillCorner Open Data evaluation from n=3 to all verified matches (target n=20).

Computes match-level distributions (mean, std, and 95% Student-t CI across matches) for:
  1. Perspective-trapezoid geometry, camera-cut trap %, and near- vs far-side asymmetry.
  2. Native camera-exit missingness, length/width bias, and centroid shift across 16 TIP/OTIP phases.
  3. Zero-shot macro transfer from frozen Metrica G1+G2 k=4 models (TIP vs OTIP purity, NMI, ARI).
  4. Bounded const_vel (max_gap_s=1.5 s) recovery & uncertainty monitoring vs EXTRAPOLATED ref.

Preserves strict DEC-008 separation: never mutates raw data or overwrites Phase 2-12 outputs.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.imputation import constant_velocity_extrapolation
from tactiq.loading import load_metrica_match, load_skillcorner_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.metrics.kinematics import EntityKinematics, MatchKinematics
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import EstimateSource, ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
OUTPUT_JSON = ROOT / "reports/phase13_skillcorner_20m.json"

SEED = 42
K_CLUSTERS = 4
METRICA_STEP = 25
SC_STEP = 10  # 1 Hz at 10 Hz
MIN_PLAYERS_EVAL = 3
CV_MAX_GAP_S = 1.5
CV_VEL_BASE_GAP_S = 0.5
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")


def _prepare_metrica(game_num: int) -> pd.DataFrame:
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    match = load_metrica_match(gdir, match_id=f"metrica_game_{game_num}", verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    return build_match_team_state_features(match, shapes, kin, flags, ps, step=METRICA_STEP)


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


def _align_phases(
    tracking: TrackingData, phases_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n = tracking.n_frames
    fids = tracking.frame_ids
    periods = tracking.periods
    labels: dict[str, np.ndarray] = {
        t.team_id: np.full(n, "", dtype=object) for t in tracking.teams
    }
    poss: dict[str, np.ndarray] = {t.team_id: np.full(n, "", dtype=object) for t in tracking.teams}
    raw_to_tid = {t.raw_label: t.team_id for t in tracking.teams}
    tids = [t.team_id for t in tracking.teams]
    for row in phases_df.itertuples(index=False):
        pnum = int(row.period)
        tip_tid = raw_to_tid.get(str(int(row.team_in_possession_id)))
        if tip_tid is None:
            continue
        otip_tid = tids[1] if tids[0] == tip_tid else tids[0]
        lo = int(np.searchsorted(fids, int(row.frame_start), side="left"))
        hi = int(np.searchsorted(fids, int(row.frame_end), side="left"))
        if hi <= lo:
            continue
        pmask = periods[lo:hi] == pnum
        if not np.any(pmask):
            continue
        idx = np.arange(lo, hi)[pmask]
        labels[tip_tid][idx] = str(row.team_in_possession_phase_type)
        poss[tip_tid][idx] = "TIP"
        labels[otip_tid][idx] = str(row.team_out_of_possession_phase_type)
        poss[otip_tid][idx] = "OTIP"
    return labels, poss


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
    eval_idx_by_team: dict[str, np.ndarray],
    union_idx: np.ndarray,
    idx_in_union: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute kinematics on full 10 Hz timeline, ConvexHull shape on 1 Hz subset (~10x faster)."""
    kin_full = compute_kinematics(tracking)
    tr_sub = _slice_eval_tracking(tracking, union_idx)
    kin_sub = _slice_kin(kin_full, union_idx)
    parts: list[pd.DataFrame] = []
    centroids: dict[str, np.ndarray] = {}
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
        centroids[team.team_id] = shape.centroid[u_idx]
        n_obs[team.team_id] = shape.n_observed[u_idx].astype(np.float64)
    return pd.concat(parts, ignore_index=True), centroids, n_obs


def _cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    ct = pd.crosstab(y_pred, y_true)
    return float(ct.max(axis=1).sum() / len(y_true))


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def _summarize_ci(vals: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = len(fin)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "ci95_half": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = float(np.mean(fin))
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": 0.0,
            "ci95_half": 0.0,
            "ci95_low": mean,
            "ci95_high": mean,
        }
    std = float(np.std(fin, ddof=1))
    half = float(student_t.ppf(0.975, df=n - 1) * std / np.sqrt(n))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_half": half,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def _evaluate_match(mid: str, models: dict[str, tuple[object, list[str]]]) -> dict[str, object]:
    mdir = SC_ROOT / f"match_{mid}"
    tr_det, extras = load_skillcorner_match(
        mdir, mode="detected_only", verify_checksums=True, include_companion_events=True
    )
    if extras.phases_of_play is None or len(extras.phases_of_play) == 0:
        raise ValueError(f"Missing or empty phases_of_play.csv for {mid}")

    tr_ref = _build_extrapolated_reference(tr_det, extras)
    imp_cv = constant_velocity_extrapolation(
        tr_det, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
    )
    tr_cv = imp_cv.to_tracking_data(tr_det)

    # --- 1. Camera-geometry & near/far asymmetry over populated in-period frames ---
    obs_det = tr_det.player_obs_status == ObservationStatus.OBSERVED
    ext_flag = extras.player_estimate_source == EstimateSource.EXTRAPOLATED
    pop_mask = np.any(obs_det | ext_flag, axis=1)
    cam_on = extras.camera_present & pop_mask
    cam_cut = (~extras.camera_present) & pop_mask
    n_pop = int(pop_mask.sum())
    cam_cut_pct = float(cam_cut.sum() / n_pop * 100.0) if n_pop > 0 else float("nan")

    # Trapezoid widths [TL, BL, BR, TR]
    poly = extras.camera_polygon[cam_on].astype(np.float64)
    w_top = float(np.mean(poly[:, 3, 0] - poly[:, 0, 0]))
    w_bot = float(np.mean(poly[:, 2, 0] - poly[:, 1, 0]))

    # Outfield near (y<0) vs far (y>=0) extrapolation rate on camera-present frames
    outfield = np.array([p.role_hint != "goalkeeper" for p in tr_det.players], dtype=bool)
    ref_xy_cam = tr_ref.player_xy[cam_on][:, outfield, :]
    ref_obs_cam = tr_ref.player_obs_status[cam_on][:, outfield] == ObservationStatus.OBSERVED
    ext_cam = ext_flag[cam_on][:, outfield] & ref_obs_cam
    y_cam = ref_xy_cam[..., 1]
    near_m = ref_obs_cam & (y_cam < 0.0)
    far_m = ref_obs_cam & (y_cam >= 0.0)
    near_ext_pct = float(ext_cam[near_m].sum() / near_m.sum() * 100.0)
    far_ext_pct = float(ext_cam[far_m].sum() / far_m.sum() * 100.0)
    cam_present_ext_pct = float(ext_cam.sum() / ref_obs_cam.sum() * 100.0)
    cut_obs_out = tr_ref.player_obs_status[cam_cut][:, outfield] == ObservationStatus.OBSERVED
    cut_ext_pct = (
        float((ext_flag[cam_cut][:, outfield] & cut_obs_out).sum() / cut_obs_out.sum() * 100.0)
        if cut_obs_out.any()
        else float("nan")
    )

    # --- 2. Align phases & evaluate 1 Hz camera-present frames ---
    labels_map, poss_map = _align_phases(tr_det, extras.phases_of_play)
    sub_idx = np.arange(0, tr_det.n_frames, SC_STEP, dtype=np.intp)
    cam_sub = sub_idx[extras.camera_present[sub_idx]]
    eval_idx_by_team: dict[str, np.ndarray] = {}
    phase_parts: list[np.ndarray] = []
    poss_parts: list[np.ndarray] = []
    fill_num = 0
    fill_den = 0
    for team in tr_det.teams:
        idx = cam_sub[labels_map[team.team_id][cam_sub] != ""]
        eval_idx_by_team[team.team_id] = idx
        phase_parts.append(labels_map[team.team_id][idx])
        poss_parts.append(poss_map[team.team_id][idx])
        out_slots = np.asarray(
            [
                s
                for s in tr_det.team_slot_indices(team.team_id)
                if tr_det.players[s].role_hint != "goalkeeper"
            ],
            dtype=np.intp,
        )
        miss_det = (
            tr_ref.player_obs_status[idx[:, None], out_slots[None, :]] == ObservationStatus.OBSERVED
        ) & (
            tr_det.player_obs_status[idx[:, None], out_slots[None, :]] != ObservationStatus.OBSERVED
        )
        filled_cv = (
            imp_cv.player_estimate_source[idx[:, None], out_slots[None, :]]
            == EstimateSource.EXTRAPOLATED
        ) & miss_det
        fill_den += int(miss_det.sum())
        fill_num += int(filled_cv.sum())

    union_idx = np.unique(np.concatenate(list(eval_idx_by_team.values())))
    u_map = {int(orig): i for i, orig in enumerate(union_idx)}
    idx_in_union = {
        tid: np.asarray([u_map[int(i)] for i in idxs], dtype=np.intp)
        for tid, idxs in eval_idx_by_team.items()
    }

    ref_df, ref_c_map, ref_n_map = _extract_fast(tr_ref, eval_idx_by_team, union_idx, idx_in_union)
    det_df, det_c_map, det_n_map = _extract_fast(tr_det, eval_idx_by_team, union_idx, idx_in_union)
    cv_df, cv_c_map, cv_n_map = _extract_fast(tr_cv, eval_idx_by_team, union_idx, idx_in_union)

    ref_c = np.concatenate([ref_c_map[t.team_id] for t in tr_det.teams], axis=0)
    det_c = np.concatenate([det_c_map[t.team_id] for t in tr_det.teams], axis=0)
    cv_c = np.concatenate([cv_c_map[t.team_id] for t in tr_det.teams], axis=0)
    ref_n = np.concatenate([ref_n_map[t.team_id] for t in tr_det.teams])
    det_n = np.concatenate([det_n_map[t.team_id] for t in tr_det.teams])
    cv_n = np.concatenate([cv_n_map[t.team_id] for t in tr_det.teams])
    phases = np.concatenate(phase_parts)
    poss = np.concatenate(poss_parts)

    # --- 3. Per-phase missingness & bias for this match ---
    raw_miss_pct = np.maximum(0.0, (ref_n - det_n) / np.maximum(ref_n, 1.0) * 100.0)
    per_phase: dict[str, dict[str, float]] = {}
    unique_pairs = {(str(po), str(ph)) for po, ph in zip(poss, phases, strict=True)}
    for po_lbl, ph_lbl in unique_pairs:
        m_p = (poss == po_lbl) & (phases == ph_lbl)
        cov_ok = (
            m_p
            & np.isfinite(det_df["width_trimmed"].to_numpy())
            & np.isfinite(ref_df["width_trimmed"].to_numpy())
            & np.all(np.isfinite(det_c), axis=1)
            & np.all(np.isfinite(ref_c), axis=1)
        )
        key = f"{po_lbl}__{ph_lbl}"
        if cov_ok.any():
            dw = float(
                np.mean(
                    det_df["width_trimmed"].to_numpy()[cov_ok]
                    - ref_df["width_trimmed"].to_numpy()[cov_ok]
                )
            )
            dl = float(
                np.mean(
                    det_df["length_trimmed"].to_numpy()[cov_ok]
                    - ref_df["length_trimmed"].to_numpy()[cov_ok]
                )
            )
            dc_n = np.hypot(
                det_c[cov_ok, 0] - ref_c[cov_ok, 0], det_c[cov_ok, 1] - ref_c[cov_ok, 1]
            )
            dc_mean = float(np.mean(dc_n))
            dc_p95 = float(np.percentile(dc_n, 95))
        else:
            dw = dl = dc_mean = dc_p95 = float("nan")
        per_phase[key] = {
            "n": float(m_p.sum()),
            "missing_pct": float(np.mean(raw_miss_pct[m_p])),
            "width_bias_m": dw,
            "length_bias_m": dl,
            "dc_norm_mean_m": dc_mean,
            "dc_norm_p95_m": dc_p95,
        }

    # --- 4. Zero-shot macro transfer + const_vel recovery ---
    raw_miss_cnt = np.maximum(0.0, ref_n - det_n)
    cv_miss_cnt = np.maximum(0.0, ref_n - cv_n)
    fill_pct = (fill_num / fill_den * 100.0) if fill_den > 0 else 0.0

    det_ok_c = np.all(np.isfinite(det_c), axis=1) & np.all(np.isfinite(ref_c), axis=1)
    cv_ok_c = np.all(np.isfinite(cv_c), axis=1) & np.all(np.isfinite(ref_c), axis=1)
    dc_det = float(
        np.mean(
            np.hypot(
                det_c[det_ok_c, 0] - ref_c[det_ok_c, 0], det_c[det_ok_c, 1] - ref_c[det_ok_c, 1]
            )
        )
    )
    dc_cv = float(
        np.mean(
            np.hypot(cv_c[cv_ok_c, 0] - ref_c[cv_ok_c, 0], cv_c[cv_ok_c, 1] - ref_c[cv_ok_c, 1])
        )
    )

    variant_stats: dict[str, dict[str, float | None]] = {}
    for v_name, (model, fcols) in models.items():
        rmat = ref_df.loc[:, fcols].to_numpy(dtype=np.float64)
        ref_fin = np.isfinite(rmat).all(axis=1)
        r_val_all = ref_df.loc[ref_fin].reset_index(drop=True)
        km_r_all, gm_r_all, _ = model.predict(r_val_all)
        ph_r = phases[ref_fin]
        po_r = poss[ref_fin]
        tip_m = po_r == "TIP"
        otip_m = po_r == "OTIP"

        # Alignment on EXTRAPOLATED ref
        stats_v: dict[str, float | None] = {
            "km_tip_vs_otip_purity": _cluster_purity(po_r, km_r_all),
            "gm_tip_vs_otip_purity": _cluster_purity(po_r, gm_r_all),
            "km_tip_vs_otip_nmi": float(normalized_mutual_info_score(po_r, km_r_all)),
            "km_tip_8_nmi": float(normalized_mutual_info_score(ph_r[tip_m], km_r_all[tip_m])),
            "km_tip_8_ari": float(adjusted_rand_score(ph_r[tip_m], km_r_all[tip_m])),
            "km_otip_8_nmi": float(normalized_mutual_info_score(ph_r[otip_m], km_r_all[otip_m])),
            "km_otip_8_ari": float(adjusted_rand_score(ph_r[otip_m], km_r_all[otip_m])),
        }

        for m_name, cdf, m_cnt in (
            ("det", det_df, raw_miss_cnt),
            ("cv", cv_df, cv_miss_cnt),
        ):
            cmat = cdf.loc[:, fcols].to_numpy(dtype=np.float64)
            valid = ref_fin & np.isfinite(cmat).all(axis=1)
            r_v = ref_df.loc[valid].reset_index(drop=True)
            c_v = cdf.loc[valid].reset_index(drop=True)
            rk, rg, _ = model.predict(r_v)
            ck, cg, _ = model.predict(c_v)
            is_err = (cg != rg).astype(np.int8)
            dm = min_mahalanobis_distances(model, c_v)
            stats_v[f"{m_name}_cov_pct"] = float(valid.sum() / ref_fin.sum() * 100.0)
            stats_v[f"{m_name}_km_ari"] = float(adjusted_rand_score(rk, ck))
            stats_v[f"{m_name}_gm_ari"] = float(adjusted_rand_score(rg, cg))
            stats_v[f"{m_name}_dm_min"] = float(np.mean(dm))
            stats_v[f"{m_name}_auc_post"] = _safe_auroc(is_err, m_cnt[valid])
            stats_v[f"{m_name}_auc_raw"] = _safe_auroc(is_err, raw_miss_cnt[valid])
            stats_v[f"{m_name}_auc_dm"] = _safe_auroc(is_err, dm)

        stats_v["delta_km_ari"] = float(stats_v["cv_km_ari"]) - float(stats_v["det_km_ari"])  # type: ignore[arg-type]
        stats_v["delta_gm_ari"] = float(stats_v["cv_gm_ari"]) - float(stats_v["det_gm_ari"])  # type: ignore[arg-type]
        variant_stats[v_name] = stats_v

    return {
        "match_id": mid,
        "pitch_dims_m": [
            tr_det.coordinate_spec.pitch_length_m,
            tr_det.coordinate_spec.pitch_width_m,
        ],
        "n_team_frames": len(ref_df),
        "geometry": {
            "cam_cut_trap_pct": cam_cut_pct,
            "cut_extrap_pct": cut_ext_pct,
            "cam_present_extrap_pct": cam_present_ext_pct,
            "cam_top_width_m": w_top,
            "cam_bot_width_m": w_bot,
            "near_y_lt_0_extrap_pct": near_ext_pct,
            "far_y_ge_0_extrap_pct": far_ext_pct,
            "near_minus_far_pp": near_ext_pct - far_ext_pct,
        },
        "const_vel_fill_pct": fill_pct,
        "dc_det_mean_m": dc_det,
        "dc_cv_mean_m": dc_cv,
        "delta_dc_mean_m": dc_cv - dc_det,
        "variants": variant_stats,
        "per_phase": per_phase,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1–2 and fitting frozen G1+G2 k=4 models...")
    df_m1 = _prepare_metrica(1)
    df_m2 = _prepare_metrica(2)
    train_df = pd.concat([df_m1, df_m2], ignore_index=True)
    models = {}
    for v_name, cols in (("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)):
        ev = evaluate_cross_match(
            train_df, df_m1, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        models[v_name] = (ev.model, list(cols))

    match_dirs = sorted(p for p in SC_ROOT.glob("match_*") if p.is_dir())
    print(
        f"\nEvaluating {len(match_dirs)} downloaded SkillCorner matches (1 Hz, camera_present=True)..."
    )
    per_match: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for i, mdir in enumerate(match_dirs, 1):
        mid = mdir.name.removeprefix("match_")
        mt0 = time.perf_counter()
        try:
            res = _evaluate_match(mid, models)
            per_match.append(res)
            g = res["geometry"]
            fr = res["variants"]["full_raw"]
            print(
                f"  [{i:2d}/{len(match_dirs)}] {mid} "
                f"({res['pitch_dims_m'][0]:.0f}x{res['pitch_dims_m'][1]:.0f}m, "
                f"n={res['n_team_frames']:,}) | cut={g['cam_cut_trap_pct']:.1f}% "
                f"near-far={g['near_minus_far_pp']:+.1f}pp | "
                f"KM ARI {fr['det_km_ari']:.3f}->{fr['cv_km_ari']:.3f} "
                f"({fr['delta_km_ari']:+.3f}) | {time.perf_counter() - mt0:.1f}s"
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            skipped.append({"match_id": mid, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"  [{i:2d}/{len(match_dirs)}] SKIPPED {mid}: {type(exc).__name__}: {exc}")

    n_ok = len(per_match)
    if n_ok == 0:
        raise SystemExit("No SkillCorner matches succeeded!")

    # --- Aggregate match-level CIs ---
    geom_keys = (
        "cam_cut_trap_pct",
        "cut_extrap_pct",
        "cam_present_extrap_pct",
        "cam_top_width_m",
        "cam_bot_width_m",
        "near_y_lt_0_extrap_pct",
        "far_y_ge_0_extrap_pct",
        "near_minus_far_pp",
    )
    geom_ci = {k: _summarize_ci([float(m["geometry"][k]) for m in per_match]) for k in geom_keys}
    geom_ci["n_matches_near_gt_far"] = sum(
        1 for m in per_match if float(m["geometry"]["near_minus_far_pp"]) > 0
    )

    # Phase-level match CIs across all 16 TIP/OTIP phases
    all_phase_keys = sorted({pk for m in per_match for pk in m["per_phase"]})
    phase_ci = []
    for pk in all_phase_keys:
        po_lbl, ph_lbl = pk.split("__", 1)
        rows = [m["per_phase"][pk] for m in per_match if pk in m["per_phase"]]
        phase_ci.append(
            {
                "poss": po_lbl,
                "phase": ph_lbl,
                "n_matches": len(rows),
                "total_team_frames": int(sum(r["n"] for r in rows)),
                "missing_pct": _summarize_ci([r["missing_pct"] for r in rows]),
                "width_bias_m": _summarize_ci([r["width_bias_m"] for r in rows]),
                "length_bias_m": _summarize_ci([r["length_bias_m"] for r in rows]),
                "dc_norm_mean_m": _summarize_ci([r["dc_norm_mean_m"] for r in rows]),
                "dc_norm_p95_m": _summarize_ci([r["dc_norm_p95_m"] for r in rows]),
            }
        )
    phase_ci.sort(key=lambda r: float(r["missing_pct"]["mean"] or 0.0), reverse=True)

    # Per-match TIP__transition / OTIP__low_block ratio
    ratios = []
    for m in per_match:
        pp = m["per_phase"]
        if (
            "TIP__transition" in pp
            and "OTIP__low_block" in pp
            and pp["OTIP__low_block"]["missing_pct"] > 0
        ):
            ratios.append(
                pp["TIP__transition"]["missing_pct"] / pp["OTIP__low_block"]["missing_pct"]
            )
    trans_vs_low_ratio_ci = _summarize_ci(ratios)

    # Variant-level recovery & transfer CIs
    v_keys = (
        "km_tip_vs_otip_purity",
        "gm_tip_vs_otip_purity",
        "km_tip_vs_otip_nmi",
        "km_tip_8_nmi",
        "km_tip_8_ari",
        "km_otip_8_nmi",
        "km_otip_8_ari",
        "det_cov_pct",
        "det_km_ari",
        "det_gm_ari",
        "det_dm_min",
        "det_auc_post",
        "det_auc_raw",
        "det_auc_dm",
        "cv_cov_pct",
        "cv_km_ari",
        "cv_gm_ari",
        "cv_dm_min",
        "cv_auc_post",
        "cv_auc_raw",
        "cv_auc_dm",
        "delta_km_ari",
        "delta_gm_ari",
    )
    variants_ci = {}
    for v_name in ("full_raw", "shape_only"):
        vc = {
            k: _summarize_ci(
                [
                    float(m["variants"][v_name][k])
                    for m in per_match
                    if m["variants"][v_name][k] is not None
                ]
            )
            for k in v_keys
        }
        vc["n_matches_km_improved"] = sum(
            1 for m in per_match if float(m["variants"][v_name]["delta_km_ari"]) > 0
        )
        vc["n_matches_gm_improved"] = sum(
            1 for m in per_match if float(m["variants"][v_name]["delta_gm_ari"]) > 0
        )
        variants_ci[v_name] = vc

    dc_ci = {
        "const_vel_fill_pct": _summarize_ci([float(m["const_vel_fill_pct"]) for m in per_match]),
        "dc_det_mean_m": _summarize_ci([float(m["dc_det_mean_m"]) for m in per_match]),
        "dc_cv_mean_m": _summarize_ci([float(m["dc_cv_mean_m"]) for m in per_match]),
        "delta_dc_mean_m": _summarize_ci([float(m["delta_dc_mean_m"]) for m in per_match]),
    }

    # Pitch-dimension summary
    pitch_counts: dict[str, int] = {}
    for m in per_match:
        pk = f"{m['pitch_dims_m'][0]:.0f}x{m['pitch_dims_m'][1]:.0f}"
        pitch_counts[pk] = pitch_counts.get(pk, 0) + 1

    print(f"\n=== PHASE 13 MATCH-LEVEL SUMMARY (n = {n_ok} verified SkillCorner matches) ===")
    print(f"  Pitch dimensions: {pitch_counts}")
    print(
        f"  Camera-cut trap: {geom_ci['cam_cut_trap_pct']['mean']:.2f}% ± {geom_ci['cam_cut_trap_pct']['ci95_half']:.2f}% "
        f"(trapezoid top={geom_ci['cam_top_width_m']['mean']:.1f}m, bot={geom_ci['cam_bot_width_m']['mean']:.1f}m)"
    )
    print(
        f"  Near vs far extrap: near={geom_ci['near_y_lt_0_extrap_pct']['mean']:.2f}%, "
        f"far={geom_ci['far_y_ge_0_extrap_pct']['mean']:.2f}%, "
        f"gap={geom_ci['near_minus_far_pp']['mean']:+.2f} ± {geom_ci['near_minus_far_pp']['ci95_half']:.2f} pp "
        f"({geom_ci['n_matches_near_gt_far']}/{n_ok} near>far)"
    )
    print(
        f"  Phase spread: top={phase_ci[0]['poss']} {phase_ci[0]['phase']} "
        f"({phase_ci[0]['missing_pct']['mean']:.1f}%) vs "
        f"OTIP low_block={next(r for r in phase_ci if r['poss'] == 'OTIP' and r['phase'] == 'low_block')['missing_pct']['mean']:.1f}% "
        f"(per-match TIP trans/low_block ratio={trans_vs_low_ratio_ci['mean']:.2f} ± "
        f"{trans_vs_low_ratio_ci['ci95_half']:.2f}×)"
    )
    for v_name in ("full_raw", "shape_only"):
        vc = variants_ci[v_name]
        print(
            f"  [{v_name}] TIP/OTIP purity={vc['km_tip_vs_otip_purity']['mean']:.3f} ± {vc['km_tip_vs_otip_purity']['ci95_half']:.3f} | "
            f"KM ARI {vc['det_km_ari']['mean']:.3f}->{vc['cv_km_ari']['mean']:.3f} "
            f"(Δ={vc['delta_km_ari']['mean']:+.3f} ± {vc['delta_km_ari']['ci95_half']:.3f}, "
            f"{vc['n_matches_km_improved']}/{n_ok} improved) | "
            f"AUC_post={vc['cv_auc_post']['mean']:.3f} AUC_dM={vc['cv_auc_dm']['mean']:.3f}"
        )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase13_skillcorner_20m_match_level_cis",
            "environment": platform.platform(),
            "skillcorner_commit": "4340d274572876239c154c90bc507a9b3250a656",
            "n_matches_verified": n_ok,
            "n_matches_skipped": len(skipped),
            "skipped_matches": skipped,
            "pitch_dims_counts": pitch_counts,
            "ci_method": f"student_t_95_df{n_ok - 1}",
            "total_1hz_team_frames": int(sum(int(m["n_team_frames"]) for m in per_match)),
            "runtime_s": round(runtime_s, 2),
        },
        "geometry_ci": geom_ci,
        "transition_vs_low_block_ratio_ci": trans_vs_low_ratio_ci,
        "phase_ci": phase_ci,
        "variants_ci": variants_ci,
        "centroid_and_fill_ci": dc_ci,
        "per_match": [{k: v for k, v in m.items() if k != "per_phase"} for m in per_match],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
