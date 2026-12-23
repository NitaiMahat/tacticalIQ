"""Phase 10: Validate TactIQ clusters, native camera-exit bias & const_vel vs phases_of_play.csv.

Evaluates all 3 MIT-licensed SkillCorner Open Data matches (1996435, 2015213, 2017461)
strictly on `camera_present == True` frames (excluding camera cuts/replays) at 1 Hz
(`step=10` at 10 Hz), preserving exact per-match pitch dimensions (106×68 m for 2015213).

Explicit provenance separation:
  - `detected_only`: `TrackingData` from `load_skillcorner_match(mode="detected_only")`.
  - `const_vel`: bounded forward extrapolation (`max_gap_s=1.5 s`) on `detected_only`.
  - `EXTRAPOLATED` reference: separate read-only array combining detections with
    SkillCorner's own extrapolated coordinates — treated strictly as a provider-derived
    upper-bound reference, never mixed silently into observed `TrackingData`.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import EstimateSource, ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
SC_MATCH_IDS = ("1996435", "2015213", "2017461")
OUTPUT_JSON = ROOT / "reports/phase10_skillcorner_phases.json"

SEED = 42
K_CLUSTERS = 4
METRICA_STEP = 25  # 1 Hz at 25 Hz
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
    """Build explicit separate read-only upper-bound reference combining detections + extrap."""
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
    tracking: TrackingData,
    phases_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Assign half-open `[frame_start, frame_end)` TIP/OTIP phase labels per team and frame."""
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
        tip_label = str(row.team_in_possession_phase_type)
        otip_label = str(row.team_out_of_possession_phase_type)
        # Fast binary search into sorted frame_ids
        lo = int(np.searchsorted(fids, int(row.frame_start), side="left"))
        hi = int(np.searchsorted(fids, int(row.frame_end), side="left"))
        if hi <= lo:
            continue
        pmask = periods[lo:hi] == pnum
        if not np.any(pmask):
            continue
        idx = np.arange(lo, hi)[pmask]
        labels[tip_tid][idx] = tip_label
        poss[tip_tid][idx] = "TIP"
        labels[otip_tid][idx] = otip_label
        poss[otip_tid][idx] = "OTIP"
    return labels, poss


def _extract_features_and_shape(
    tracking: TrackingData,
    eval_idx_by_team: dict[str, np.ndarray],
    *,
    min_players: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute 1 Hz team-state features + per-row centroid/n_obs aligned identically."""
    kin = compute_kinematics(tracking)
    parts: list[pd.DataFrame] = []
    centroids: dict[str, np.ndarray] = {}
    n_obs: dict[str, np.ndarray] = {}
    for team in tracking.teams:
        idx = eval_idx_by_team[team.team_id]
        shape = compute_team_shape(
            tracking, team.team_id, exclude_inferred_gk=True, min_players=min_players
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
        centroids[team.team_id] = shape.centroid[idx]
        n_obs[team.team_id] = shape.n_observed[idx].astype(np.float64)
    return pd.concat(parts, ignore_index=True), centroids, n_obs


def _cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted cluster purity = sum_c max_label count(c, label) / N."""
    if len(y_true) == 0:
        return float("nan")
    ct = pd.crosstab(y_pred, y_true)
    return float(ct.max(axis=1).sum() / len(y_true))


def _alignment_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "n": len(y_true),
        "n_labels": len(set(y_true.tolist())),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "purity": _cluster_purity(y_true, y_pred),
    }


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def _process_match(mid: str) -> dict[str, object]:
    tr_det, extras = load_skillcorner_match(
        SC_ROOT / f"match_{mid}",
        mode="detected_only",
        verify_checksums=True,
        include_companion_events=True,
    )
    assert extras.phases_of_play is not None
    tr_ref = _build_extrapolated_reference(tr_det, extras)
    imp_cv = constant_velocity_extrapolation(
        tr_det, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
    )
    tr_cv = imp_cv.to_tracking_data(tr_det)

    labels_map, poss_map = _align_phases(tr_det, extras.phases_of_play)
    sub_idx = np.arange(0, tr_det.n_frames, SC_STEP, dtype=np.intp)
    cam_sub = sub_idx[extras.camera_present[sub_idx]]

    eval_idx_by_team: dict[str, np.ndarray] = {}
    phase_col_parts: list[np.ndarray] = []
    poss_col_parts: list[np.ndarray] = []
    ref_n_obs_parts: list[np.ndarray] = []
    det_n_obs_parts: list[np.ndarray] = []
    cv_n_obs_parts: list[np.ndarray] = []
    fill_num = 0
    fill_den = 0

    for team in tr_det.teams:
        idx = cam_sub[labels_map[team.team_id][cam_sub] != ""]
        eval_idx_by_team[team.team_id] = idx
        phase_col_parts.append(labels_map[team.team_id][idx])
        poss_col_parts.append(poss_map[team.team_id][idx])

        # Exact player-level fill% among outfield slots extrapolated at evaluated 1 Hz frames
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

    ref_df, ref_c_map, ref_n_map = _extract_features_and_shape(
        tr_ref, eval_idx_by_team, min_players=MIN_PLAYERS_EVAL
    )
    det_df, det_c_map, det_n_map = _extract_features_and_shape(
        tr_det, eval_idx_by_team, min_players=MIN_PLAYERS_EVAL
    )
    cv_df, cv_c_map, cv_n_map = _extract_features_and_shape(
        tr_cv, eval_idx_by_team, min_players=MIN_PLAYERS_EVAL
    )

    ref_c = np.concatenate([ref_c_map[t.team_id] for t in tr_det.teams], axis=0)
    det_c = np.concatenate([det_c_map[t.team_id] for t in tr_det.teams], axis=0)
    cv_c = np.concatenate([cv_c_map[t.team_id] for t in tr_det.teams], axis=0)
    for t in tr_det.teams:
        ref_n_obs_parts.append(ref_n_map[t.team_id])
        det_n_obs_parts.append(det_n_map[t.team_id])
        cv_n_obs_parts.append(cv_n_map[t.team_id])

    ref_n = np.concatenate(ref_n_obs_parts)
    det_n = np.concatenate(det_n_obs_parts)
    cv_n = np.concatenate(cv_n_obs_parts)

    phases_arr = np.concatenate(phase_col_parts)
    poss_arr = np.concatenate(poss_col_parts)

    return {
        "match_id": mid,
        "pitch_dims_m": [
            tr_det.coordinate_spec.pitch_length_m,
            tr_det.coordinate_spec.pitch_width_m,
        ],
        "n_team_frames": len(ref_df),
        "ref_df": ref_df,
        "det_df": det_df,
        "cv_df": cv_df,
        "ref_c": ref_c,
        "det_c": det_c,
        "cv_c": cv_c,
        "ref_n": ref_n,
        "det_n": det_n,
        "cv_n": cv_n,
        "phases": phases_arr,
        "poss": poss_arr,
        "fill_num": fill_num,
        "fill_den": fill_den,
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

    print("Processing 3 verified SkillCorner matches (camera_present=True, 1 Hz)...")
    match_data = []
    match_summaries = {}
    for mid in SC_MATCH_IDS:
        md = _process_match(mid)
        match_data.append(md)
        fill_pct = (md["fill_num"] / md["fill_den"] * 100.0) if md["fill_den"] > 0 else 0.0
        match_summaries[mid] = {
            "pitch_dims_m": md["pitch_dims_m"],
            "n_team_frames": md["n_team_frames"],
            "const_vel_fill_pct": round(fill_pct, 2),
        }
        print(
            f"  {mid}: pitch={md['pitch_dims_m'][0]:.0f}x{md['pitch_dims_m'][1]:.0f}m | "
            f"n_team_frames={md['n_team_frames']:,} | cv_fill={fill_pct:.1f}%"
        )

    # Pool across all 3 matches
    ref_df = pd.concat([m["ref_df"] for m in match_data], ignore_index=True)
    det_df = pd.concat([m["det_df"] for m in match_data], ignore_index=True)
    cv_df = pd.concat([m["cv_df"] for m in match_data], ignore_index=True)
    ref_c = np.concatenate([m["ref_c"] for m in match_data], axis=0)
    det_c = np.concatenate([m["det_c"] for m in match_data], axis=0)
    cv_c = np.concatenate([m["cv_c"] for m in match_data], axis=0)
    ref_n = np.concatenate([m["ref_n"] for m in match_data])
    det_n = np.concatenate([m["det_n"] for m in match_data])
    cv_n = np.concatenate([m["cv_n"] for m in match_data])
    phases = np.concatenate([m["phases"] for m in match_data])
    poss = np.concatenate([m["poss"] for m in match_data])
    tot_fill_num = sum(m["fill_num"] for m in match_data)
    tot_fill_den = sum(m["fill_den"] for m in match_data)
    pooled_fill_pct = (tot_fill_num / tot_fill_den * 100.0) if tot_fill_den > 0 else 0.0

    # --- A. Cluster-to-phase alignment (on EXTRAPOLATED reference finite rows) ---
    print("\n=== A. CLUSTER-TO-PHASE ALIGNMENT (G1+G2 METRICA k=4 -> SKILLCORNER PHASES) ===")
    alignment: dict[str, dict[str, object]] = {}
    crosstabs: dict[str, dict[str, dict[str, int]]] = {}
    for v_name, (model, fcols) in models.items():
        rmat = ref_df.loc[:, fcols].to_numpy(dtype=np.float64)
        ok_r = np.isfinite(rmat).all(axis=1)
        r_valid = ref_df.loc[ok_r].reset_index(drop=True)
        km_r, gm_r, _ = model.predict(r_valid)
        ph_r = phases[ok_r]
        po_r = poss[ok_r]
        tip_mask = po_r == "TIP"
        otip_mask = po_r == "OTIP"

        alignment[v_name] = {
            "km_tip_8": _alignment_stats(ph_r[tip_mask], km_r[tip_mask]),
            "gm_tip_8": _alignment_stats(ph_r[tip_mask], gm_r[tip_mask]),
            "km_otip_8": _alignment_stats(ph_r[otip_mask], km_r[otip_mask]),
            "gm_otip_8": _alignment_stats(ph_r[otip_mask], gm_r[otip_mask]),
            "km_combined_16": _alignment_stats(ph_r, km_r),
            "gm_combined_16": _alignment_stats(ph_r, gm_r),
            "km_tip_vs_otip": _alignment_stats(po_r, km_r),
            "gm_tip_vs_otip": _alignment_stats(po_r, gm_r),
        }
        ct_df = pd.crosstab(pd.Series(km_r, name="cluster"), pd.Series(ph_r, name="phase"))
        crosstabs[f"{v_name}_km_vs_phase16"] = {
            str(k): {str(pk): int(pv) for pk, pv in row.items()}
            for k, row in ct_df.to_dict(orient="index").items()
        }
        print(f"  [{v_name}] (n_ref={int(ok_r.sum()):,})")
        for key, st in alignment[v_name].items():
            print(
                f"    {key:<16}: NMI={st['nmi']:.3f} | ARI={st['ari']:.3f} | "
                f"purity={st['purity']:.3f} (n={st['n']:,}, labels={st['n_labels']})"
            )

    # --- B. Native camera-exit missingness & shape/centroid bias by phase ---
    print("\n=== B. NATIVE CAMERA-EXIT MISSINGNESS & BIAS BY TACTICAL PHASE ===")
    ph_hdr = (
        f"  {'poss':<4} {'phase':<22} {'n':>6} {'miss%':>6} {'cov%':>6} "
        f"{'b_W(m)':>7} {'b_L(m)':>7} {'||dc||':>6} {'p95':>6}"
    )
    print(ph_hdr)
    print("  " + "-" * (len(ph_hdr) - 2))
    phase_breakdown: list[dict[str, object]] = []
    # Unique (poss, phase) pairs ordered by missingness desc
    pairs = sorted(
        {(str(po), str(ph)) for po, ph in zip(poss, phases, strict=True)},
        key=lambda item: (item[0], item[1]),
    )
    raw_miss_pct = np.maximum(0.0, (ref_n - det_n) / np.maximum(ref_n, 1.0) * 100.0)
    for po_lbl, ph_lbl in pairs:
        m_p = (poss == po_lbl) & (phases == ph_lbl)
        n_p = int(m_p.sum())
        miss_p = float(np.mean(raw_miss_pct[m_p]))
        cov_ok = (
            m_p
            & np.isfinite(det_df["width_trimmed"].to_numpy())
            & np.isfinite(ref_df["width_trimmed"].to_numpy())
            & np.all(np.isfinite(det_c), axis=1)
            & np.all(np.isfinite(ref_c), axis=1)
        )
        cov_pct = float(cov_ok.sum() / n_p * 100.0) if n_p > 0 else 0.0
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
        phase_breakdown.append(
            {
                "poss": po_lbl,
                "phase": ph_lbl,
                "n_team_frames": n_p,
                "mean_native_missing_pct": miss_p,
                "coverage_pct_ge3": cov_pct,
                "width_bias_m": dw,
                "length_bias_m": dl,
                "dc_norm_mean_m": dc_mean,
                "dc_norm_p95_m": dc_p95,
            }
        )
    phase_breakdown.sort(key=lambda r: float(r["mean_native_missing_pct"]), reverse=True)
    for r in phase_breakdown:
        print(
            f"  {r['poss']:<4} {r['phase']:<22} {r['n_team_frames']:6d} "
            f"{r['mean_native_missing_pct']:6.1f} {r['coverage_pct_ge3']:6.1f} "
            f"{r['width_bias_m']:+7.2f} {r['length_bias_m']:+7.2f} "
            f"{r['dc_norm_mean_m']:6.2f} {r['dc_norm_p95_m']:6.2f}"
        )

    # --- C. detected_only vs const_vel vs EXTRAPOLATED reference ---
    print("\n=== C. DETECTED_ONLY VS CONST_VEL VS EXTRAPOLATED REFERENCE (POOLED 3 MATCHES) ===")
    raw_miss_count = np.maximum(0.0, ref_n - det_n)
    treatments = [
        ("detected_only", det_df, det_c, det_n, 0.0),
        ("const_vel", cv_df, cv_c, cv_n, pooled_fill_pct),
    ]
    recovery: dict[str, dict[str, object]] = {}
    rhdr = (
        f"  {'method':<14} {'fill%':>6} {'v':<5} {'cov%':>6} {'KM_ARI':>6} {'GM_ARI':>6} "
        f"{'dM_min':>6} {'AUC_p':>6} {'AUC_r':>6} {'AUC_dM':>6} {'||dc||':>6} {'p95':>6}"
    )
    print(rhdr)
    print("  " + "-" * (len(rhdr) - 2))
    for m_name, cdf, cc, cn, fill_pct in treatments:
        post_miss_count = np.maximum(0.0, ref_n - cn)
        c_ok = np.all(np.isfinite(cc), axis=1) & np.all(np.isfinite(ref_c), axis=1)
        norms = np.hypot(cc[c_ok, 0] - ref_c[c_ok, 0], cc[c_ok, 1] - ref_c[c_ok, 1])
        dc_mean = float(np.mean(norms))
        dc_p95 = float(np.percentile(norms, 95))
        m_out: dict[str, object] = {
            "fill_pct": round(fill_pct, 2),
            "dc_norm_mean_m": dc_mean,
            "dc_norm_p95_m": dc_p95,
            "clustering": {},
        }
        for v_name, (model, fcols) in models.items():
            rmat = ref_df.loc[:, fcols].to_numpy(dtype=np.float64)
            cmat = cdf.loc[:, fcols].to_numpy(dtype=np.float64)
            ref_fin = np.isfinite(rmat).all(axis=1)
            valid = ref_fin & np.isfinite(cmat).all(axis=1)
            cov_pct = float(valid.sum() / ref_fin.sum() * 100.0) if ref_fin.any() else 0.0

            r_val = ref_df.loc[valid].reset_index(drop=True)
            c_val = cdf.loc[valid].reset_index(drop=True)
            r_km, r_gm, _ = model.predict(r_val)
            c_km, c_gm, _ = model.predict(c_val)
            is_err = (c_gm != r_gm).astype(np.int8)
            dm = min_mahalanobis_distances(model, c_val)

            km_ari = float(adjusted_rand_score(r_km, c_km))
            gm_ari = float(adjusted_rand_score(r_gm, c_gm))
            auc_p = _safe_auroc(is_err, post_miss_count[valid])
            auc_r = _safe_auroc(is_err, raw_miss_count[valid])
            auc_dm = _safe_auroc(is_err, dm)
            dm_mean = float(np.mean(dm))

            m_out["clustering"][v_name] = {  # type: ignore[index]
                "n_eval": int(valid.sum()),
                "coverage_pct": cov_pct,
                "kmeans_ari": km_ari,
                "gmm_ari": gm_ari,
                "deg_mean_min_mahalanobis": dm_mean,
                "auroc_missing_post": auc_p,
                "auroc_missing_raw": auc_r,
                "auroc_mahalanobis": auc_dm,
            }
            vshort = "full" if v_name == "full_raw" else "shap"
            print(
                f"  {m_name:<14} {fill_pct:6.1f} {vshort:<5} {cov_pct:6.1f} "
                f"{km_ari:6.3f} {gm_ari:6.3f} {dm_mean:6.2f} "
                f"{(auc_p or float('nan')):6.3f} {(auc_r or float('nan')):6.3f} "
                f"{(auc_dm or float('nan')):6.3f} {dc_mean:6.2f} {dc_p95:6.2f}"
            )
        recovery[m_name] = m_out

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase10_skillcorner_phases_validation",
            "environment": platform.platform(),
            "matches": list(SC_MATCH_IDS),
            "skillcorner_commit": "4340d274572876239c154c90bc507a9b3250a656",
            "metrica_train_matches": ["metrica_game_1", "metrica_game_2"],
            "k_clusters": K_CLUSTERS,
            "seed": SEED,
            "sc_step_1hz": SC_STEP,
            "min_players_eval": MIN_PLAYERS_EVAL,
            "cv_max_gap_s": CV_MAX_GAP_S,
            "cv_vel_baseline_gap_s": CV_VEL_BASE_GAP_S,
            "reference_caveat": (
                "EXTRAPOLATED reference combines camera detections with SkillCorner's own "
                "extrapolated positions — used strictly as an upper-bound reference, not raw ground truth."
            ),
            "runtime_s": round(runtime_s, 2),
        },
        "per_match_summary": match_summaries,
        "cluster_phase_alignment": alignment,
        "phase_breakdown": phase_breakdown,
        "recovery_vs_extrapolated_ref": recovery,
        "crosstabs": crosstabs,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
