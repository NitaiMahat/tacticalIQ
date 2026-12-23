"""Phase 11: Stage 1 robustness bundle (AR(1) correlated noise & model-init variance).

Reuses the exact frozen G1+G2 -> unseen G3 EPTS setup (k=4, 1 Hz ACTIVE_ESTIMATED):
  A. AR(1) temporally correlated position jitter:
       e_t = rho * e_{t-1} + sqrt(1 - rho^2) * eps_t,  eps_t ~ N(0, sigma^2)
     generated continuously across the full 25 Hz match timeline (resetting at period
     boundaries and frame_id discontinuities) for sigma in {0.5, 1.0} m and
     rho in {0.0, 0.90, 0.98}, seeds [42, 43, 44]. Compares full_raw, full_savgol
     (window=11, polyorder=2), and shape_only.
  B. Model-initialization & training-seed variance:
     Re-fits K-Means and GMM (k=4) on G1+G2 across 5 init seeds [42, 43, 44, 45, 46]
     and evaluates clean G3 silhouette plus edge_22m vs. rand_30 ARI (mask seed=42).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs
from scipy.stats import t as student_t
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.experiments.masking_benchmark import (
    _apply_savgol_to_kinematics,
    _extract_features_at_indices,
    _extract_neighborhood_tracking,
)
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.metrics.kinematics import EntityKinematics, MatchKinematics
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase11_robustness_bundle.json"

K_CLUSTERS = 4
STEP = 25
MODEL_SEED = 42
NOISE_SEEDS: tuple[int, ...] = (42, 43, 44)
INIT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
SIGMAS: tuple[float, ...] = (0.5, 1.0)
RHOS: tuple[float, ...] = (0.0, 0.90, 0.98)
SAVGOL_WINDOW = 11  # 0.44 s at 25 Hz
SAVGOL_POLYORDER = 2
MIN_PLAYERS_EVAL = 3
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")


def _prepare_game(game_num: int):
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    mid = f"metrica_game_{game_num}"
    if game_num in (1, 2):
        match = load_metrica_match(gdir, match_id=mid, verify_checksums=True)
    else:
        match = load_metrica_epts_match(gdir, match_id=mid, verify_checksums=True)

    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin_raw = compute_kinematics(match)
    kin_sav = _apply_savgol_to_kinematics(
        kin_raw, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLYORDER
    )
    flags = compute_quality_flags(match, kin_raw)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    df_raw = build_match_team_state_features(match, shapes, kin_raw, flags, ps, step=STEP)
    df_sav = build_match_team_state_features(match, shapes, kin_sav, flags, ps, step=STEP)
    return match, df_raw, df_sav


def _generate_ar1_noise(
    n_frames: int,
    n_players: int,
    frame_ids: np.ndarray,
    periods: np.ndarray,
    *,
    sigma: float,
    rho: float,
    seed: int,
) -> np.ndarray:
    """Generate stationary AR(1) `[T, N, 2]` noise resetting on period/frame breaks."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, size=(n_frames, n_players, 2))
    if rho == 0.0:
        return eps
    scale = float(np.sqrt(1.0 - rho * rho))
    out = np.empty_like(eps)
    out[0] = eps[0]
    breaks = np.zeros(n_frames, dtype=bool)
    breaks[1:] = (periods[1:] != periods[:-1]) | (np.diff(frame_ids) != 1)
    for t in range(1, n_frames):
        if breaks[t]:
            out[t] = eps[t]
        else:
            out[t] = rho * out[t - 1] + scale * eps[t]
    return out


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def _summarize(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = len(fin)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_half": None}
    mean = float(np.mean(fin))
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95_half": 0.0}
    std = float(np.std(fin, ddof=1))
    half = float(student_t.ppf(0.975, df=n - 1) * std / np.sqrt(n))
    return {"n": n, "mean": mean, "std": std, "ci95_half": half}


def _slice_compact_degraded(
    base_metric: TrackingData,
    noise_full: np.ndarray,
    keep_idx: np.ndarray,
    eligible_full: np.ndarray,
) -> TrackingData:
    """Build compact read-only TrackingData applying pre-generated full-timeline AR(1) noise."""
    p_xy = base_metric.player_xy[keep_idx].astype(np.float64, copy=True)
    elig = eligible_full[keep_idx]
    p_xy[elig] = p_xy[elig] + noise_full[keep_idx][elig]
    return TrackingData(
        player_xy=p_xy,
        player_obs_status=classify_coord_pairs(p_xy),
        player_part_status=base_metric.player_part_status[keep_idx].copy(),
        ball_xy=base_metric.ball_xy[keep_idx].astype(np.float64, copy=True),
        ball_obs_status=base_metric.ball_obs_status[keep_idx].copy(),
        frame_ids=base_metric.frame_ids[keep_idx].copy(),
        timestamps_s=base_metric.timestamps_s[keep_idx].copy(),
        periods=base_metric.periods[keep_idx].copy(),
        frame_flags=base_metric.frame_flags[keep_idx].copy(),
        coordinate_spec=base_metric.coordinate_spec,
        metadata=base_metric.metadata,
        teams=base_metric.teams,
        players=base_metric.players,
        events=None,
        inferred_substitutions=base_metric.inferred_substitutions,
    )


def _extract_raw_and_sav_tables(
    m3_metric: TrackingData,
    noise_full: np.ndarray,
    eligible_full: np.ndarray,
    union_ref: np.ndarray,
    ref_in_union: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fast exact 1 Hz extractor: vectorized central diff + 11-tap SavGol dot product.

    Applies AR(1) noise continuously on full 25 Hz match timeline, computes `shape`
    strictly on the 3,904 evaluated 1 Hz frames, and computes exact central-difference
    and Savitzky-Golay (`window=11, polyorder=2`) player speeds strictly over clean
    same-period contiguous windows without calling `savgol_filter` 136k times.
    """
    n_u = len(union_ref)
    n_p = m3_metric.n_players
    half_w = SAVGOL_WINDOW // 2  # 5
    rad = half_w + 1  # 6
    coeffs = savgol_coeffs(SAVGOL_WINDOW, SAVGOL_POLYORDER)
    dt = float(m3_metric.metadata.nominal_dt_s or 0.04)

    # Full-timeline degraded positions (only read slices, zero copy of full match)
    p_obs_full = m3_metric.player_obs_status == ObservationStatus.OBSERVED
    periods = m3_metric.periods
    fids = m3_metric.frame_ids

    # Build tiny 1 Hz eval_sub for team shape
    p_eval = m3_metric.player_xy[union_ref].astype(np.float64, copy=True)
    elig_eval = eligible_full[union_ref]
    p_eval[elig_eval] = p_eval[elig_eval] + noise_full[union_ref][elig_eval]

    eval_sub = TrackingData(
        player_xy=p_eval,
        player_obs_status=classify_coord_pairs(p_eval),
        player_part_status=m3_metric.player_part_status[union_ref].copy(),
        ball_xy=m3_metric.ball_xy[union_ref].copy(),
        ball_obs_status=m3_metric.ball_obs_status[union_ref].copy(),
        frame_ids=fids[union_ref].copy(),
        timestamps_s=m3_metric.timestamps_s[union_ref].copy(),
        periods=periods[union_ref].copy(),
        frame_flags=m3_metric.frame_flags[union_ref].copy(),
        coordinate_spec=m3_metric.coordinate_spec,
        metadata=m3_metric.metadata,
        teams=m3_metric.teams,
        players=m3_metric.players,
        events=None,
        inferred_substitutions=m3_metric.inferred_substitutions,
    )

    # Exact central-difference speed at union_ref AND 11-tap window for SavGol
    offs = np.arange(-rad, rad + 1, dtype=np.intp)  # [-6..+6], length 13
    idx_win = union_ref[:, None] + offs[None, :]  # [U, 13]
    in_bounds = (idx_win >= 0) & (idx_win < m3_metric.n_frames)
    safe_idx = np.clip(idx_win, 0, m3_metric.n_frames - 1)

    p_win = m3_metric.player_xy[safe_idx].astype(np.float64, copy=True)  # [U, 13, N, 2]
    el_win = eligible_full[safe_idx] & in_bounds[:, :, None]
    p_win[el_win] = p_win[el_win] + noise_full[safe_idx][el_win]
    obs_win = p_obs_full[safe_idx] & in_bounds[:, :, None]
    same_p = (periods[safe_idx] == periods[union_ref, None]) & in_bounds
    # Contiguous step == 1 relative to center
    contig = (fids[safe_idx] == fids[union_ref, None] + offs[None, :]) & same_p

    # Central-difference velocity at offsets [-5..+5] (indices 1..11 using k-1 and k+1)
    v_win = (p_win[:, 2:, :, :] - p_win[:, :-2, :, :]) / (2.0 * dt)  # [U, 11, N, 2]
    v_ok = (
        obs_win[:, 2:, :]
        & obs_win[:, :-2, :]
        & obs_win[:, 1:-1, :]
        & contig[:, 2:, None]
        & contig[:, :-2, None]
        & contig[:, 1:-1, None]
    )
    v_raw_c = v_win[:, half_w, :, :]  # [U, N, 2]
    sp_raw = np.where(v_ok[:, half_w, :], np.hypot(v_raw_c[..., 0], v_raw_c[..., 1]), np.nan)

    # Exact SavGol at center where all 11 velocity taps are valid; else raw fallback
    all_11 = np.all(v_ok, axis=1)  # [U, N]
    v_win_z = np.where(v_ok[..., None], v_win, 0.0)
    v_sav_c = np.tensordot(v_win_z, coeffs, axes=([1], [0]))  # [U, N, 2]
    sp_sav = np.where(all_11, np.hypot(v_sav_c[..., 0], v_sav_c[..., 1]), sp_raw)

    zeros_vec = np.zeros((n_u, n_p, 2), dtype=np.float64)
    zeros_sc = np.zeros((n_u, n_p), dtype=np.float64)
    ball_z_v = np.zeros((n_u, 2), dtype=np.float64)
    ball_z_s = np.zeros(n_u, dtype=np.float64)
    from tactiq.metrics.kinematics import KinematicsMetadata

    kmeta = KinematicsMetadata(
        match_id=m3_metric.metadata.match_id,
        coordinate_system="metric_center",
        pitch_length_m=float(m3_metric.coordinate_spec.pitch_length_m or 105.0),
        pitch_width_m=float(m3_metric.coordinate_spec.pitch_width_m or 68.0),
        pitch_dimensions_source=m3_metric.coordinate_spec.pitch_dimensions_source,
        method="central_difference",
        nominal_dt_s=dt,
    )
    ball_k = EntityKinematics(
        velocity=ball_z_v, speed=ball_z_s, acceleration=ball_z_v, accel_magnitude=ball_z_s
    )
    kin_raw_sub = MatchKinematics(
        frame_ids=eval_sub.frame_ids,
        timestamps_s=eval_sub.timestamps_s,
        periods=eval_sub.periods,
        players=EntityKinematics(
            velocity=zeros_vec, speed=sp_raw, acceleration=zeros_vec, accel_magnitude=zeros_sc
        ),
        ball=ball_k,
        metadata=kmeta,
    )
    kin_sav_sub = MatchKinematics(
        frame_ids=eval_sub.frame_ids,
        timestamps_s=eval_sub.timestamps_s,
        periods=eval_sub.periods,
        players=EntityKinematics(
            velocity=zeros_vec, speed=sp_sav, acceleration=zeros_vec, accel_magnitude=zeros_sc
        ),
        ball=ball_k,
        metadata=kmeta,
    )

    raw_parts: list[pd.DataFrame] = []
    sav_parts: list[pd.DataFrame] = []
    for team in m3_metric.teams:
        idx_u = ref_in_union.get(team.team_id)
        if idx_u is None or len(idx_u) == 0:
            continue
        shape = compute_team_shape(
            eval_sub,
            team.team_id,
            exclude_inferred_gk=True,
            min_players=MIN_PLAYERS_EVAL,
        )
        raw_parts.append(
            build_team_state_features(
                eval_sub,
                shape,
                kin_raw_sub,
                quality_flags=None,
                play_state=None,
                team_id=team.team_id,
                orient_attack_direction=True,
                exclude_implausible_player_speed=False,
                fixed_frame_indices=idx_u,
            ).table
        )
        sav_parts.append(
            build_team_state_features(
                eval_sub,
                shape,
                kin_sav_sub,
                quality_flags=None,
                play_state=None,
                team_id=team.team_id,
                orient_attack_direction=True,
                exclude_implausible_player_speed=False,
                fixed_frame_indices=idx_u,
            ).table
        )
    return pd.concat(raw_parts, ignore_index=True), pd.concat(sav_parts, ignore_index=True)


def _eval_model_metrics(
    model,
    fcols: list[str],
    ref_table: pd.DataFrame,
    ref_km: np.ndarray,
    ref_gm: np.ndarray,
    deg_table: pd.DataFrame,
) -> dict[str, float | None]:
    r_mat = ref_table.loc[:, fcols].to_numpy(dtype=np.float64)
    d_mat = deg_table.loc[:, fcols].to_numpy(dtype=np.float64)
    valid = np.isfinite(r_mat).all(axis=1) & np.isfinite(d_mat).all(axis=1)
    d_val = deg_table.loc[valid].reset_index(drop=True)
    d_km, d_gm, d_probs = model.predict(d_val)
    is_err = (d_gm != ref_gm[valid]).astype(np.int8)
    ent = predictive_entropy(d_probs)
    dm = min_mahalanobis_distances(model, d_val)

    mae_s: float | None = None
    if "mean_team_speed" in fcols:
        si = fcols.index("mean_team_speed")
        mae_s = float(np.mean(np.abs(d_mat[valid, si] - r_mat[valid, si])))

    return {
        "kmeans_ari": float(adjusted_rand_score(ref_km[valid], d_km)),
        "gmm_ari": float(adjusted_rand_score(ref_gm[valid], d_gm)),
        "mae_speed_ms": mae_s,
        "h_deg": float(np.mean(ent)),
        "dm_min": float(np.mean(dm)),
        "auroc_entropy": _safe_auroc(is_err, ent),
        "auroc_mahalanobis": _safe_auroc(is_err, dm),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS)...")
    _, df1_raw, df1_sav = _prepare_game(1)
    _, df2_raw, df2_sav = _prepare_game(2)
    m3, df3_raw, df3_sav = _prepare_game(3)

    m3_metric = transform_tracking_coordinates(m3, "metric_center", dtype=np.float64)
    eligible_full = m3_metric.player_obs_status == ObservationStatus.OBSERVED
    outfield = np.zeros(m3_metric.n_players, dtype=bool)
    for pm in m3_metric.players:
        if pm.role_hint != "goalkeeper":
            outfield[pm.slot_index] = True
    eligible_full = eligible_full & outfield[None, :]

    # Reference index mapping on full m3
    ref_idx_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in m3.teams:
        t_rows = df3_raw[df3_raw["team_id"] == team.team_id]
        orig_idx = np.asarray(
            [m3.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_idx_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)
    union_ref = np.unique(np.concatenate(all_needed))

    u_map = {int(orig): ui for ui, orig in enumerate(union_ref)}
    ref_in_union = {
        tid: np.asarray([u_map[int(i)] for i in idxs], dtype=np.intp)
        for tid, idxs in ref_idx_by_team.items()
    }
    zeros_noise = np.zeros(m3_metric.player_xy.shape, dtype=np.float64)
    ref_raw_fast, ref_sav_fast = _extract_raw_and_sav_tables(
        m3_metric, zeros_noise, eligible_full, union_ref, ref_in_union
    )

    # Fit frozen G1+G2 models (seed=42) for Part A
    tr_raw = pd.concat([df1_raw, df2_raw], ignore_index=True)
    tr_sav = pd.concat([df1_sav, df2_sav], ignore_index=True)
    variants_a = [
        ("full_raw", list(FEATURE_COLUMNS), tr_raw, df3_raw, None),
        ("full_savgol", list(FEATURE_COLUMNS), tr_sav, df3_sav, SAVGOL_WINDOW),
        ("shape_only", list(SHAPE_ONLY_COLUMNS), tr_raw, df3_raw, None),
    ]
    models_a = {}
    ref_tables_a = {}
    ref_preds_a = {}
    for v_name, fcols, tr_df, te_df, win in variants_a:
        ev = evaluate_cross_match(
            tr_df, te_df, k=K_CLUSTERS, feature_columns=fcols, random_state=MODEL_SEED
        )
        models_a[v_name] = (ev.model, fcols, win)
        rtbl = ref_sav_fast if win is not None else ref_raw_fast
        ref_tables_a[v_name] = rtbl
        ref_preds_a[v_name] = ev.model.predict(rtbl)[:2]

    # --- PART A: AR(1) temporally correlated noise ---
    print(f"\n=== PART A: AR(1) CORRELATED JITTER (seeds={list(NOISE_SEEDS)}) ===")
    ar1_raw: dict[str, dict[str, list[dict[str, float | None]]]] = {v: {} for v, *_ in variants_a}
    ar1_summary: dict[str, dict[str, dict[str, object]]] = {v: {} for v, *_ in variants_a}
    a_metrics = (
        "kmeans_ari",
        "gmm_ari",
        "mae_speed_ms",
        "h_deg",
        "dm_min",
        "auroc_entropy",
        "auroc_mahalanobis",
    )

    for sigma in SIGMAS:
        for rho in RHOS:
            ckey = f"s{sigma:.1f}_rho{rho:.2f}"
            for v_name, *_ in variants_a:
                ar1_raw[v_name][ckey] = []
            for seed in NOISE_SEEDS:
                noise = _generate_ar1_noise(
                    m3_metric.n_frames,
                    m3_metric.n_players,
                    m3_metric.frame_ids,
                    m3_metric.periods,
                    sigma=sigma,
                    rho=rho,
                    seed=seed,
                )
                tbl_raw, tbl_sav = _extract_raw_and_sav_tables(
                    m3_metric, noise, eligible_full, union_ref, ref_in_union
                )
                for v_name, (model, fcols, win) in models_a.items():
                    dtbl = tbl_sav if win is not None else tbl_raw
                    rec = _eval_model_metrics(
                        model, fcols, ref_tables_a[v_name], *ref_preds_a[v_name], dtbl
                    )
                    ar1_raw[v_name][ckey].append(rec)

            for v_name, *_ in variants_a:
                s_rows = ar1_raw[v_name][ckey]
                ar1_summary[v_name][ckey] = {
                    "sigma_m": sigma,
                    "rho": rho,
                    "metrics": {
                        mk: _summarize([float(r[mk]) for r in s_rows if r[mk] is not None])
                        for mk in a_metrics
                    },
                }
            print(f"  completed {ckey}")

    for v_name, *_ in variants_a:
        print(f"\n[{v_name}] (n=3 seeds)")
        hdr = (
            f"  {'cond':<13} {'KM ARI':>14} {'GMM ARI':>14} {'MAE_S':>13} "
            f"{'H_deg':>13} {'dM_min':>13} {'AUC(H)':>13} {'AUC(dM)':>13}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for sigma in SIGMAS:
            for rho in RHOS:
                ckey = f"s{sigma:.1f}_rho{rho:.2f}"
                mm = ar1_summary[v_name][ckey]["metrics"]

                def _fs(d: dict[str, float | int | None], dec: int = 3) -> str:
                    return (
                        "n/a" if d["mean"] is None else f"{d['mean']:.{dec}f} ± {d['std']:.{dec}f}"
                    )

                print(
                    f"  {ckey:<13} {_fs(mm['kmeans_ari']):>14} {_fs(mm['gmm_ari']):>14} "
                    f"{_fs(mm['mae_speed_ms'], 2):>13} {_fs(mm['h_deg']):>13} "
                    f"{_fs(mm['dm_min'], 2):>13} {_fs(mm['auroc_entropy']):>13} "
                    f"{_fs(mm['auroc_mahalanobis']):>13}"
                )

    # --- PART B: Model-initialization variance (5 init seeds, fixed mask seed=42) ---
    print(f"\n=== PART B: MODEL-INIT VARIANCE (init_seeds={list(INIT_SEEDS)}, mask_seed=42) ===")
    compact_r1, _ = _extract_neighborhood_tracking(m3, union_ref, radius=1)
    cidx_r1 = {
        tid: np.asarray([compact_r1.frame_index(int(m3.frame_ids[i])) for i in idxs], dtype=np.intp)
        for tid, idxs in ref_idx_by_team.items()
    }
    cm_r1 = (
        compact_r1
        if identify_coordinate_system(compact_r1.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(compact_r1, "metric_center", dtype=np.float64)
    )
    ref_r1, _ = _extract_features_at_indices(
        cm_r1,
        cidx_r1,
        min_players=MIN_PLAYERS_EVAL,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
    )
    deg_edge, _ = apply_degradation(
        cm_r1,
        DegradationCondition("edge_22m", "touchline_dropout", y_threshold_m=22.0),
        seed=MODEL_SEED,
        exclude_inferred_gk=True,
    )
    deg_rand, _ = apply_degradation(
        cm_r1,
        DegradationCondition("rand_30", "random_dropout", dropout_prob=0.30),
        seed=MODEL_SEED,
        exclude_inferred_gk=True,
    )
    tbl_edge, _ = _extract_features_at_indices(
        deg_edge,
        cidx_r1,
        min_players=MIN_PLAYERS_EVAL,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
    )
    tbl_rand, _ = _extract_features_at_indices(
        deg_rand,
        cidx_r1,
        min_players=MIN_PLAYERS_EVAL,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
    )

    init_summary: dict[str, dict[str, object]] = {}
    for v_name, fcols in (
        ("full_raw", list(FEATURE_COLUMNS)),
        ("shape_only", list(SHAPE_ONLY_COLUMNS)),
    ):
        r_mat = ref_r1.loc[:, fcols].to_numpy(dtype=np.float64)
        e_mat = tbl_edge.loc[:, fcols].to_numpy(dtype=np.float64)
        ra_mat = tbl_rand.loc[:, fcols].to_numpy(dtype=np.float64)
        ok_e = np.isfinite(r_mat).all(axis=1) & np.isfinite(e_mat).all(axis=1)
        ok_ra = np.isfinite(r_mat).all(axis=1) & np.isfinite(ra_mat).all(axis=1)

        per_seed = []
        for iseed in INIT_SEEDS:
            ev = evaluate_cross_match(
                tr_raw, df3_raw, k=K_CLUSTERS, feature_columns=fcols, random_state=iseed
            )
            m = ev.model
            r_km, r_gm, _ = m.predict(ref_r1)
            e_km, e_gm, _ = m.predict(tbl_edge.loc[ok_e].reset_index(drop=True))
            ra_km, ra_gm, _ = m.predict(tbl_rand.loc[ok_ra].reset_index(drop=True))
            ek = float(adjusted_rand_score(r_km[ok_e], e_km))
            eg = float(adjusted_rand_score(r_gm[ok_e], e_gm))
            rk = float(adjusted_rand_score(r_km[ok_ra], ra_km))
            rg = float(adjusted_rand_score(r_gm[ok_ra], ra_gm))
            per_seed.append(
                {
                    "init_seed": iseed,
                    "clean_g3_km_sil": ev.test_kmeans_silhouette,
                    "clean_g3_gm_sil": ev.test_gmm_silhouette,
                    "edge_22m_km_ari": ek,
                    "rand_30_km_ari": rk,
                    "km_gap_edge_minus_rand": ek - rk,
                    "edge_22m_gmm_ari": eg,
                    "rand_30_gmm_ari": rg,
                    "gmm_gap_edge_minus_rand": eg - rg,
                }
            )
        keys = (
            "clean_g3_km_sil",
            "clean_g3_gm_sil",
            "edge_22m_km_ari",
            "rand_30_km_ari",
            "km_gap_edge_minus_rand",
            "edge_22m_gmm_ari",
            "rand_30_gmm_ari",
            "gmm_gap_edge_minus_rand",
        )
        summ = {k: _summarize([float(row[k]) for row in per_seed]) for k in keys}
        summ["n_seeds_km_edge_lt_rand"] = sum(
            1 for r in per_seed if r["km_gap_edge_minus_rand"] < 0
        )
        summ["n_seeds_gmm_edge_lt_rand"] = sum(
            1 for r in per_seed if r["gmm_gap_edge_minus_rand"] < 0
        )
        init_summary[v_name] = {"summary": summ, "per_seed": per_seed}

        print(f"\n[{v_name}] (n=5 init seeds)")
        print(
            f"  Clean G3 sil: KM={summ['clean_g3_km_sil']['mean']:.3f} ± {summ['clean_g3_km_sil']['std']:.3f} | "
            f"GMM={summ['clean_g3_gm_sil']['mean']:.3f} ± {summ['clean_g3_gm_sil']['std']:.3f}"
        )
        print(
            f"  KM  ARI: edge_22m={summ['edge_22m_km_ari']['mean']:.3f} ± {summ['edge_22m_km_ari']['std']:.3f} vs "
            f"rand_30={summ['rand_30_km_ari']['mean']:.3f} ± {summ['rand_30_km_ari']['std']:.3f} | "
            f"gap={summ['km_gap_edge_minus_rand']['mean']:+.3f} ± {summ['km_gap_edge_minus_rand']['std']:.3f} "
            f"({summ['n_seeds_km_edge_lt_rand']}/5 edge<rand)"
        )
        print(
            f"  GMM ARI: edge_22m={summ['edge_22m_gmm_ari']['mean']:.3f} ± {summ['edge_22m_gmm_ari']['std']:.3f} vs "
            f"rand_30={summ['rand_30_gmm_ari']['mean']:.3f} ± {summ['rand_30_gmm_ari']['std']:.3f} | "
            f"gap={summ['gmm_gap_edge_minus_rand']['mean']:+.3f} ± {summ['gmm_gap_edge_minus_rand']['std']:.3f} "
            f"({summ['n_seeds_gmm_edge_lt_rand']}/5 edge<rand)"
        )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase11_robustness_bundle_ar1_and_init_var",
            "environment": platform.platform(),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "noise_seeds": list(NOISE_SEEDS),
            "init_seeds": list(INIT_SEEDS),
            "sigmas_m": list(SIGMAS),
            "rhos": list(RHOS),
            "savgol_window": SAVGOL_WINDOW,
            "savgol_polyorder": SAVGOL_POLYORDER,
            "min_players_eval": MIN_PLAYERS_EVAL,
            "runtime_s": round(runtime_s, 2),
        },
        "ar1_noise_summary": ar1_summary,
        "model_init_variance": init_summary,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
