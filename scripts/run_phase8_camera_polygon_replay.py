"""Phase 8.5: Replay real SkillCorner broadcast camera trapezoids onto Metrica G3 EPTS.

Compares three matched-dropout-rate conditions on the frozen G1+G2 -> unseen G3
pipeline (k=4 full_raw & shape_only + 10-role Hungarian template):
  1. Real SkillCorner broadcast camera-polygon replay (ball-x-anchored trapezoid)
  2. Symmetric touchline/edge dropout (|y| > tau, tau matched to camera-polygon drop %)
  3. Matched-rate uniform random dropout
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.experiments.masking_benchmark import (
    _extract_features_at_indices,
    _extract_neighborhood_tracking,
)
from tactiq.features import FEATURE_COLUMNS, build_match_team_state_features
from tactiq.loading import load_metrica_epts_match, load_metrica_match, load_skillcorner_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.roles import assign_roles, fit_role_template
from tactiq.tracking import ObservationStatus, TrackingData, classify_coord_pairs

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
SC_MATCH_IDS = ("1996435", "2015213", "2017461")
OUTPUT_JSON = ROOT / "reports/phase8_camera_polygon_replay.json"

MODEL_SEED = 42
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
K_CLUSTERS = 4
STEP = 25
MIN_PLAYERS_EVAL = 3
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


def _load_sc_polygon_pool() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Collect real SkillCorner `(camera_polygon [M,4,2], ball_x [M])` where both are observed."""
    polys: list[np.ndarray] = []
    ball_xs: list[float] = []
    per_match_counts: dict[str, int] = {}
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
        ball_xs.append(tr.ball_xy[idx, 0].astype(np.float64))
        per_match_counts[mid] = len(idx)
    return np.concatenate(polys, axis=0), np.concatenate(ball_xs, axis=0), per_match_counts


def _points_in_convex_quad(pts: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Vectorized point-in-convex-quad test. `pts`: [N, 2], `quad`: [4, 2] cyclic."""
    a = quad  # [4, 2]
    b = np.roll(quad, -1, axis=0)  # [4, 2]
    ab = b - a  # [4, 2]
    ap = pts[:, None, :] - a[None, :, :]  # [N, 4, 2]
    cross = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]  # [N, 4]
    return np.all(cross >= 0.0, axis=1) | np.all(cross <= 0.0, axis=1)


def _outfield_mask(tracking: TrackingData, *, exclude_inferred_gk: bool = True) -> np.ndarray:
    m = np.zeros((tracking.n_frames, tracking.n_players), dtype=bool)
    for pm in tracking.players:
        if not (exclude_inferred_gk and pm.role_hint == "goalkeeper"):
            m[:, pm.slot_index] = True
    return m


def _apply_camera_polygon_replay(
    base_metric: TrackingData,
    ref_indices: np.ndarray,
    sc_polys: np.ndarray,
    sc_ball_x: np.ndarray,
    *,
    seed: int,
    stencil_radius: int = 1,
    exclude_inferred_gk: bool = True,
) -> tuple[TrackingData, float, dict[str, float]]:
    """Mask outfield players falling outside ball-x-anchored real SkillCorner trapezoids."""
    p_xy = base_metric.player_xy.astype(np.float64, copy=True)
    obs = base_metric.player_obs_status == ObservationStatus.OBSERVED
    eligible = obs & _outfield_mask(base_metric, exclude_inferred_gk=exclude_inferred_gk)
    rng = np.random.default_rng(seed)

    # Sample one real SkillCorner trapezoid per unique reference frame
    choices = rng.integers(0, len(sc_polys), size=len(ref_indices))
    dropped = np.zeros(p_xy.shape[:2], dtype=bool)
    applied = np.zeros(p_xy.shape[0], dtype=bool)

    ball_xy = base_metric.ball_xy.astype(np.float64, copy=False)
    ball_obs = base_metric.ball_obs_status == ObservationStatus.OBSERVED
    n_near_drop = 0
    n_near_elig = 0
    n_far_drop = 0
    n_far_elig = 0

    for t_ref, sc_i in zip(ref_indices, choices, strict=True):
        ti = int(t_ref)
        # Anchor x on G3 ball when observed; else mean observed outfield x at t_ref
        if ball_obs[ti]:
            anchor_x = float(ball_xy[ti, 0])
        elif eligible[ti].any():
            anchor_x = float(np.mean(p_xy[ti, eligible[ti], 0]))
        else:
            anchor_x = 0.0
        dx = anchor_x - float(sc_ball_x[sc_i])
        quad = sc_polys[sc_i].copy()
        quad[:, 0] += dx

        # Apply consistently across local {t-1, t, t+1} stencil (0.04 s camera motion ~0)
        lo = max(0, ti - stencil_radius)
        hi = min(base_metric.n_frames, ti + stencil_radius + 1)
        for tt in range(lo, hi):
            if applied[tt]:
                continue
            applied[tt] = True
            elig_t = np.flatnonzero(eligible[tt])
            if len(elig_t) == 0:
                continue
            inside = _points_in_convex_quad(p_xy[tt, elig_t], quad)
            out_slots = elig_t[~inside]
            dropped[tt, out_slots] = True
            if tt == ti:
                ys = p_xy[tt, elig_t, 1]
                near = ys < 0.0
                far = ~near
                n_near_elig += int(near.sum())
                n_far_elig += int(far.sum())
                n_near_drop += int((~inside & near).sum())
                n_far_drop += int((~inside & far).sum())

    # Evaluate empirical dropout strictly on ref_indices (matches comparison bases)
    ref_elig = int(eligible[ref_indices].sum())
    ref_drop = int(dropped[ref_indices].sum())
    emp_drop_pct = (ref_drop / ref_elig * 100.0) if ref_elig > 0 else 0.0
    p_xy[dropped] = np.nan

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
    side_stats = {
        "near_y_lt_0_drop_pct": (n_near_drop / n_near_elig * 100.0) if n_near_elig else 0.0,
        "far_y_ge_0_drop_pct": (n_far_drop / n_far_elig * 100.0) if n_far_elig else 0.0,
    }
    return degraded, emp_drop_pct, side_stats


def _find_matched_edge_threshold(
    base_metric: TrackingData,
    ref_indices: np.ndarray,
    target_drop_pct: float,
) -> float:
    """Bisection for `|y| > tau` threshold matching `target_drop_pct` on `ref_indices`."""
    p_xy = base_metric.player_xy[ref_indices]
    elig = (base_metric.player_obs_status[ref_indices] == ObservationStatus.OBSERVED) & (
        _outfield_mask(base_metric, exclude_inferred_gk=True)[ref_indices]
    )
    abs_y = np.abs(p_xy[..., 1][elig])
    lo, hi = 0.0, 35.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        drop_pct = float(np.mean(abs_y > mid) * 100.0)
        if drop_pct > target_drop_pct:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 3)


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _eval_clustering(
    model,
    fcols: list[str],
    ref_table: pd.DataFrame,
    ref_km: np.ndarray,
    ref_gm: np.ndarray,
    ref_ent: np.ndarray,
    deg_table: pd.DataFrame,
    deg_n_obs: np.ndarray,
) -> dict[str, float]:
    r_mat = ref_table.loc[:, fcols].to_numpy(dtype=np.float64)
    d_mat = deg_table.loc[:, fcols].to_numpy(dtype=np.float64)
    valid = np.isfinite(d_mat).all(axis=1) & np.isfinite(r_mat).all(axis=1)
    d_valid = deg_table.loc[valid].reset_index(drop=True)
    deg_km, deg_gm, deg_probs = model.predict(d_valid)
    is_err = (deg_gm != ref_gm[valid]).astype(np.int8)
    ent = predictive_entropy(deg_probs)
    mah = min_mahalanobis_distances(model, d_valid)
    miss = np.maximum(0.0, 10.0 - deg_n_obs[valid])
    return {
        "n_eval": float(valid.sum()),
        "error_rate_pct": float(is_err.mean() * 100.0),
        "kmeans_ari": float(adjusted_rand_score(ref_km[valid], deg_km)),
        "gmm_ari": float(adjusted_rand_score(ref_gm[valid], deg_gm)),
        "deg_gmm_mean_entropy": float(np.mean(ent)),
        "entropy_delta": float(np.mean(ent) - np.mean(ref_ent[valid])),
        "deg_mean_min_mahalanobis": float(np.mean(mah)),
        "auroc_entropy": _safe_auroc(is_err, ent),
        "auroc_mahalanobis": _safe_auroc(is_err, mah),
        "auroc_missing_count": _safe_auroc(is_err, miss),
    }


def _eval_role_metrics(
    ref_metric: TrackingData,
    deg_metric: TrackingData,
    template,
    ref_idx_by_team: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute centroid shift/bias (oriented & world y) and still-observed role flip rate."""
    dcs: list[np.ndarray] = []
    dc_world_ys: list[np.ndarray] = []
    n_cmp = 0
    n_flips = 0
    for team in ref_metric.teams:
        idx = ref_idx_by_team.get(team.team_id)
        if idx is None or len(idx) == 0:
            continue
        r_res = assign_roles(
            ref_metric, template, team.team_id, frame_indices=idx, exclude_inferred_gk=True
        )
        d_res = assign_roles(
            deg_metric, template, team.team_id, frame_indices=idx, exclude_inferred_gk=True
        )
        complete = (
            (r_res.n_observed == template.n_roles)
            & np.all(np.isfinite(r_res.centroid), axis=1)
            & np.all(np.isfinite(d_res.centroid), axis=1)
        )
        if not complete.any():
            continue
        dc = d_res.centroid[complete] - r_res.centroid[complete]
        dcs.append(dc)
        # Un-rotate Period 2 -x teams to recover true camera-frame world dy drift
        sign = np.ones(len(idx), dtype=np.float64)
        for p in np.unique(ref_metric.periods[idx]):
            if team.attacking_direction(int(p)).direction == "-x":
                sign[ref_metric.periods[idx] == p] = -1.0
        dc_world_ys.append(dc[:, 1] * sign[complete])
        r_role = r_res.slot_to_role[complete]
        d_role = d_res.slot_to_role[complete]
        both = (r_role >= 0) & (d_role >= 0)
        n_cmp += int(both.sum())
        n_flips += int((r_role[both] != d_role[both]).sum())
    all_dc = np.concatenate(dcs, axis=0)
    all_wy = np.concatenate(dc_world_ys, axis=0)
    norms = np.hypot(all_dc[:, 0], all_dc[:, 1])
    return {
        "dx_bias_m": float(np.mean(all_dc[:, 0])),
        "dy_bias_m": float(np.mean(all_dc[:, 1])),
        "dy_world_bias_m": float(np.mean(all_wy)),
        "dx_mae_m": float(np.mean(np.abs(all_dc[:, 0]))),
        "dy_mae_m": float(np.mean(np.abs(all_dc[:, 1]))),
        "dc_norm_mean_m": float(np.mean(norms)),
        "dc_norm_p95_m": float(np.percentile(norms, 95)),
        "role_flip_rate_pct": (n_flips / n_cmp * 100.0) if n_cmp > 0 else 0.0,
    }


def _summarize(vals: list[float], *, det: bool = False) -> dict[str, float | int]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if det or len(arr) == 1:
        return {"n": len(arr), "mean": mean, "std": 0.0, "ci95_half": 0.0}
    std = float(np.std(arr, ddof=1))
    half = float(student_t.ppf(0.975, df=len(arr) - 1) * std / np.sqrt(len(arr)))
    return {"n": len(arr), "mean": mean, "std": std, "ci95_half": half}


def main() -> None:
    t0 = time.perf_counter()
    print("Loading SkillCorner camera polygon pool (3 MIT-licensed matches)...")
    sc_polys, sc_ball_x, sc_counts = _load_sc_polygon_pool()
    print(f"Loaded {len(sc_polys):,} real broadcast polygons: {sc_counts}")

    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS)...")
    m1, ps1, df1 = _prepare_metrica(1)
    m2, ps2, df2 = _prepare_metrica(2)
    m3, _ps3, df3 = _prepare_metrica(3)

    # Fit frozen G1+G2 models (k=4, seed=42)
    train_df = pd.concat([df1, df2], ignore_index=True)
    variants: list[tuple[str, tuple[str, ...]]] = [
        ("full_raw", FEATURE_COLUMNS),
        ("shape_only", SHAPE_ONLY_COLUMNS),
    ]
    models = {}
    for v_name, cols in variants:
        ev = evaluate_cross_match(
            train_df, df3, k=K_CLUSTERS, feature_columns=cols, random_state=MODEL_SEED
        )
        models[v_name] = (ev.model, list(cols))

    # Fit frozen 10-role Hungarian template on G1+G2
    template = fit_role_template(
        [(m1, ps1), (m2, ps2)],
        n_roles=10,
        n_iters=15,
        step=STEP,
        require_active=True,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
        random_state=MODEL_SEED,
    )

    # Build compact G3 neighborhood (radius=1) matching Phases 4.5–7
    ref_idx_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in m3.teams:
        t_rows = df3[df3["team_id"] == team.team_id]
        orig_idx = np.asarray(
            [m3.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_idx_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)
    union_ref = np.unique(np.concatenate(all_needed))
    compact_base, _ = _extract_neighborhood_tracking(m3, union_ref, radius=1)
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(m3.frame_ids[i])) for i in idxs], dtype=np.intp
        )
        for tid, idxs in ref_idx_by_team.items()
    }
    compact_ref_union = np.unique(np.concatenate(list(compact_idx_by_team.values())))
    compact_metric = (
        compact_base
        if identify_coordinate_system(compact_base.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(compact_base, "metric_center", dtype=np.float64)
    )

    ref_table, _ = _extract_features_at_indices(
        compact_metric,
        compact_idx_by_team,
        min_players=MIN_PLAYERS_EVAL,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
    )
    ref_preds = {}
    for v_name, (model, _) in models.items():
        r_km, r_gm, r_probs = model.predict(ref_table)
        ref_preds[v_name] = (r_km, r_gm, predictive_entropy(r_probs))

    # 1. Real SkillCorner camera-polygon replay (5 seeds)
    print(f"\nRunning SkillCorner camera-polygon replay (seeds={list(SEEDS)})...")
    poly_runs: dict[str, list[dict[str, float]]] = {"full_raw": [], "shape_only": []}
    poly_role_runs: list[dict[str, float]] = []
    poly_drop_pcts: list[float] = []
    poly_near_pcts: list[float] = []
    poly_far_pcts: list[float] = []

    for s in SEEDS:
        deg_poly, emp_drop, side_s = _apply_camera_polygon_replay(
            compact_metric, compact_ref_union, sc_polys, sc_ball_x, seed=s, stencil_radius=1
        )
        poly_drop_pcts.append(emp_drop)
        poly_near_pcts.append(side_s["near_y_lt_0_drop_pct"])
        poly_far_pcts.append(side_s["far_y_ge_0_drop_pct"])
        deg_table, deg_n_obs = _extract_features_at_indices(
            deg_poly,
            compact_idx_by_team,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        for v_name, (model, fcols) in models.items():
            r_km, r_gm, r_ent = ref_preds[v_name]
            poly_runs[v_name].append(
                _eval_clustering(model, fcols, ref_table, r_km, r_gm, r_ent, deg_table, deg_n_obs)
            )
        poly_role_runs.append(
            _eval_role_metrics(compact_metric, deg_poly, template, compact_idx_by_team)
        )

    mean_poly_drop = float(np.mean(poly_drop_pcts))
    matched_p = mean_poly_drop / 100.0
    matched_tau = _find_matched_edge_threshold(compact_metric, compact_ref_union, mean_poly_drop)
    print(
        f"  camera_polygon drop = {mean_poly_drop:.2f}% "
        f"(near y<0: {np.mean(poly_near_pcts):.2f}%, far y>=0: {np.mean(poly_far_pcts):.2f}%)"
    )
    print(f"  matched random p={matched_p:.4f} | matched symmetric edge |y|>{matched_tau:.3f} m")

    # 2. Matched symmetric edge (|y| > matched_tau) — deterministic (1 run)
    edge_cond = DegradationCondition("edge_matched", "touchline_dropout", y_threshold_m=matched_tau)
    deg_edge, edge_drop = apply_degradation(
        compact_metric, edge_cond, seed=MODEL_SEED, exclude_inferred_gk=True
    )
    edge_table, edge_n_obs = _extract_features_at_indices(
        deg_edge,
        compact_idx_by_team,
        min_players=MIN_PLAYERS_EVAL,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
    )
    edge_res = {
        v_name: _eval_clustering(
            model, fcols, ref_table, *ref_preds[v_name], edge_table, edge_n_obs
        )
        for v_name, (model, fcols) in models.items()
    }
    edge_role = _eval_role_metrics(compact_metric, deg_edge, template, compact_idx_by_team)

    # 3. Matched random dropout (5 seeds)
    rand_cond = DegradationCondition("rand_matched", "random_dropout", dropout_prob=matched_p)
    rand_runs: dict[str, list[dict[str, float]]] = {"full_raw": [], "shape_only": []}
    rand_role_runs: list[dict[str, float]] = []
    rand_drop_pcts: list[float] = []
    for s in SEEDS:
        deg_rand, r_drop = apply_degradation(
            compact_metric, rand_cond, seed=s, exclude_inferred_gk=True
        )
        rand_drop_pcts.append(r_drop)
        r_table, r_n_obs = _extract_features_at_indices(
            deg_rand,
            compact_idx_by_team,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        for v_name, (model, fcols) in models.items():
            rand_runs[v_name].append(
                _eval_clustering(model, fcols, ref_table, *ref_preds[v_name], r_table, r_n_obs)
            )
        rand_role_runs.append(
            _eval_role_metrics(compact_metric, deg_rand, template, compact_idx_by_team)
        )

    c_keys = (
        "kmeans_ari",
        "gmm_ari",
        "deg_gmm_mean_entropy",
        "entropy_delta",
        "deg_mean_min_mahalanobis",
        "auroc_entropy",
        "auroc_mahalanobis",
        "auroc_missing_count",
        "error_rate_pct",
    )
    r_keys = (
        "dx_bias_m",
        "dy_bias_m",
        "dy_world_bias_m",
        "dx_mae_m",
        "dy_mae_m",
        "dc_norm_mean_m",
        "dc_norm_p95_m",
        "role_flip_rate_pct",
    )

    summary = {
        "camera_polygon": {
            "drop_pct": _summarize(poly_drop_pcts),
            "near_y_lt_0_drop_pct": _summarize(poly_near_pcts),
            "far_y_ge_0_drop_pct": _summarize(poly_far_pcts),
            "clustering": {
                v: {k: _summarize([r[k] for r in poly_runs[v]]) for k in c_keys}
                for v, _ in variants
            },
            "roles": {k: _summarize([r[k] for r in poly_role_runs]) for k in r_keys},
        },
        "edge_matched": {
            "y_threshold_m": matched_tau,
            "drop_pct": _summarize([edge_drop], det=True),
            "clustering": {
                v: {k: _summarize([edge_res[v][k]], det=True) for k in c_keys} for v, _ in variants
            },
            "roles": {k: _summarize([edge_role[k]], det=True) for k in r_keys},
        },
        "random_matched": {
            "dropout_prob": matched_p,
            "drop_pct": _summarize(rand_drop_pcts),
            "clustering": {
                v: {k: _summarize([r[k] for r in rand_runs[v]]) for k in c_keys}
                for v, _ in variants
            },
            "roles": {k: _summarize([r[k] for r in rand_role_runs]) for k in r_keys},
        },
    }

    def _f(d: dict[str, float | int], dec: int = 3, det: bool = False) -> str:
        return f"{d['mean']:.{dec}f}" if det else f"{d['mean']:.{dec}f} ± {d['std']:.{dec}f}"

    print("\n=== PHASE 8.5 CAMERA-POLYGON REPLAY VS MATCHED EDGE & RANDOM (G1+G2 -> G3) ===")
    for v_name, _ in variants:
        print(f"\n[{v_name}]")
        hdr = (
            f"{'condition':<16} {'drop%':>12} {'KM ARI':>14} {'GMM ARI':>14} "
            f"{'dH':>13} {'dM_min':>13} {'AUC(H)':>13} {'AUC(dM)':>13} {'AUC(ms)':>13}"
        )
        print(hdr)
        print("-" * len(hdr))
        for cname, is_det in (
            ("camera_polygon", False),
            ("edge_matched", True),
            ("random_matched", False),
        ):
            s_c = summary[cname]
            m = s_c["clustering"][v_name]
            print(
                f"{cname:<16} {_f(s_c['drop_pct'], 2, is_det):>12} "
                f"{_f(m['kmeans_ari'], 3, is_det):>14} {_f(m['gmm_ari'], 3, is_det):>14} "
                f"{_f(m['entropy_delta'], 3, is_det):>13} "
                f"{_f(m['deg_mean_min_mahalanobis'], 2, is_det):>13} "
                f"{_f(m['auroc_entropy'], 3, is_det):>13} "
                f"{_f(m['auroc_mahalanobis'], 3, is_det):>13} "
                f"{_f(m['auroc_missing_count'], 3, is_det):>13}"
            )

    print("\n[Hungarian 10-role stability & centroid bias]")
    rhdr = (
        f"{'condition':<16} {'dx_b':>12} {'dy_b':>12} {'dy_world':>12} "
        f"{'||dc||m':>13} {'p95':>13} {'flip%':>13}"
    )
    print(rhdr)
    print("-" * len(rhdr))
    for cname, is_det in (
        ("camera_polygon", False),
        ("edge_matched", True),
        ("random_matched", False),
    ):
        rm = summary[cname]["roles"]
        print(
            f"{cname:<16} {_f(rm['dx_bias_m'], 2, is_det):>12} "
            f"{_f(rm['dy_bias_m'], 2, is_det):>12} "
            f"{_f(rm['dy_world_bias_m'], 2, is_det):>12} "
            f"{_f(rm['dc_norm_mean_m'], 2, is_det):>13} "
            f"{_f(rm['dc_norm_p95_m'], 2, is_det):>13} "
            f"{_f(rm['role_flip_rate_pct'], 2, is_det):>13}"
        )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase8_camera_polygon_replay_g12_to_g3",
            "environment": platform.platform(),
            "model_seed": MODEL_SEED,
            "seeds": list(SEEDS),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "skillcorner_commit": "4340d274572876239c154c90bc507a9b3250a656",
            "skillcorner_polygon_counts": sc_counts,
            "total_polygons_in_pool": len(sc_polys),
            "matched_edge_y_threshold_m": matched_tau,
            "matched_random_prob": matched_p,
            "runtime_s": round(runtime_s, 2),
        },
        "summary": summary,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
