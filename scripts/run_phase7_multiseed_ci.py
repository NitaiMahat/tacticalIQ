"""Phase 7: Multi-seed variance & 95% CI benchmark (G1+G2 -> unseen G3 EPTS).

Measures stochastic degradation-seed variance across 5 seeds ([42, 43, 44, 45, 46])
using the exact same frozen G1+G2 models (random_state=42), feature definitions,
degradation operators, and 10-role Hungarian template as Phases 4.5, 5, and 6.
Deterministic touchline/edge dropout conditions are reported alongside once with
explicit zero-variance metadata for direct comparison.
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
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.roles import evaluate_centroid_and_role_stability, fit_role_template

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase7_multiseed_ci.json"

MODEL_SEED = 42
SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
K_CLUSTERS = 4
STEP = 25
MIN_PLAYERS_EVAL = 3
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")

CLUSTER_METRICS = (
    "empirical_dropout_pct",
    "kmeans_ari",
    "gmm_ari",
    "deg_gmm_mean_entropy",
    "deg_mean_min_mahalanobis",
    "auroc_entropy",
    "auroc_mahalanobis",
    "auroc_missing_count",
    "error_rate_pct",
)
ROLE_METRICS = (
    "empirical_dropout_pct",
    "dc_norm_mean_m",
    "dc_norm_p95_m",
    "dx_bias_m",
    "dy_bias_m",
    "dy_mae_m",
    "role_flip_rate_pct",
)


def _prepare_game(game_num: int):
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


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _summarize(values: list[float], *, is_deterministic: bool) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = len(finite)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "ci95_half": None,
            "ci95_low": None,
            "ci95_high": None,
            "min": None,
            "max": None,
        }
    mean = float(np.mean(finite))
    if is_deterministic or n == 1:
        return {
            "n": n,
            "mean": mean,
            "std": 0.0 if is_deterministic else None,
            "ci95_half": 0.0 if is_deterministic else None,
            "ci95_low": mean if is_deterministic else None,
            "ci95_high": mean if is_deterministic else None,
            "min": mean,
            "max": mean,
        }
    std = float(np.std(finite, ddof=1))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    half = t_crit * std / float(np.sqrt(n))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_half": half,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _evaluate_model_on_table(
    model,
    feature_cols: list[str],
    ref_table: pd.DataFrame,
    ref_km: np.ndarray,
    ref_gm: np.ndarray,
    deg_table: pd.DataFrame,
    deg_n_obs: np.ndarray,
    emp_drop: float,
) -> dict[str, float]:
    ref_mat = ref_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
    deg_mat = deg_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
    valid = np.isfinite(deg_mat).all(axis=1) & np.isfinite(ref_mat).all(axis=1)
    deg_valid_df = deg_table.loc[valid].reset_index(drop=True)

    deg_km, deg_gm, deg_probs = model.predict(deg_valid_df)
    r_km = ref_km[valid]
    r_gm = ref_gm[valid]
    is_error = (deg_gm != r_gm).astype(np.int8)

    entropy_scores = predictive_entropy(deg_probs)
    mahal_scores = min_mahalanobis_distances(model, deg_valid_df)
    missing_scores = np.maximum(0.0, 10.0 - deg_n_obs[valid])

    return {
        "empirical_dropout_pct": float(emp_drop),
        "n_evaluated": float(valid.sum()),
        "error_rate_pct": float(is_error.mean() * 100.0),
        "kmeans_ari": float(adjusted_rand_score(r_km, deg_km)),
        "gmm_ari": float(adjusted_rand_score(r_gm, deg_gm)),
        "deg_gmm_mean_entropy": float(np.mean(entropy_scores)),
        "deg_mean_min_mahalanobis": float(np.mean(mahal_scores)),
        "auroc_entropy": _safe_auroc(is_error, entropy_scores),
        "auroc_mahalanobis": _safe_auroc(is_error, mahal_scores),
        "auroc_missing_count": _safe_auroc(is_error, missing_scores),
    }


def _verify_seed42_consistency(
    cluster_raw: dict[str, dict[str, list[dict[str, float]]]],
    role_raw: dict[str, list[dict[str, float]]],
) -> dict[str, float]:
    """Compare seed=42 entries against saved Phase 4.5, 5, and 6 JSONs if present."""
    checks: dict[str, float] = {}
    p4 = ROOT / "reports/phase4_3match_results.json"
    if p4.exists():
        d4 = json.loads(p4.read_text(encoding="utf-8"))
        max_diff = 0.0
        for v_name in ("full_raw", "shape_only"):
            by_c = {r["condition"]: r for r in d4["masking_g12_to_g3"][v_name]}
            for cond, seed_rows in cluster_raw[v_name].items():
                r0 = seed_rows[0]
                ref = by_c[cond]
                max_diff = max(
                    max_diff,
                    abs(r0["kmeans_ari"] - ref["kmeans_ari"]),
                    abs(r0["gmm_ari"] - ref["gmm_ari"]),
                    abs(r0["deg_gmm_mean_entropy"] - ref["deg_gmm_mean_entropy"]),
                    abs(r0["deg_mean_min_mahalanobis"] - ref["deg_mean_min_mahalanobis"]),
                )
        checks["max_abs_diff_vs_phase4_5"] = max_diff

    p5 = ROOT / "reports/phase5_ood_auroc.json"
    if p5.exists():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        by_key = {(r["variant"], r["condition"]): r for r in d5["results"]}
        max_diff = 0.0
        for v_name in ("full_raw", "shape_only"):
            for cond, seed_rows in cluster_raw[v_name].items():
                if (v_name, cond) not in by_key:
                    continue
                r0 = seed_rows[0]
                ref = by_key[(v_name, cond)]
                max_diff = max(
                    max_diff,
                    abs(r0["auroc_entropy"] - ref["auroc_entropy"]),
                    abs(r0["auroc_mahalanobis"] - ref["auroc_mahalanobis"]),
                    abs(r0["auroc_missing_count"] - ref["auroc_missing_count"]),
                )
        checks["max_abs_diff_vs_phase5"] = max_diff

    p6 = ROOT / "reports/phase6_role_bias_results.json"
    if p6.exists():
        d6 = json.loads(p6.read_text(encoding="utf-8"))
        by_c = {r["condition"]: r for r in d6["results"]}
        max_diff = 0.0
        for cond, seed_rows in role_raw.items():
            r0 = seed_rows[0]
            ref = by_c[cond]
            max_diff = max(
                max_diff,
                abs(r0["dc_norm_mean_m"] - ref["dc_norm_mean_m"]),
                abs(r0["dc_norm_p95_m"] - ref["dc_norm_p95_m"]),
                abs(r0["role_flip_rate_pct"] - ref["role_flip_rate_pct"]),
            )
        checks["max_abs_diff_vs_phase6"] = max_diff
    return checks


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS) with SHA-256 verification...")
    m1, ps1, df1 = _prepare_game(1)
    m2, ps2, df2 = _prepare_game(2)
    m3, ps3, df3 = _prepare_game(3)

    # Fit frozen G1+G2 models (seed=42, identical to Phases 4.5 & 5)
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

    # Build compact G3 neighborhood once (identical to run_masking_benchmark radius=1)
    ref_indices_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in m3.teams:
        t_rows = df3[df3["team_id"] == team.team_id]
        if len(t_rows) == 0:
            continue
        orig_idx = np.asarray(
            [m3.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_indices_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)

    union_ref = np.unique(np.concatenate(all_needed))
    compact_base, _ = _extract_neighborhood_tracking(m3, union_ref, radius=1)
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(m3.frame_ids[i])) for i in idxs],
            dtype=np.intp,
        )
        for tid, idxs in ref_indices_by_team.items()
    }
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
        ref_km, ref_gm, _ = model.predict(ref_table)
        ref_preds[v_name] = (ref_km, ref_gm)

    # Conditions: stochastic (5 seeds) + deterministic touchline edges (1 run)
    stoch_cluster_conds = [
        DegradationCondition("rand_10", "random_dropout", dropout_prob=0.10),
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("rand_30", "random_dropout", dropout_prob=0.30),
        DegradationCondition("noise_0.5m", "gaussian_noise", noise_sigma_m=0.5),
        DegradationCondition("noise_1.0m", "gaussian_noise", noise_sigma_m=1.0),
        DegradationCondition("noise_2.0m", "gaussian_noise", noise_sigma_m=2.0),
    ]
    det_cluster_conds = [
        DegradationCondition("edge_26m", "touchline_dropout", y_threshold_m=26.0),
        DegradationCondition("edge_22m", "touchline_dropout", y_threshold_m=22.0),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
    ]

    cluster_raw: dict[str, dict[str, list[dict[str, float]]]] = {
        v_name: {} for v_name, _ in variants
    }
    print(f"\nRunning clustering & OOD multi-seed benchmark (seeds={list(SEEDS)})...")
    for cond in stoch_cluster_conds + det_cluster_conds:
        run_seeds = (MODEL_SEED,) if cond.kind == "touchline_dropout" else SEEDS
        for v_name, _ in variants:
            cluster_raw[v_name][cond.name] = []
        for s in run_seeds:
            degraded, emp_drop = apply_degradation(
                compact_metric, cond, seed=s, exclude_inferred_gk=True
            )
            deg_table, deg_n_obs = _extract_features_at_indices(
                degraded,
                compact_idx_by_team,
                min_players=MIN_PLAYERS_EVAL,
                exclude_inferred_gk=True,
                orient_attack_direction=True,
            )
            for v_name, (model, fcols) in models.items():
                ref_km, ref_gm = ref_preds[v_name]
                rec = _evaluate_model_on_table(
                    model, fcols, ref_table, ref_km, ref_gm, deg_table, deg_n_obs, emp_drop
                )
                rec["seed"] = float(s)
                cluster_raw[v_name][cond.name].append(rec)
        print(
            f"  completed {cond.name:<11} ({len(run_seeds)} seed{'s' if len(run_seeds) > 1 else ''})"
        )

    # Role matching & centroid bias (fit frozen template on G1+G2 with seed=42)
    print("\nFitting frozen 10-role Hungarian template on G1+G2 (seed=42)...")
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
    sub_idx = np.arange(0, m3.n_frames, STEP, dtype=np.intp)
    active_idx = sub_idx[ps3.states[sub_idx] == 3]  # PlayState.ACTIVE_ESTIMATED
    role_ref_idx = {t.team_id: active_idx for t in m3.teams}

    stoch_role_conds = [
        DegradationCondition("rand_10", "random_dropout", dropout_prob=0.10),
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("rand_30", "random_dropout", dropout_prob=0.30),
    ]
    det_role_conds = det_cluster_conds

    role_raw: dict[str, list[dict[str, float]]] = {}
    print(f"Running role stability benchmark on full G3 (seeds={list(SEEDS)})...")
    for cond in stoch_role_conds:
        role_raw[cond.name] = []
        for s in SEEDS:
            r = evaluate_centroid_and_role_stability(m3, template, role_ref_idx, [cond], seed=s)[0]
            role_raw[cond.name].append(
                {
                    "seed": float(s),
                    "empirical_dropout_pct": r.empirical_dropout_pct,
                    "dc_norm_mean_m": r.dc_norm_mean_m,
                    "dc_norm_p95_m": r.dc_norm_p95_m,
                    "dx_bias_m": r.dx_bias_m,
                    "dy_bias_m": r.dy_bias_m,
                    "dy_mae_m": r.dy_mae_m,
                    "role_flip_rate_pct": r.role_flip_rate_pct,
                }
            )
    det_role_rows = evaluate_centroid_and_role_stability(
        m3, template, role_ref_idx, det_role_conds, seed=MODEL_SEED
    )
    for r in det_role_rows:
        role_raw[r.condition] = [
            {
                "seed": float(MODEL_SEED),
                "empirical_dropout_pct": r.empirical_dropout_pct,
                "dc_norm_mean_m": r.dc_norm_mean_m,
                "dc_norm_p95_m": r.dc_norm_p95_m,
                "dx_bias_m": r.dx_bias_m,
                "dy_bias_m": r.dy_bias_m,
                "dy_mae_m": r.dy_mae_m,
                "role_flip_rate_pct": r.role_flip_rate_pct,
            }
        ]

    # Summarize mean, std, and 95% Student-t CI
    cluster_summary: dict[str, dict[str, dict[str, object]]] = {}
    for v_name, _ in variants:
        cluster_summary[v_name] = {}
        for cond in stoch_cluster_conds + det_cluster_conds:
            is_det = cond.kind == "touchline_dropout"
            s_rows = cluster_raw[v_name][cond.name]
            cluster_summary[v_name][cond.name] = {
                "kind": cond.kind,
                "is_deterministic": is_det,
                "n_seeds": len(s_rows),
                "metrics": {
                    m: _summarize([r[m] for r in s_rows], is_deterministic=is_det)
                    for m in CLUSTER_METRICS
                },
            }

    role_summary: dict[str, dict[str, object]] = {}
    for cond in stoch_role_conds + det_role_conds:
        is_det = cond.kind == "touchline_dropout"
        s_rows = role_raw[cond.name]
        role_summary[cond.name] = {
            "kind": cond.kind,
            "is_deterministic": is_det,
            "n_seeds": len(s_rows),
            "metrics": {
                m: _summarize([r[m] for r in s_rows], is_deterministic=is_det) for m in ROLE_METRICS
            },
        }

    # Verify seed=42 exact consistency against saved Phase 4.5, 5, and 6 results
    consistency = _verify_seed42_consistency(cluster_raw, role_raw)
    print("\nSeed=42 consistency checks vs saved Phase 4.5 / 5 / 6 JSONs:")
    for k, v in consistency.items():
        print(f"  {k}: {v:.2e}")

    # Formal separation checks for headline gaps (edge_22m vs rand_30)
    def _gap_check(det_val: float, stoch_vals: list[float]) -> dict[str, float | bool]:
        arr = np.asarray(stoch_vals, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        t_crit = float(student_t.ppf(0.975, df=len(arr) - 1))
        half = t_crit * std / float(np.sqrt(len(arr)))
        return {
            "edge_22m": det_val,
            "rand_30_mean": mean,
            "rand_30_std": std,
            "rand_30_ci95_low": mean - half,
            "rand_30_ci95_high": mean + half,
            "gap_edge_minus_rand_mean": det_val - mean,
            "gap_in_std": (det_val - mean) / std if std > 0 else float("inf"),
            "outside_ci95": bool((det_val < mean - half) or (det_val > mean + half)),
        }

    headline_gaps = {
        "km_ari_full_raw_edge22_vs_rand30": _gap_check(
            cluster_raw["full_raw"]["edge_22m"][0]["kmeans_ari"],
            [r["kmeans_ari"] for r in cluster_raw["full_raw"]["rand_30"]],
        ),
        "km_ari_shape_only_edge22_vs_rand30": _gap_check(
            cluster_raw["shape_only"]["edge_22m"][0]["kmeans_ari"],
            [r["kmeans_ari"] for r in cluster_raw["shape_only"]["rand_30"]],
        ),
        "gmm_ari_full_raw_edge22_vs_rand30": _gap_check(
            cluster_raw["full_raw"]["edge_22m"][0]["gmm_ari"],
            [r["gmm_ari"] for r in cluster_raw["full_raw"]["rand_30"]],
        ),
        "gmm_ari_shape_only_edge22_vs_rand30": _gap_check(
            cluster_raw["shape_only"]["edge_22m"][0]["gmm_ari"],
            [r["gmm_ari"] for r in cluster_raw["shape_only"]["rand_30"]],
        ),
        "role_flip_edge22_vs_rand30": _gap_check(
            role_raw["edge_22m"][0]["role_flip_rate_pct"],
            [r["role_flip_rate_pct"] for r in role_raw["rand_30"]],
        ),
        "dc_norm_mean_edge22_vs_rand30": _gap_check(
            role_raw["edge_22m"][0]["dc_norm_mean_m"],
            [r["dc_norm_mean_m"] for r in role_raw["rand_30"]],
        ),
        "dc_norm_p95_edge22_vs_rand30": _gap_check(
            role_raw["edge_22m"][0]["dc_norm_p95_m"],
            [r["dc_norm_p95_m"] for r in role_raw["rand_30"]],
        ),
    }

    # Print compact summary tables
    def _fmt(d: dict[str, float | int | None], dec: int = 3, is_det: bool = False) -> str:
        if d["mean"] is None:
            return "n/a"
        if is_det:
            return f"{d['mean']:.{dec}f} (det)"
        return f"{d['mean']:.{dec}f} ± {d['std']:.{dec}f}"

    for v_name, _ in variants:
        print(f"\n=== CLUSTERING & OOD MULTI-SEED SUMMARY: {v_name} (n=5 seeds; det=1) ===")
        hdr = (
            f"{'cond':<11} {'KM ARI':>16} {'GMM ARI':>16} {'H_deg':>15} "
            f"{'dM_min':>15} {'AUROC(H)':>15} {'AUROC(dM)':>15} {'AUROC(ms)':>15}"
        )
        print(hdr)
        print("-" * len(hdr))
        for cond in stoch_cluster_conds + det_cluster_conds:
            entry = cluster_summary[v_name][cond.name]
            is_det = bool(entry["is_deterministic"])
            m = entry["metrics"]
            print(
                f"{cond.name:<11} "
                f"{_fmt(m['kmeans_ari'], 3, is_det):>16} "
                f"{_fmt(m['gmm_ari'], 3, is_det):>16} "
                f"{_fmt(m['deg_gmm_mean_entropy'], 3, is_det):>15} "
                f"{_fmt(m['deg_mean_min_mahalanobis'], 2, is_det):>15} "
                f"{_fmt(m['auroc_entropy'], 3, is_det):>15} "
                f"{_fmt(m['auroc_mahalanobis'], 3, is_det):>15} "
                f"{_fmt(m['auroc_missing_count'], 3, is_det):>15}"
            )

    print("\n=== ROLE STABILITY MULTI-SEED SUMMARY (G1+G2 -> G3, n=5 seeds; det=1) ===")
    rhdr = (
        f"{'cond':<10} {'drop%':>14} {'||dc|| mean (m)':>17} {'||dc|| p95 (m)':>17} {'flip %':>17}"
    )
    print(rhdr)
    print("-" * len(rhdr))
    for cond in stoch_role_conds + det_role_conds:
        entry = role_summary[cond.name]
        is_det = bool(entry["is_deterministic"])
        m = entry["metrics"]
        print(
            f"{cond.name:<10} "
            f"{_fmt(m['empirical_dropout_pct'], 2, is_det):>14} "
            f"{_fmt(m['dc_norm_mean_m'], 2, is_det):>17} "
            f"{_fmt(m['dc_norm_p95_m'], 2, is_det):>17} "
            f"{_fmt(m['role_flip_rate_pct'], 2, is_det):>17}"
        )

    print("\n=== HEADLINE GAP CHECKS (edge_22m vs rand_30 95% Student-t CI) ===")
    for k, g in headline_gaps.items():
        print(
            f"  {k:<38}: edge={g['edge_22m']:.3f} vs "
            f"rand_30={g['rand_30_mean']:.3f} ± {g['rand_30_std']:.3f} "
            f"[95% CI {g['rand_30_ci95_low']:.3f}, {g['rand_30_ci95_high']:.3f}] | "
            f"gap={g['gap_edge_minus_rand_mean']:+.3f} ({g['gap_in_std']:+.1f} SD) | "
            f"outside_ci95={g['outside_ci95']}"
        )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase7_multiseed_variance_and_ci_g12_to_g3",
            "environment": platform.platform(),
            "model_seed": MODEL_SEED,
            "degradation_seeds": list(SEEDS),
            "n_stochastic_seeds": len(SEEDS),
            "ci_method": "student_t_95_df4",
            "t_crit_df4": float(student_t.ppf(0.975, df=len(SEEDS) - 1)),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "min_players_eval": MIN_PLAYERS_EVAL,
            "template_n_train_frames": template.n_train_frames,
            "template_n_iters": template.n_iters_run,
            "seed42_consistency_checks": consistency,
            "runtime_s": round(runtime_s, 2),
        },
        "headline_gaps_edge22_vs_rand30": headline_gaps,
        "clustering_ood_summary": cluster_summary,
        "role_stability_summary": role_summary,
        "clustering_ood_per_seed": cluster_raw,
        "role_stability_per_seed": role_raw,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
