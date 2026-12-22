"""Phase 5: Frame-level GMM error-detection AUROC benchmark (G1+G2 -> degraded G3 EPTS)."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.experiments.masking_benchmark import (
    _apply_savgol_to_kinematics,
    _extract_features_at_indices,
    _extract_neighborhood_tracking,
)
from tactiq.features import FEATURE_COLUMNS, build_match_team_state_features
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase5_ood_auroc.json"
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")
SAVGOL_WINDOW = 11  # 0.44 s at 25 Hz
SAVGOL_POLYORDER = 2
K_CLUSTERS = 4
SEED = 42
STEP = 25
MIN_PLAYERS_EVAL = 3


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


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return ROC-AUC or NaN if y_true contains fewer than two classes."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def _evaluate_variant_auroc(
    variant_name: str,
    cols: tuple[str, ...],
    train_df: pd.DataFrame,
    test_match,
    test_df: pd.DataFrame,
    conditions: list[DegradationCondition],
    *,
    savgol_window: int | None,
) -> list[dict[str, object]]:
    ev = evaluate_cross_match(
        train_df, test_df, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
    )
    model = ev.model
    feature_cols = list(cols)

    # Extract compact neighborhood once matching run_masking_benchmark exactly
    ref_indices_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in test_match.teams:
        t_rows = test_df[test_df["team_id"] == team.team_id]
        if len(t_rows) == 0:
            continue
        orig_idx = np.asarray(
            [test_match.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_indices_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)

    radius = (savgol_window // 2 + 1) if savgol_window is not None else 1
    union_ref = np.unique(np.concatenate(all_needed))
    compact_base, _ = _extract_neighborhood_tracking(test_match, union_ref, radius=radius)
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(test_match.frame_ids[i])) for i in idxs],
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
        savgol_window=savgol_window,
        savgol_polyorder=SAVGOL_POLYORDER,
    )
    _, ref_gm, _ = model.predict(ref_table)
    ref_mat = ref_table.loc[:, feature_cols].to_numpy(dtype=np.float64)

    rows: list[dict[str, object]] = []
    for cond in conditions:
        degraded, emp_drop = apply_degradation(
            compact_metric, cond, seed=SEED, exclude_inferred_gk=True
        )
        deg_table, deg_n_obs = _extract_features_at_indices(
            degraded,
            compact_idx_by_team,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
            savgol_window=savgol_window,
            savgol_polyorder=SAVGOL_POLYORDER,
        )
        deg_mat = deg_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
        valid = np.isfinite(deg_mat).all(axis=1) & np.isfinite(ref_mat).all(axis=1)

        deg_valid_df = deg_table.loc[valid].reset_index(drop=True)
        _, deg_gm, deg_probs = model.predict(deg_valid_df)
        is_error = (deg_gm != ref_gm[valid]).astype(np.int8)

        entropy_scores = predictive_entropy(deg_probs)
        mahal_scores = min_mahalanobis_distances(model, deg_valid_df)
        missing_scores = np.maximum(0.0, 10.0 - deg_n_obs[valid])

        rows.append(
            {
                "variant": variant_name,
                "condition": cond.name,
                "empirical_dropout_pct": round(emp_drop, 4),
                "n_evaluated": int(valid.sum()),
                "n_errors": int(is_error.sum()),
                "error_rate_pct": float(is_error.mean() * 100.0),
                "auroc_entropy": _safe_auroc(is_error, entropy_scores),
                "auroc_mahalanobis": _safe_auroc(is_error, mahal_scores),
                "auroc_missing_count": _safe_auroc(is_error, missing_scores),
                "mean_entropy_correct": (
                    float(entropy_scores[is_error == 0].mean()) if (is_error == 0).any() else None
                ),
                "mean_entropy_error": (
                    float(entropy_scores[is_error == 1].mean()) if (is_error == 1).any() else None
                ),
                "mean_mahal_correct": (
                    float(mahal_scores[is_error == 0].mean()) if (is_error == 0).any() else None
                ),
                "mean_mahal_error": (
                    float(mahal_scores[is_error == 1].mean()) if (is_error == 1).any() else None
                ),
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS) with SHA-256 verification...")
    _, df1_raw, df1_sav = _prepare_game(1)
    _, df2_raw, df2_sav = _prepare_game(2)
    m3, df3_raw, df3_sav = _prepare_game(3)

    conditions = [
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        DegradationCondition("noise_0.5m", "gaussian_noise", noise_sigma_m=0.5),
        DegradationCondition("noise_1.0m", "gaussian_noise", noise_sigma_m=1.0),
        DegradationCondition("noise_2.0m", "gaussian_noise", noise_sigma_m=2.0),
    ]

    variants = [
        ("full_raw", FEATURE_COLUMNS, df1_raw, df2_raw, df3_raw, None),
        ("shape_only", SHAPE_ONLY_COLUMNS, df1_raw, df2_raw, df3_raw, None),
        ("full_savgol", FEATURE_COLUMNS, df1_sav, df2_sav, df3_sav, SAVGOL_WINDOW),
    ]

    all_rows: list[dict[str, object]] = []
    for v_name, cols, d1, d2, d3, win in variants:
        train_df = pd.concat([d1, d2], ignore_index=True)
        rows = _evaluate_variant_auroc(
            v_name, cols, train_df, m3, d3, conditions, savgol_window=win
        )
        all_rows.extend(rows)

    runtime_s = time.perf_counter() - t0
    hdr = (
        f"{'condition':<11} {'variant':<12} {'n_eval':>6} {'err%':>6} "
        f"{'AUROC(H)':>9} {'AUROC(dM)':>10} {'AUROC(miss)':>12}"
    )
    print("\n=== PHASE 5 FRAME-LEVEL GMM ERROR-DETECTION AUROC (G1+G2 -> DEGRADED G3) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in all_rows:
        print(
            f"{r['condition']:<11} {r['variant']:<12} {r['n_evaluated']:6d} {r['error_rate_pct']:6.1f} "
            f"{r['auroc_entropy']:9.3f} {r['auroc_mahalanobis']:10.3f} {r['auroc_missing_count']:12.3f}"
        )

    payload = {
        "metadata": {
            "experiment": "phase5_gmm_error_detection_auroc_g12_to_g3",
            "environment": platform.platform(),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "seed": SEED,
            "savgol_window": SAVGOL_WINDOW,
            "savgol_polyorder": SAVGOL_POLYORDER,
            "min_players_eval": MIN_PLAYERS_EVAL,
            "target": "is_error = (gmm_pred_degraded != gmm_pred_reference)",
            "detectors": [
                "predictive_entropy H (nats)",
                "min_mahalanobis_distance dM_min (standardized GMM space)",
                "missing_count = max(0, 10 - n_observed)",
            ],
            "runtime_s": round(runtime_s, 2),
        },
        "results": all_rows,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
