"""Phase 4.5: 3-match Leave-One-Match-Out (LOMO) & G1+G2 -> degraded G3 masking evaluation."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from tactiq.discovery import evaluate_cross_match
from tactiq.experiments import DegradationCondition, run_masking_benchmark
from tactiq.experiments.masking_benchmark import _apply_savgol_to_kinematics
from tactiq.features import FEATURE_COLUMNS, build_match_team_state_features
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase4_3match_results.json"
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")
SAVGOL_WINDOW = 11  # 0.44 s at 25 Hz
SAVGOL_POLYORDER = 2
K_CLUSTERS = 4
SEED = 42
STEP = 25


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


def main() -> None:
    t_start = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS) with SHA-256 verification...")
    _, df1_raw, df1_sav = _prepare_game(1)
    _, df2_raw, df2_sav = _prepare_game(2)
    m3, df3_raw, df3_sav = _prepare_game(3)

    row_counts = {
        "G1_raw": len(df1_raw),
        "G2_raw": len(df2_raw),
        "G3_raw": len(df3_raw),
        "G1_savgol": len(df1_sav),
        "G2_savgol": len(df2_sav),
        "G3_savgol": len(df3_sav),
    }
    print("1 Hz ACTIVE_ESTIMATED row counts:", row_counts)

    variants = [
        ("full_raw", FEATURE_COLUMNS, {1: df1_raw, 2: df2_raw, 3: df3_raw}, None),
        ("shape_only", SHAPE_ONLY_COLUMNS, {1: df1_raw, 2: df2_raw, 3: df3_raw}, None),
        ("full_savgol", FEATURE_COLUMNS, {1: df1_sav, 2: df2_sav, 3: df3_sav}, SAVGOL_WINDOW),
    ]

    lomo_splits = [
        ("G1+G2->G3", (1, 2), 3),
        ("G1+G3->G2", (1, 3), 2),
        ("G2+G3->G1", (2, 3), 1),
    ]

    conditions = [
        DegradationCondition("rand_0", "random_dropout", dropout_prob=0.0),
        DegradationCondition("rand_10", "random_dropout", dropout_prob=0.10),
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("rand_30", "random_dropout", dropout_prob=0.30),
        DegradationCondition("edge_26m", "touchline_dropout", y_threshold_m=26.0),
        DegradationCondition("edge_22m", "touchline_dropout", y_threshold_m=22.0),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        DegradationCondition("noise_0.5m", "gaussian_noise", noise_sigma_m=0.5),
        DegradationCondition("noise_1.0m", "gaussian_noise", noise_sigma_m=1.0),
        DegradationCondition("noise_2.0m", "gaussian_noise", noise_sigma_m=2.0),
    ]

    lomo_results: dict[str, list[dict[str, object]]] = {}
    masking_results: dict[str, list[dict[str, object]]] = {}

    for v_name, cols, dfs, win in variants:
        print(f"\n=== VARIANT: {v_name} (n_feat={len(cols)}) ===")
        lomo_entries = []
        g12_model = None
        for split_name, train_ids, test_id in lomo_splits:
            tr_df = pd.concat([dfs[i] for i in train_ids], ignore_index=True)
            te_df = dfs[test_id]
            ev = evaluate_cross_match(
                tr_df, te_df, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
            )
            if split_name == "G1+G2->G3":
                g12_model = ev.model
            entry = {
                "split": split_name,
                "n_train": ev.n_train,
                "n_test": ev.n_test,
                "train_kmeans_silhouette": ev.train_kmeans_silhouette,
                "test_kmeans_silhouette": ev.test_kmeans_silhouette,
                "train_gmm_bic": ev.train_gmm_bic,
                "train_gmm_silhouette": ev.train_gmm_silhouette,
                "test_gmm_silhouette": ev.test_gmm_silhouette,
                "train_gmm_mean_entropy": ev.train_gmm_mean_entropy,
                "test_gmm_mean_entropy": ev.test_gmm_mean_entropy,
                "train_kmeans_occupancy_pct": list(ev.train_kmeans_occupancy_pct),
                "test_kmeans_occupancy_pct": list(ev.test_kmeans_occupancy_pct),
                "train_gmm_occupancy_pct": list(ev.train_gmm_occupancy_pct),
                "test_gmm_occupancy_pct": list(ev.test_gmm_occupancy_pct),
            }
            lomo_entries.append(entry)
            print(
                f"  LOMO {split_name}: KM sil {ev.train_kmeans_silhouette:.3f}->{ev.test_kmeans_silhouette:.3f} | "
                f"GMM sil {ev.train_gmm_silhouette:.3f}->{ev.test_gmm_silhouette:.3f} | "
                f"H {ev.train_gmm_mean_entropy:.3f}->{ev.test_gmm_mean_entropy:.3f}"
            )
        lomo_results[v_name] = lomo_entries

        assert g12_model is not None
        rows = run_masking_benchmark(
            m3,
            g12_model,
            dfs[3],
            conditions,
            min_players_eval=3,
            savgol_window=win,
            savgol_polyorder=SAVGOL_POLYORDER,
            seed=SEED,
        )
        masking_results[v_name] = [asdict(r) for r in rows]
        hdr = (
            f"  {'cond':<11} {'drop%':>6} {'cov%':>6} {'KM_ARI':>6} {'GM_ARI':>6} "
            f"{'H_deg':>6} {'dH':>6} {'dM_min':>6} {'ddM':>6} {'MAE_W':>6} {'b_W':>6} {'MAE_S':>6}"
        )
        print(hdr)
        for r in rows:
            mae_s = r.shape_mae.get("mean_team_speed", float("nan"))
            print(
                f"  {r.condition:<11} {r.empirical_dropout_pct:6.1f} {r.coverage_pct:6.1f} "
                f"{r.kmeans_ari:6.3f} {r.gmm_ari:6.3f} "
                f"{r.deg_gmm_mean_entropy:6.3f} {r.entropy_delta:+6.3f} "
                f"{r.deg_mean_min_mahalanobis:6.2f} {r.mahalanobis_delta:+6.2f} "
                f"{r.shape_mae['width_trimmed']:6.2f} {r.shape_bias['width_trimmed']:+6.2f} "
                f"{mae_s:6.2f}"
            )

    runtime_s = time.perf_counter() - t_start
    payload = {
        "metadata": {
            "experiment": "phase4_3match_lomo_and_g12_to_g3_masking",
            "environment": platform.platform(),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "seed": SEED,
            "savgol_window": SAVGOL_WINDOW,
            "savgol_polyorder": SAVGOL_POLYORDER,
            "min_players_eval": 3,
            "row_counts": row_counts,
            "runtime_s": round(runtime_s, 2),
        },
        "lomo": lomo_results,
        "masking_g12_to_g3": masking_results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
