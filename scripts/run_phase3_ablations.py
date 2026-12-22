"""Phase 3.5 feature-set ablations: full_raw vs shape_only vs full_savgol (G1 k=4 -> G2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tactiq.discovery import evaluate_cross_match
from tactiq.experiments import DegradationCondition, run_masking_benchmark
from tactiq.experiments.masking_benchmark import _apply_savgol_to_kinematics
from tactiq.features import FEATURE_COLUMNS, build_match_team_state_features
from tactiq.loading import load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")
SAVGOL_WINDOW = 11  # 0.44 s at 25 Hz
SAVGOL_POLYORDER = 2


def _prepare_match(game_num: int, step: int = 25):
    match = load_metrica_match(
        ROOT / f"data/raw/metrica/game_{game_num}", match_id=f"metrica_game_{game_num}"
    )
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin_raw = compute_kinematics(match)
    kin_savgol = _apply_savgol_to_kinematics(
        kin_raw, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLYORDER
    )
    flags = compute_quality_flags(match, kin_raw)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    df_raw = build_match_team_state_features(match, shapes, kin_raw, flags, ps, step=step)
    df_savgol = build_match_team_state_features(match, shapes, kin_savgol, flags, ps, step=step)
    return match, df_raw, df_savgol


def main() -> None:
    print(
        f"Loading Metrica Games 1 & 2 (SavGol velocity smoothing: "
        f"window_length={SAVGOL_WINDOW} [{SAVGOL_WINDOW * 0.04:.2f} s], polyorder={SAVGOL_POLYORDER})..."
    )
    _, df1_raw, df1_sav = _prepare_match(1, step=25)
    m2, df2_raw, df2_sav = _prepare_match(2, step=25)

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

    variants = [
        ("full_raw", FEATURE_COLUMNS, df1_raw, df2_raw, None),
        ("shape_only", SHAPE_ONLY_COLUMNS, df1_raw, df2_raw, None),
        ("full_savgol", FEATURE_COLUMNS, df1_sav, df2_sav, SAVGOL_WINDOW),
    ]

    all_results: dict[str, dict[str, object]] = {}
    for name, cols, d1, d2, win in variants:
        ev = evaluate_cross_match(d1, d2, k=4, feature_columns=cols, random_state=42)
        rows = run_masking_benchmark(
            m2,
            ev.model,
            d2,
            conditions,
            min_players_eval=3,
            savgol_window=win,
            savgol_polyorder=SAVGOL_POLYORDER,
            seed=42,
        )
        all_results[name] = {r.condition: r for r in rows}
        print(
            f"\n=== VARIANT: {name} (n_feat={len(cols)}, G1->G2 KM sil={ev.train_kmeans_silhouette:.3f}/{ev.test_kmeans_silhouette:.3f}) ==="
        )
        hdr = (
            f"{'cond':<11} {'drop%':>6} {'n_obs':>5} {'cov%':>6} {'KM_ARI':>6} {'GM_ARI':>6} "
            f"{'H_deg':>6} {'dH':>6} {'dM_min':>6} {'ddM':>6} {'MAE_S':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            mae_s = r.shape_mae.get("mean_team_speed", float("nan"))
            print(
                f"{r.condition:<11} {r.empirical_dropout_pct:6.1f} {r.mean_n_observed:5.2f} "
                f"{r.coverage_pct:6.1f} {r.kmeans_ari:6.3f} {r.gmm_ari:6.3f} "
                f"{r.deg_gmm_mean_entropy:6.3f} {r.entropy_delta:+6.3f} "
                f"{r.deg_mean_min_mahalanobis:6.2f} {r.mahalanobis_delta:+6.2f} "
                f"{mae_s if np.isfinite(mae_s) else float('nan'):6.2f}"
            )

    print("\n=== SIDE-BY-SIDE COMPARISON (KEY CONDITIONS) ===")
    focus = ("rand_20", "edge_18m", "noise_0.5m", "noise_1.0m", "noise_2.0m")
    for cond_name in focus:
        print(f"\n-- {cond_name} --")
        for name in ("full_raw", "shape_only", "full_savgol"):
            r = all_results[name][cond_name]
            print(
                f"  {name:<12} KM_ARI={r.kmeans_ari:6.3f}  GM_ARI={r.gmm_ari:6.3f}  "
                f"H_deg={r.deg_gmm_mean_entropy:.3f} ({r.entropy_delta:+.3f})  "
                f"dM_min={r.deg_mean_min_mahalanobis:6.2f} ({r.mahalanobis_delta:+6.2f})  "
                f"n_obs={r.mean_n_observed:.2f}"
            )


if __name__ == "__main__":
    main()
