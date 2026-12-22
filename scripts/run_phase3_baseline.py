"""Run Phase 3 classical clustering baseline and masking benchmark on Metrica Games 1 & 2."""

from __future__ import annotations

from pathlib import Path

from tactiq.discovery import evaluate_cross_match, sweep_k_baselines
from tactiq.experiments import DegradationCondition, run_masking_benchmark
from tactiq.features import build_match_team_state_features
from tactiq.loading import load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]


def _load_match_features(game_num: int, step: int = 25):
    match = load_metrica_match(
        ROOT / f"data/raw/metrica/game_{game_num}", match_id=f"metrica_game_{game_num}"
    )
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    df = build_match_team_state_features(match, shapes, kin, flags, ps, step=step)
    return match, df


def main() -> None:
    print("Loading Metrica Games 1 & 2 and building 1 Hz active-play team-state features...")
    _, df1 = _load_match_features(1, step=25)
    m2, df2 = _load_match_features(2, step=25)
    print(
        f"Game 1 feature rows: {len(df1):,} (H={int((df1.team_id == 'home').sum())}, A={int((df1.team_id == 'away').sum())})"
    )
    print(
        f"Game 2 feature rows: {len(df2):,} (H={int((df2.team_id == 'home').sum())}, A={int((df2.team_id == 'away').sum())})"
    )

    print("\n=== K SWEEP ON GAME 1 (TRAIN-ONLY) ===")
    for e in sweep_k_baselines(df1, k_values=(3, 4, 5, 6), random_state=42):
        km_occ = "/".join(f"{x:.1f}" for x in e.kmeans_occupancy_pct)
        gm_occ = "/".join(f"{x:.1f}" for x in e.gmm_occupancy_pct)
        print(
            f"k={e.k}: KM sil={e.kmeans_silhouette:.3f} occ=[{km_occ}] | "
            f"GMM BIC={e.gmm_bic:.1f} sil={e.gmm_silhouette:.3f} H={e.gmm_mean_entropy:.3f} occ=[{gm_occ}]"
        )

    print("\n=== K SWEEP ON GAME 2 (TRAIN-ONLY) ===")
    for e in sweep_k_baselines(df2, k_values=(3, 4, 5, 6), random_state=42):
        km_occ = "/".join(f"{x:.1f}" for x in e.kmeans_occupancy_pct)
        gm_occ = "/".join(f"{x:.1f}" for x in e.gmm_occupancy_pct)
        print(
            f"k={e.k}: KM sil={e.kmeans_silhouette:.3f} occ=[{km_occ}] | "
            f"GMM BIC={e.gmm_bic:.1f} sil={e.gmm_silhouette:.3f} H={e.gmm_mean_entropy:.3f} occ=[{gm_occ}]"
        )

    print("\n=== CROSS-MATCH EVALUATION (k=4, STRICT TRAIN-ONLY SCALER) ===")
    for name, tr, te in [("G1 -> G2", df1, df2), ("G2 -> G1", df2, df1)]:
        ev = evaluate_cross_match(tr, te, k=4, random_state=42)
        print(
            f"{name}: n_tr={ev.n_train:,} n_te={ev.n_test:,} | "
            f"KM sil tr={ev.train_kmeans_silhouette:.3f} te={ev.test_kmeans_silhouette:.3f} | "
            f"GMM BIC_tr={ev.train_gmm_bic:.1f} sil tr={ev.train_gmm_silhouette:.3f} te={ev.test_gmm_silhouette:.3f} "
            f"H tr={ev.train_gmm_mean_entropy:.3f} te={ev.test_gmm_mean_entropy:.3f}"
        )
        print(
            f"  KM occ tr={[round(x, 1) for x in ev.train_kmeans_occupancy_pct]} te={[round(x, 1) for x in ev.test_kmeans_occupancy_pct]}"
        )
        print(
            f"  GMM occ tr={[round(x, 1) for x in ev.train_gmm_occupancy_pct]} te={[round(x, 1) for x in ev.test_gmm_occupancy_pct]}"
        )

    print("\n=== MASKING BENCHMARK (FIT G1 k=4 -> EVAL DEGRADED G2, seed=42) ===")
    g1_model = evaluate_cross_match(df1, df2, k=4, random_state=42).model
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
    rows = run_masking_benchmark(m2, g1_model, df2, conditions, min_players_eval=3, seed=42)
    header = (
        f"{'cond':<11} {'drop%':>6} {'cov%':>6} {'KM_ARI':>6} {'KM%':>6} "
        f"{'GM_ARI':>6} {'GM%':>6} {'H_deg':>6} {'dH':>6} "
        f"{'MAE_W':>6} {'b_W':>6} {'MAE_L':>6} {'MAE_H':>7} {'MAE_S':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.condition:<11} {r.empirical_dropout_pct:6.1f} {r.coverage_pct:6.1f} "
            f"{r.kmeans_ari:6.3f} {r.kmeans_agreement_pct:6.1f} "
            f"{r.gmm_ari:6.3f} {r.gmm_agreement_pct:6.1f} "
            f"{r.deg_gmm_mean_entropy:6.3f} {r.entropy_delta:+6.3f} "
            f"{r.shape_mae['width_trimmed']:6.2f} {r.shape_bias['width_trimmed']:+6.2f} "
            f"{r.shape_mae['length_trimmed']:6.2f} {r.shape_mae['convex_hull_area']:7.1f} "
            f"{r.shape_mae['mean_team_speed']:6.2f}"
        )


if __name__ == "__main__":
    main()
