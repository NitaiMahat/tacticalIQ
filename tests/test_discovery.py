"""Unit tests for team-state features, leakage-free clustering, and masking benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tactiq import (
    AttackingDirectionInfo,
    CoordinateSpec,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
)
from tactiq.discovery import evaluate_cross_match, sweep_k_baselines
from tactiq.experiments import DegradationCondition, apply_degradation, run_masking_benchmark
from tactiq.features import FEATURE_COLUMNS, build_team_state_features
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import PlayState, compute_quality_flags, estimate_play_state


def _make_synthetic_match(n_frames: int = 40, seed: int = 0) -> TrackingData:
    rng = np.random.default_rng(seed)
    n_outfield = 6
    n_players = n_outfield + 1  # slot 0 = GK
    t = np.arange(n_frames, dtype=np.float64) * 0.04
    periods = np.where(np.arange(n_frames) < n_frames // 2, 1, 2).astype(np.uint8)
    frame_ids = np.arange(1, n_frames + 1, dtype=np.int32)

    # Spread 6 outfield players around a shifting tactical block so k=3 clusters exist
    p_xy = np.zeros((n_frames, n_players, 2), dtype=np.float64)
    p_xy[:, 0, 0] = np.where(periods == 1, -45.0, 45.0)
    p_xy[:, 0, 1] = 0.0

    base_offsets = np.array(
        [
            [-12.0, -20.0],
            [-10.0, 0.0],
            [-12.0, 20.0],
            [8.0, -28.0],
            [10.0, 0.0],
            [8.0, 28.0],
        ]
    )
    for i in range(n_frames):
        # Smooth, physically plausible block shift (~2-4 m/s max)
        shift_x = 4.0 * np.sin(2.0 * np.pi * i / n_frames)
        p_xy[i, 1:, 0] = base_offsets[:, 0] + shift_x + rng.normal(0, 0.03, size=n_outfield)
        p_xy[i, 1:, 1] = base_offsets[:, 1] + rng.normal(0, 0.03, size=n_outfield)

    b_xy = np.column_stack([10.0 * np.sin(2.0 * np.pi * t), np.zeros(n_frames)])
    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=f"P{i}",
            team_id="home",
            role_hint="goalkeeper" if i == 0 else None,
            role_source="inferred_gk" if i == 0 else "unknown",
        )
        for i in range(n_players)
    )
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label="Home",
            attacking_direction_by_period=(
                (1, AttackingDirectionInfo(direction="+x", source="inferred_gk")),
                (2, AttackingDirectionInfo(direction="-x", source="inferred_gk")),
            ),
        ),
    )
    spec = CoordinateSpec(
        unit="meters",
        origin="center",
        x_direction="right",
        y_direction="up",
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        pitch_dimensions_source="assumed",
        nominal_bounds=((-52.5, 52.5), (-34.0, 34.0)),
    )
    events = pd.DataFrame(
        [
            {
                "period": 1,
                "type": "SET PIECE",
                "subtype": "KICK OFF",
                "start_frame_id": 1,
                "end_frame_id": 1,
            },
            {
                "period": 2,
                "type": "SET PIECE",
                "subtype": "KICK OFF",
                "start_frame_id": n_frames // 2 + 1,
                "end_frame_id": n_frames // 2 + 1,
            },
        ]
    )
    return TrackingData(
        player_xy=p_xy,
        player_obs_status=np.full(
            (n_frames, n_players), ObservationStatus.OBSERVED, dtype=np.uint8
        ),
        player_part_status=np.full(
            (n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8
        ),
        ball_xy=b_xy,
        ball_obs_status=np.full(n_frames, ObservationStatus.OBSERVED, dtype=np.uint8),
        frame_ids=frame_ids,
        timestamps_s=t,
        periods=periods,
        frame_flags=np.zeros(n_frames, dtype=np.uint16),
        coordinate_spec=spec,
        metadata=MatchMetadata(
            match_id=f"syn_{seed}", provider="synthetic", sampling_rate_hz=25.0, nominal_dt_s=0.04
        ),
        teams=teams,
        players=players,
        events=events,
    )


def _make_feature_df(match_id: str, n: int, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [-15.0, 0.0, 30.0, 25.0, 12.0, 600.0, 25.0, 1.5],
            [0.0, 2.0, 40.0, 32.0, 15.0, 900.0, 40.0, 2.2],
            [18.0, -1.0, 48.0, 38.0, 18.0, 1200.0, 58.0, 3.0],
        ]
    )
    labels = np.arange(n) % 3
    x = centers[labels] + shift + rng.normal(0.0, 0.5, size=(n, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(x, columns=list(FEATURE_COLUMNS))
    df.insert(0, "timestamp_s", np.arange(n, dtype=np.float64))
    df.insert(0, "period", np.ones(n, dtype=np.uint8))
    df.insert(0, "frame_id", np.arange(1, n + 1, dtype=np.int32))
    df.insert(0, "team_id", "home")
    df.insert(0, "match_id", match_id)
    return df


def test_zero_train_test_leakage():
    train = _make_feature_df("train_m", 90, shift=0.0, seed=1)
    test_normal = _make_feature_df("test_m", 60, shift=2.0, seed=2)
    test_extreme = test_normal.copy()
    test_extreme.loc[:, list(FEATURE_COLUMNS)] = (
        test_extreme.loc[:, list(FEATURE_COLUMNS)] * 100.0 + 500.0
    )

    ev_normal = evaluate_cross_match(train, test_normal, k=3, random_state=42)
    ev_extreme = evaluate_cross_match(train, test_extreme, k=3, random_state=42)

    # Fitted parameters must be bit-identical regardless of test distribution
    np.testing.assert_array_equal(ev_normal.model.scaler.mean_, ev_extreme.model.scaler.mean_)
    np.testing.assert_array_equal(ev_normal.model.scaler.scale_, ev_extreme.model.scaler.scale_)
    np.testing.assert_array_equal(
        ev_normal.model.kmeans.cluster_centers_, ev_extreme.model.kmeans.cluster_centers_
    )
    np.testing.assert_array_equal(ev_normal.model.gmm.means_, ev_extreme.model.gmm.means_)

    sweep = sweep_k_baselines(train, k_values=(3, 4), random_state=42)
    assert [e.k for e in sweep] == [3, 4]
    assert all(np.isfinite(e.gmm_bic) and np.isfinite(e.kmeans_silhouette) for e in sweep)
    for e in sweep:
        np.testing.assert_allclose(sum(e.kmeans_occupancy_pct), 100.0)
        np.testing.assert_allclose(sum(e.gmm_occupancy_pct), 100.0)


def test_feature_builder_filtering_and_orientation_non_mutating():
    data = _make_synthetic_match(n_frames=40, seed=3)
    shape = compute_team_shape(data, "home", min_players=5)
    kin = compute_kinematics(data)
    flags = compute_quality_flags(data, kin)
    ps = estimate_play_state(data, pre_kickoff_mask=flags.pre_kickoff_window)

    cent_before = shape.centroid.copy()
    feats = build_team_state_features(
        data, shape, kin, flags, ps, team_id="home", step=1, orient_attack_direction=True
    )
    # Source shape array untouched
    np.testing.assert_array_equal(shape.centroid, cent_before)
    assert feats.metadata.uses_inferred_attack_direction is True
    assert list(feats.table.columns[-8:]) == list(FEATURE_COLUMNS)
    # Period 2 centroid_x should be negated relative to raw shape.centroid
    p2_rows = feats.table[feats.table["period"] == 2]
    assert len(p2_rows) > 0
    for _, row in p2_rows.iterrows():
        idx = data.frame_index(int(row["frame_id"]))
        np.testing.assert_allclose(row["centroid_x"], -shape.centroid[idx, 0])
    # All returned frames are ACTIVE_ESTIMATED
    for idx in feats.frame_indices:
        assert ps.states[idx] == PlayState.ACTIVE_ESTIMATED


def test_masking_deterministic_and_zero_degradation_exact():
    data = _make_synthetic_match(n_frames=60, seed=10)
    raw_before = data.player_xy.copy()
    shape = compute_team_shape(data, "home", min_players=3)
    kin = compute_kinematics(data)
    flags = compute_quality_flags(data, kin)
    ps = estimate_play_state(data, pre_kickoff_mask=flags.pre_kickoff_window)
    feats = build_team_state_features(data, shape, kin, flags, ps, team_id="home", step=1)
    assert len(feats.table) >= 15

    # Determinism check
    cond_rand = DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20)
    d1, pct1 = apply_degradation(data, cond_rand, seed=123)
    d2, pct2 = apply_degradation(data, cond_rand, seed=123)
    np.testing.assert_array_equal(data.player_xy, raw_before)
    assert pct1 == pct2
    np.testing.assert_array_equal(d1.player_obs_status, d2.player_obs_status)

    ev = evaluate_cross_match(feats.table, feats.table, k=3, random_state=42)
    conditions = [
        DegradationCondition("rand_0", "random_dropout", dropout_prob=0.0),
        DegradationCondition("noise_0", "gaussian_noise", noise_sigma_m=0.0),
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("edge_22", "touchline_dropout", y_threshold_m=22.0),
        DegradationCondition("noise_1", "gaussian_noise", noise_sigma_m=1.0),
    ]
    rows = run_masking_benchmark(
        data,
        ev.model,
        feats.table,
        conditions,
        min_players_eval=3,
        seed=42,
    )
    by_name = {r.condition: r for r in rows}

    # Exact identity at 0% degradation
    for zero_name in ("rand_0", "noise_0"):
        r = by_name[zero_name]
        assert r.empirical_dropout_pct == 0.0
        assert r.coverage_pct == 100.0
        assert r.kmeans_ari == 1.0
        assert r.kmeans_agreement_pct == 100.0
        assert r.gmm_ari == 1.0
        assert r.gmm_agreement_pct == 100.0
        assert r.entropy_delta == 0.0
        for col in FEATURE_COLUMNS:
            assert r.shape_mae[col] == 0.0
            assert r.shape_bias[col] == 0.0

    # Touchline dropout removes |y| > 22m (2 of 6 outfield players at y=±28m)
    r_edge = by_name["edge_22"]
    assert r_edge.empirical_dropout_pct > 25.0
    assert r_edge.shape_mae["width_trimmed"] > 0.0
    # Gaussian noise moves positions and amplifies speed noise
    r_noise = by_name["noise_1"]
    assert r_noise.shape_mae["mean_team_speed"] > 1.0
