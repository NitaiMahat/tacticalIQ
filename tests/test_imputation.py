"""Unit tests for Phase 9 non-destructive missing-position imputation baselines."""

from __future__ import annotations

import numpy as np

from tactiq.imputation import (
    constant_velocity_extrapolation,
    role_template_fallback,
    temporal_linear_interpolation,
)
from tactiq.roles.matching import RoleTemplate
from tactiq.tracking import (
    AttackingDirectionInfo,
    CoordinateSpec,
    EstimateSource,
    MatchMetadata,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    classify_coord_pairs,
)


def _make_tracking(
    player_xy: np.ndarray,
    timestamps_s: np.ndarray,
    periods: np.ndarray,
    *,
    part_status: np.ndarray | None = None,
    home_dir_p1: str = "+x",
    home_dir_p2: str = "-x",
) -> TrackingData:
    n_frames, n_players, _ = player_xy.shape
    p_obs = classify_coord_pairs(player_xy)
    if part_status is None:
        part_status = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)
    ball_xy = np.zeros((n_frames, 2), dtype=np.float64)
    b_obs = classify_coord_pairs(ball_xy)
    frame_ids = np.arange(1, n_frames + 1, dtype=np.int32)
    flags = np.zeros(n_frames, dtype=np.uint16)
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label="Home",
            attacking_direction_by_period=(
                (1, AttackingDirectionInfo(home_dir_p1, "provider")),  # type: ignore[arg-type]
                (2, AttackingDirectionInfo(home_dir_p2, "provider")),  # type: ignore[arg-type]
            ),
        ),
    )
    players = tuple(
        PlayerMetadata(slot_index=i, player_id=f"P{i}", team_id="home") for i in range(n_players)
    )
    spec = CoordinateSpec(
        unit="meters",
        origin="center",
        x_direction="right",
        y_direction="up",
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        pitch_dimensions_source="assumed",
    )
    return TrackingData(
        player_xy=player_xy.astype(np.float64),
        player_obs_status=p_obs,
        player_part_status=part_status,
        ball_xy=ball_xy,
        ball_obs_status=b_obs,
        frame_ids=frame_ids,
        timestamps_s=timestamps_s.astype(np.float64),
        periods=periods.astype(np.uint8),
        frame_flags=flags,
        coordinate_spec=spec,
        metadata=MatchMetadata(match_id="synth", provider="synthetic", sampling_rate_hz=1.0),
        teams=teams,
        players=players,
    )


def test_linear_interpolation_gap_cap_period_isolation_and_immutability() -> None:
    # 1 Hz frames: Period 1 has t=0..7, Period 2 has t=100..102
    ts = np.array([0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102], dtype=np.float64)
    periods = np.array([1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2], dtype=np.uint8)
    xy = np.full((len(ts), 1, 2), np.nan, dtype=np.float64)
    # Observed at 1 (x=10), 3 (x=30) -> internal gap=2.0s (FILL at t=2)
    # Observed at 3 (x=30), 7 (x=70) -> internal gap=4.0s > max_gap_s=2.0s (KEEP NaN at 4,5,6)
    # Leading missing at 0 (KEEP NaN)
    # Period 2 observed at 100 & 102 -> gap=2.0s (FILL at 101), never bridged from Period 1
    xy[1, 0] = [10.0, 2.0]
    xy[3, 0] = [30.0, 4.0]
    xy[7, 0] = [70.0, 8.0]
    xy[8, 0] = [-10.0, 0.0]
    xy[10, 0] = [-20.0, 2.0]

    tr = _make_tracking(xy, ts, periods)
    orig_snapshot = tr.player_xy.copy()

    res = temporal_linear_interpolation(tr, max_gap_s=2.0)
    assert not res.player_xy.flags.writeable
    assert not res.player_estimate_source.flags.writeable
    # Original OBSERVED untouched & input TrackingData unmutated
    np.testing.assert_array_equal(tr.player_xy, orig_snapshot)
    assert np.isnan(res.player_xy[0, 0, 0])  # leading gap stays NaN
    np.testing.assert_allclose(res.player_xy[2, 0], [20.0, 3.0])
    assert res.player_estimate_source[2, 0] == EstimateSource.INTERPOLATED
    assert np.all(np.isnan(res.player_xy[4:7, 0]))  # > max_gap_s stays NaN
    assert np.all(res.player_estimate_source[4:7, 0] == EstimateSource.NONE)
    np.testing.assert_allclose(res.player_xy[9, 0], [-15.0, 1.0])
    assert res.player_estimate_source[9, 0] == EstimateSource.INTERPOLATED
    # Observed entries remain EstimateSource.NONE
    for obs_i in (1, 3, 7, 8, 10):
        assert res.player_estimate_source[obs_i, 0] == EstimateSource.NONE
        np.testing.assert_array_equal(res.player_xy[obs_i, 0], orig_snapshot[obs_i, 0])
    assert res.metadata.n_imputed == 2


def test_constant_velocity_gap_cap_and_period_boundary() -> None:
    ts = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 10.5], dtype=np.float64)
    periods = np.array([1, 1, 1, 1, 1, 1, 2, 2], dtype=np.uint8)
    xy = np.full((len(ts), 1, 2), np.nan, dtype=np.float64)
    # Velocity = (+4.0, +2.0) m/s from t=0.0->0.5
    xy[0, 0] = [0.0, 0.0]
    xy[1, 0] = [2.0, 1.0]
    # Gap at t=1.0 (+0.5s), 1.5 (+1.0s), 2.0 (+1.5s), 3.0 (+2.5s > max_gap_s=1.5s -> NaN)
    # Period 2 has only 2 observed frames, no gaps -> nothing extrapolated across boundary
    xy[6, 0] = [-30.0, 0.0]
    xy[7, 0] = [-28.0, 0.0]

    tr = _make_tracking(xy, ts, periods)
    res = constant_velocity_extrapolation(tr, max_gap_s=1.5, max_vel_baseline_gap_s=0.5)
    np.testing.assert_allclose(res.player_xy[2, 0], [4.0, 2.0])
    np.testing.assert_allclose(res.player_xy[3, 0], [6.0, 3.0])
    np.testing.assert_allclose(res.player_xy[4, 0], [8.0, 4.0])
    assert np.all(res.player_estimate_source[2:5, 0] == EstimateSource.EXTRAPOLATED)
    assert np.all(np.isnan(res.player_xy[5, 0]))
    assert res.player_estimate_source[5, 0] == EstimateSource.NONE
    assert res.player_estimate_source[0, 0] == EstimateSource.NONE
    assert res.player_estimate_source[1, 0] == EstimateSource.NONE
    assert res.metadata.n_imputed == 3


def test_role_template_fallback_provenance_and_rotation() -> None:
    # 4-role symmetric square template around centroid
    template_pos = np.array([[-5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [5.0, 5.0]], dtype=np.float64)
    template = RoleTemplate(
        positions=template_pos,
        n_roles=4,
        n_train_frames=10,
        n_iters_run=2,
        converged_shift_m=0.0,
        train_match_ids=("train",),
        uses_inferred_attack_direction=False,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
    )
    ts = np.array([0.0, 10.0], dtype=np.float64)
    periods = np.array([1, 2], dtype=np.uint8)
    xy = np.full((2, 4, 2), np.nan, dtype=np.float64)
    # Period 1 (+x): 3 observed, slot 3 missing -> matches 3 corners, fills 4th
    xy[0, 0] = [-5.0, -5.0]
    xy[0, 1] = [-5.0, 5.0]
    xy[0, 2] = [5.0, -5.0]
    # Period 2 (-x): same 3 observed in oriented frame rotated 180 deg -> fills slot 3
    xy[1, 0] = [5.0, 5.0]
    xy[1, 1] = [5.0, -5.0]
    xy[1, 2] = [-5.0, 5.0]

    part = np.full((2, 4), ParticipationStatus.CONFIRMED_ACTIVE, dtype=np.uint8)
    tr = _make_tracking(xy, ts, periods, part_status=part)
    res = role_template_fallback(tr, template, exclude_inferred_gk=False)

    assert res.metadata.eligibility_rule == "confirmed_active_playing_time"
    assert res.metadata.n_imputed == 2
    assert res.player_estimate_source[0, 3] == EstimateSource.MODEL_ESTIMATED
    assert res.player_estimate_source[1, 3] == EstimateSource.MODEL_ESTIMATED
    assert np.all(res.player_estimate_source[:, :3] == EstimateSource.NONE)
    # Original observed coordinates untouched
    np.testing.assert_array_equal(res.player_xy[:, :3], xy[:, :3])
    # Filled positions finite and preserve exact symmetric offset from observed centroid
    assert np.all(np.isfinite(res.player_xy[:, 3]))
    # Period 2 result is exact 180-deg rotation of Period 1 result
    np.testing.assert_allclose(res.player_xy[1, 3], -res.player_xy[0, 3], atol=1e-10)
