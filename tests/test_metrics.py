"""Unit and integration tests for spatial team-shape and kinematic metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
from tactiq.loading import load_metrica_match
from tactiq.metrics import (
    compute_kinematics,
    compute_team_shape,
    smooth_savgol_preserving_nans,
)

ROOT = Path(__file__).resolve().parents[1]
GAME_1_DIR = ROOT / "data/raw/metrica/game_1"
GAME_2_DIR = ROOT / "data/raw/metrica/game_2"


def _make_metric_center_tracking(
    player_xy: np.ndarray,
    ball_xy: np.ndarray | None = None,
    *,
    frame_ids: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
    periods: np.ndarray | None = None,
    gk_slots: set[int] | None = None,
    home_directions: tuple[tuple[int, AttackingDirectionInfo], ...] = (
        (1, AttackingDirectionInfo(direction="+x", source="inferred_gk")),
        (2, AttackingDirectionInfo(direction="-x", source="inferred_gk")),
    ),
    n_home: int | None = None,
) -> TrackingData:
    n_frames, n_players, _ = player_xy.shape
    h_count = n_players if n_home is None else n_home
    p_xy = np.asarray(player_xy, dtype=np.float64)
    b_xy = (
        np.full((n_frames, 2), np.nan, dtype=np.float64)
        if ball_xy is None
        else np.asarray(ball_xy, dtype=np.float64)
    )
    fids = np.arange(1, n_frames + 1, dtype=np.int32) if frame_ids is None else frame_ids
    ts = np.arange(n_frames, dtype=np.float64) * 0.04 if timestamps_s is None else timestamps_s
    per = np.ones(n_frames, dtype=np.uint8) if periods is None else periods

    def _classify(xy: np.ndarray) -> np.ndarray:
        fin = np.isfinite(xy)
        both = fin[..., 0] & fin[..., 1]
        either = fin[..., 0] | fin[..., 1]
        out = np.full(xy.shape[:-1], ObservationStatus.MISSING, dtype=np.uint8)
        out[either & ~both] = ObservationStatus.PARTIAL_PAIR
        out[both] = ObservationStatus.OBSERVED
        return out

    teams = (
        (
            TeamMetadata(
                team_id="home", raw_label="Home", attacking_direction_by_period=home_directions
            ),
        )
        if h_count == n_players
        else (
            TeamMetadata(
                team_id="home", raw_label="Home", attacking_direction_by_period=home_directions
            ),
            TeamMetadata(team_id="away", raw_label="Away"),
        )
    )
    gk_set = set() if gk_slots is None else gk_slots
    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=f"P{i}",
            team_id="home" if i < h_count else "away",
            role_hint="goalkeeper" if i in gk_set else None,
            role_source="inferred_gk" if i in gk_set else "unknown",
        )
        for i in range(n_players)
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
    meta = MatchMetadata(
        match_id="synthetic_metrics",
        provider="synthetic",
        sampling_rate_hz=25.0,
        nominal_dt_s=0.04,
    )
    return TrackingData(
        player_xy=p_xy,
        player_obs_status=_classify(p_xy),
        player_part_status=np.full(
            (n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8
        ),
        ball_xy=b_xy,
        ball_obs_status=_classify(b_xy),
        frame_ids=fids,
        timestamps_s=ts,
        periods=per,
        frame_flags=np.zeros(n_frames, dtype=np.uint16),
        coordinate_spec=spec,
        metadata=meta,
        teams=teams,
        players=players,
    )


def test_team_shape_known_rectangle_and_directions():
    # 4 outfield corners of a 20m x 10m rectangle centered at (0, 0), plus 1 GK at (-45, 0)
    # Period 1 attacks +x (own goal at x=-52.5); Period 2 attacks -x (own goal at x=+52.5)
    rect = np.array(
        [
            [-45.0, 0.0],  # GK (slot 0)
            [-10.0, -5.0],
            [-10.0, 5.0],
            [10.0, -5.0],
            [10.0, 5.0],
        ]
    )
    p_xy = np.stack([rect, rect], axis=0)
    periods = np.array([1, 2], dtype=np.uint8)
    data = _make_metric_center_tracking(p_xy, periods=periods, gk_slots={0})

    res = compute_team_shape(data, "home", exclude_inferred_gk=True, min_players=4)
    assert res.centroid.dtype == np.float64
    assert res.metadata.excluded_gk_slots == (0,)
    assert res.metadata.uses_inferred_attack_direction is True
    assert res.metadata.pitch_dimensions_source == "assumed"

    np.testing.assert_allclose(res.centroid, [[0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(res.length, [20.0, 20.0])
    np.testing.assert_allclose(res.width, [10.0, 10.0])
    # Exact Euclidean distance from (0,0) to (±10, ±5) = sqrt(125)
    expected_spread = np.hypot(10.0, 5.0)
    np.testing.assert_allclose(res.spread, [expected_spread, expected_spread])
    # Exact 20 x 10 rectangle area = 200 m^2
    np.testing.assert_allclose(res.convex_hull_area, [200.0, 200.0])
    # Deepest outfield player at x=-10 -> 42.5m from own goal line (-52.5) in P1 and (+52.5) in P2
    np.testing.assert_allclose(res.defensive_line_deepest, [42.5, 42.5])
    # Mean of all 4 outfield players' distance from own goal line = 52.5m
    np.testing.assert_allclose(res.defensive_line_back4_mean, [52.5, 52.5])
    # Trimmed 5-95% span strictly <= full span
    assert np.all(res.length_trimmed <= res.length)
    assert np.all(res.width_trimmed <= res.width)
    # Output arrays are read-only
    with pytest.raises(ValueError, match="read-only"):
        res.length[0] = 0.0

    # When including GK, width stays 10m but length jumps to 55m (-45 to +10)
    with_gk = compute_team_shape(data, "home", exclude_inferred_gk=False, min_players=4)
    np.testing.assert_allclose(with_gk.length, [55.0, 55.0])
    np.testing.assert_allclose(with_gk.defensive_line_deepest, [7.5, 42.5])


def test_team_shape_overlap_dedup_min_players_and_collinear_hull():
    # 5 outfield slots:
    # Frame 0: 4 unique rectangle corners + 1 duplicate of corner 0 -> deduped to 4 (area=200)
    # Frame 1: 4 collinear points on y=0 -> hull area NaN, length=30, width=0
    # Frame 2: only 3 observed players (< min_players=4) -> all shape metrics NaN
    p_xy = np.full((3, 5, 2), np.nan, dtype=np.float64)
    p_xy[0] = [[-10, -5], [-10, 5], [10, -5], [10, 5], [-10, -5]]
    p_xy[1, :4] = [[-15, 0], [-5, 0], [5, 0], [15, 0]]
    p_xy[2, :3] = [[0, 0], [10, 0], [0, 10]]

    data = _make_metric_center_tracking(p_xy)
    raw_before = data.player_xy.copy()

    res = compute_team_shape(
        data, "home", exclude_inferred_gk=False, min_players=4, max_team_players=4
    )
    # Source untouched
    np.testing.assert_array_equal(data.player_xy, raw_before)

    assert res.overlap_deduped.tolist() == [True, False, False]
    assert res.metadata.overlap_deduped_frames == 1
    assert res.n_observed.tolist() == [4, 4, 3]
    np.testing.assert_allclose(res.centroid[0], [0.0, 0.0])
    np.testing.assert_allclose(res.convex_hull_area[0], 200.0)

    # Collinear frame 1: length/width/centroid/spread valid, hull NaN
    np.testing.assert_allclose(res.length[1], 30.0)
    np.testing.assert_allclose(res.width[1], 0.0)
    assert np.isnan(res.convex_hull_area[1])

    # Below min_players frame 2: all NaN
    assert np.isnan(res.centroid[2]).all()
    assert np.isnan(res.width[2])
    assert np.isnan(res.length[2])
    assert np.isnan(res.spread[2])
    assert np.isnan(res.convex_hull_area[2])
    assert np.isnan(res.defensive_line_deepest[2])
    assert np.isnan(res.defensive_line_back4_mean[2])


def test_kinematics_constant_velocity_accel_and_masking():
    # 12 frames at 25 Hz (dt = 0.04 s)
    # Period 1: frames 0..5 (frame_id 1..6), Period 2: frames 6..11 (frame_id 7..12)
    t = np.arange(12, dtype=np.float64) * 0.04
    periods = np.array([1] * 6 + [2] * 6, dtype=np.uint8)
    frame_ids = np.arange(1, 13, dtype=np.int32)
    # Introduce a frame_id discontinuity at index 9 (jump 9 -> 11)
    frame_ids[9:] += 1

    # Player 0: constant velocity (vx=3.0, vy=-4.0) -> speed=5.0, accel=0.0
    # Player 1: constant acceleration ax=2.0 -> x(t) = 0.5 * 2.0 * t^2
    # Player 2: partial pair at index 3 -> velocity masked at indices 2, 3, 4
    p_xy = np.zeros((12, 3, 2), dtype=np.float64)
    p_xy[:, 0, 0] = -10.0 + 3.0 * t
    p_xy[:, 0, 1] = 5.0 - 4.0 * t
    p_xy[:, 1, 0] = 0.5 * 2.0 * t**2
    p_xy[:, 1, 1] = 0.0
    p_xy[:, 2, 0] = 1.0 * t
    p_xy[3, 2, 1] = np.nan  # PARTIAL_PAIR at index 3

    # Ball: missing at index 2 -> velocity masked at indices 1, 2, 3
    b_xy = np.column_stack([2.0 * t, np.zeros_like(t)])
    b_xy[2, :] = np.nan

    data = _make_metric_center_tracking(
        p_xy, b_xy, frame_ids=frame_ids, timestamps_s=t, periods=periods
    )
    kin = compute_kinematics(data)
    assert kin.players.velocity.dtype == np.float64
    assert kin.ball.velocity.dtype == np.float64

    # Player 0 interior of Period 1 (indices 1..4) has exact velocity (3, -4) and speed 5
    np.testing.assert_allclose(
        kin.players.velocity[1:5, 0], np.tile([3.0, -4.0], (4, 1)), atol=1e-11
    )
    np.testing.assert_allclose(kin.players.speed[1:5, 0], 5.0, atol=1e-11)
    # Acceleration needs finite v[t-1], v[t], v[t+1] -> valid at indices 2, 3 only in P1
    np.testing.assert_allclose(kin.players.acceleration[2:4, 0], 0.0, atol=1e-10)
    # Period boundaries (indices 0, 5, 6, 11) must be NaN
    for b_idx in (0, 5, 6, 11):
        assert np.isnan(kin.players.velocity[b_idx, 0]).all()
    # Frame discontinuity at index 8 -> 9 masks indices 8 and 9
    assert np.isnan(kin.players.velocity[8, 0]).all()
    assert np.isnan(kin.players.velocity[9, 0]).all()
    # Index 10 is interior between 9 (fid 11), 10 (fid 12), 11 (fid 13)
    np.testing.assert_allclose(kin.players.velocity[10, 0], [3.0, -4.0], atol=1e-11)

    # Player 1 constant acceleration ax = 2.0 on valid accel interior (indices 2, 3)
    np.testing.assert_allclose(kin.players.acceleration[2:4, 1, 0], 2.0, atol=1e-9)
    np.testing.assert_allclose(kin.players.acceleration[2:4, 1, 1], 0.0, atol=1e-9)

    # Player 2 PARTIAL_PAIR at index 3 masks velocities at 2, 3, 4
    for m_idx in (2, 3, 4):
        assert np.isnan(kin.players.velocity[m_idx, 2]).all()

    # Ball MISSING at index 2 masks velocities at 1, 2, 3
    for m_idx in (1, 2, 3):
        assert np.isnan(kin.ball.velocity[m_idx]).all()
    np.testing.assert_allclose(kin.ball.velocity[4, 0], 2.0, atol=1e-11)

    # Read-only outputs
    with pytest.raises(ValueError, match="read-only"):
        kin.players.speed[0, 0] = 0.0


def test_savgol_smoothing_preserves_nans_and_periods():
    n = 30
    periods = np.array([1] * 15 + [2] * 15, dtype=np.uint8)
    frame_ids = np.arange(1, n + 1, dtype=np.int32)
    rng = np.random.default_rng(7)
    raw = np.full(n, 4.0) + rng.normal(0, 0.3, size=n)
    raw[7] = np.nan  # break inside P1
    raw[10:12] = np.nan  # leaves short 3-frame segment [12, 13, 14] in P1

    raw_copy = raw.copy()
    sm_keep = smooth_savgol_preserving_nans(
        raw,
        periods=periods,
        frame_ids=frame_ids,
        window_length=5,
        polyorder=2,
        short_segment_policy="keep_raw",
    )
    sm_nan = smooth_savgol_preserving_nans(
        raw,
        periods=periods,
        frame_ids=frame_ids,
        window_length=5,
        polyorder=2,
        short_segment_policy="nan",
    )

    np.testing.assert_array_equal(raw, raw_copy)
    np.testing.assert_array_equal(np.isnan(sm_keep), np.isnan(raw))
    assert np.isfinite(sm_keep[12:15]).all()
    np.testing.assert_allclose(sm_keep[12:15], raw[12:15])
    assert np.isnan(sm_nan[12:15]).all()
    # Period 2 long segment (length 15 >= 5) should have lower variance than noisy raw
    assert np.std(sm_keep[15:]) < np.std(raw[15:])


@pytest.mark.skipif(not GAME_1_DIR.exists(), reason="Metrica Game 1 not present")
def test_integration_metrics_metrica_game_1():
    match = load_metrica_match(GAME_1_DIR, match_id="metrica_game_1")
    h_shape = compute_team_shape(match, "home")
    a_shape = compute_team_shape(match, "away")
    kin = compute_kinematics(match)

    assert h_shape.centroid.shape == (145006, 2)
    assert h_shape.convex_hull_area.shape == (145006,)
    assert h_shape.metadata.overlap_deduped_frames == 3
    assert a_shape.metadata.overlap_deduped_frames == 3
    assert h_shape.metadata.uses_inferred_attack_direction is True
    assert np.all(np.isfinite(h_shape.width))
    assert np.all((h_shape.width > 0) & (h_shape.width < 80))
    assert np.all((h_shape.length > 0) & (h_shape.length < 115))

    assert kin.players.speed.shape == (145006, 28)
    assert kin.ball.speed.shape == (145006,)
    # Period boundaries masked
    assert np.isnan(kin.players.speed[0]).all()
    assert np.isnan(kin.players.speed[-1]).all()
    # Physical sanity: p99 player speed < 12 m/s (sprint speed)
    p_speeds = kin.players.speed[np.isfinite(kin.players.speed)]
    assert float(np.percentile(p_speeds, 99)) < 12.0


@pytest.mark.skipif(not GAME_2_DIR.exists(), reason="Metrica Game 2 not present")
def test_integration_metrics_metrica_game_2():
    match = load_metrica_match(GAME_2_DIR, match_id="metrica_game_2")
    h_shape = compute_team_shape(match, "home")
    a_shape = compute_team_shape(match, "away")
    kin = compute_kinematics(match)

    assert h_shape.centroid.shape == (141156, 2)
    assert h_shape.metadata.overlap_deduped_frames == 3
    assert a_shape.metadata.overlap_deduped_frames == 1
    assert kin.players.speed.shape == (141156, 26)
    p_speeds = kin.players.speed[np.isfinite(kin.players.speed)]
    assert float(np.percentile(p_speeds, 99)) < 12.0
