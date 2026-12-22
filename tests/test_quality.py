"""Unit and integration tests for kinematic quality flags and estimated play states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tactiq import (
    CoordinateSpec,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
)
from tactiq.loading import load_metrica_match
from tactiq.metrics import compute_kinematics
from tactiq.quality import (
    PlayState,
    compute_pre_kickoff_mask,
    compute_quality_flags,
    estimate_play_state,
)

ROOT = Path(__file__).resolve().parents[1]
GAME_1_DIR = ROOT / "data/raw/metrica/game_1"
GAME_2_DIR = ROOT / "data/raw/metrica/game_2"


def _make_synthetic_match(
    p_xy: np.ndarray,
    b_xy: np.ndarray,
    *,
    periods: np.ndarray,
    frame_ids: np.ndarray,
    events: pd.DataFrame | None = None,
) -> TrackingData:
    n_frames, n_players, _ = p_xy.shape
    ts = np.arange(n_frames, dtype=np.float64) * 0.04

    def _obs(xy: np.ndarray) -> np.ndarray:
        fin = np.isfinite(xy)
        both = fin[..., 0] & fin[..., 1]
        either = fin[..., 0] | fin[..., 1]
        out = np.full(xy.shape[:-1], ObservationStatus.MISSING, dtype=np.uint8)
        out[either & ~both] = ObservationStatus.PARTIAL_PAIR
        out[both] = ObservationStatus.OBSERVED
        return out

    return TrackingData(
        player_xy=np.asarray(p_xy, dtype=np.float64),
        player_obs_status=_obs(p_xy),
        player_part_status=np.full(
            (n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8
        ),
        ball_xy=np.asarray(b_xy, dtype=np.float64),
        ball_obs_status=_obs(b_xy),
        frame_ids=np.asarray(frame_ids, dtype=np.int32),
        timestamps_s=ts,
        periods=np.asarray(periods, dtype=np.uint8),
        frame_flags=np.zeros(n_frames, dtype=np.uint16),
        coordinate_spec=CoordinateSpec(
            unit="meters",
            origin="center",
            x_direction="right",
            y_direction="up",
            pitch_length_m=105.0,
            pitch_width_m=68.0,
            pitch_dimensions_source="assumed",
            nominal_bounds=((-52.5, 52.5), (-34.0, 34.0)),
        ),
        metadata=MatchMetadata(
            match_id="synthetic_quality",
            provider="synthetic",
            sampling_rate_hz=25.0,
            nominal_dt_s=0.04,
        ),
        teams=(TeamMetadata(team_id="home", raw_label="Home"),),
        players=tuple(
            PlayerMetadata(slot_index=i, player_id=f"P{i}", team_id="home")
            for i in range(n_players)
        ),
        events=events,
    )


def test_threshold_flagging_and_nan_preservation():
    # 10 frames at 25 Hz:
    # Player 0: steady 5 m/s until frame 5, then big jump at frame 6 (exceeds 12 m/s)
    # Player 1: missing at frame 4 -> NaN speeds must NOT be flagged
    t = np.arange(10, dtype=np.float64) * 0.04
    p_xy = np.zeros((10, 2, 2), dtype=np.float64)
    p_xy[:, 0, 0] = 5.0 * t
    p_xy[6:, 0, 0] += 5.0  # sudden 5 m teleport
    p_xy[:, 1, 0] = 2.0 * t
    p_xy[4, 1, :] = np.nan

    # Ball: steady 10 m/s, then 10 m teleport at frame 7 (exceeds 45 m/s)
    b_xy = np.column_stack([10.0 * t, np.zeros_like(t)])
    b_xy[7:, 0] += 10.0

    data = _make_synthetic_match(
        p_xy,
        b_xy,
        periods=np.ones(10, dtype=np.uint8),
        frame_ids=np.arange(1, 11, dtype=np.int32),
        events=None,
    )
    kin = compute_kinematics(data)
    raw_speed_before = kin.players.speed.copy()

    flags = compute_quality_flags(
        data, kin, player_speed_threshold_mps=12.0, ball_speed_threshold_mps=45.0
    )
    # Never mutates raw kinematics
    np.testing.assert_array_equal(kin.players.speed, raw_speed_before)
    assert flags.metadata.player_speed_threshold_mps == 12.0
    assert flags.metadata.ball_speed_threshold_mps == 45.0
    # NaN speeds never flagged
    assert not flags.player_speed_implausible[np.isnan(kin.players.speed)].any()
    # Jump at index 6 creates implausible central-diff velocity at indices 5 and 6
    assert bool(flags.player_speed_implausible[5, 0]) is True
    assert bool(flags.player_speed_implausible[6, 0]) is True
    assert bool(flags.player_speed_implausible[2, 0]) is False
    # Ball teleport at index 7 creates implausible velocity at indices 6 and 7
    assert bool(flags.ball_speed_implausible[6]) is True
    assert bool(flags.ball_speed_implausible[7]) is True
    assert flags.metadata.totals_dict()["ball_speed_implausible_frames"] == 2
    assert flags.metadata.totals_dict()["player_speed_implausible_player_frames"] == 2

    # Tighter threshold flags steady 5 m/s player
    strict = compute_quality_flags(data, kin, player_speed_threshold_mps=4.0)
    assert strict.metadata.totals_dict()["player_speed_implausible_player_frames"] > 2

    # Read-only output arrays
    with pytest.raises(ValueError, match="read-only"):
        flags.ball_speed_implausible[0] = True


def test_pre_kickoff_sentinel_and_play_state_transitions():
    # Period 1: frames 1..8 (kickoff at frame 3 with zero end-frame sentinel)
    #   3..4: active (ball observed)
    #   5: ball missing -> downgraded to UNKNOWN
    #   6: BALL OUT (end_frame=6) -> stoppage starts at frame 7
    #   7..8: STOPPAGE_ESTIMATED (even though ball is observed at frame 8)
    # Period 2: frames 9..14 (first KICK OFF-RETAKEN at frame 11 -> 9..10 PRE_KICKOFF)
    #   11..14: active (ball observed)
    p_xy = np.zeros((14, 1, 2), dtype=np.float64)
    b_xy = np.zeros((14, 2), dtype=np.float64)
    b_xy[4, :] = np.nan  # frame_id 5 missing ball
    periods = np.array([1] * 8 + [2] * 6, dtype=np.uint8)
    frame_ids = np.arange(1, 15, dtype=np.int32)
    events = pd.DataFrame(
        [
            {
                "period": 1,
                "type": "SET PIECE",
                "subtype": "KICK OFF",
                "start_frame_id": pd.Series([3], dtype="Int64").iat[0],
                "end_frame_id": pd.NA,
                "end_frame_raw": 0,
                "is_zero_end_frame_sentinel": True,
            },
            {
                "period": 1,
                "type": "BALL OUT",
                "subtype": np.nan,
                "start_frame_id": 6,
                "end_frame_id": 6,
                "end_frame_raw": 6,
                "is_zero_end_frame_sentinel": False,
            },
            {
                "period": 2,
                "type": "SET PIECE",
                "subtype": "KICK OFF-RETAKEN",
                "start_frame_id": 11,
                "end_frame_id": 11,
                "end_frame_raw": 11,
                "is_zero_end_frame_sentinel": False,
            },
            {
                "period": 2,
                "type": "SET PIECE",
                "subtype": "KICK OFF",
                "start_frame_id": 12,
                "end_frame_id": 12,
                "end_frame_raw": 12,
                "is_zero_end_frame_sentinel": False,
            },
        ]
    )

    data = _make_synthetic_match(p_xy, b_xy, periods=periods, frame_ids=frame_ids, events=events)
    pre_ko, ko_map, notes = compute_pre_kickoff_mask(data)
    assert ko_map == {1: 3, 2: 11}
    assert any("sentinel" in n for n in notes)
    assert np.flatnonzero(pre_ko).tolist() == [0, 1, 8, 9]

    ps = estimate_play_state(data)
    assert ps.metadata.is_estimated is True
    assert ps.states[0] == PlayState.PRE_KICKOFF
    assert ps.states[1] == PlayState.PRE_KICKOFF
    assert ps.states[2] == PlayState.ACTIVE_ESTIMATED  # frame 3
    assert ps.states[3] == PlayState.ACTIVE_ESTIMATED  # frame 4
    assert ps.states[4] == PlayState.UNKNOWN  # frame 5 (ball missing)
    assert ps.states[5] == PlayState.ACTIVE_ESTIMATED  # frame 6 (BALL OUT event frame itself)
    assert ps.states[6] == PlayState.STOPPAGE_ESTIMATED  # frame 7
    assert ps.states[7] == PlayState.STOPPAGE_ESTIMATED  # frame 8
    assert ps.states[8] == PlayState.PRE_KICKOFF  # frame 9
    assert ps.states[9] == PlayState.PRE_KICKOFF  # frame 10
    assert ps.states[10] == PlayState.UNKNOWN  # frame 11 (KICK OFF-RETAKEN stays conservative)
    assert (ps.states[11:] == PlayState.ACTIVE_ESTIMATED).all()  # frames 12..14
    assert sum(ps.metadata.counts_dict().values()) == 14
    np.testing.assert_allclose(sum(ps.metadata.percentages_dict().values()), 100.0)


@pytest.mark.skipif(not GAME_1_DIR.exists(), reason="Metrica Game 1 not present")
def test_integration_quality_metrica_game_1():
    match = load_metrica_match(GAME_1_DIR, match_id="metrica_game_1")
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)

    # Row 0 zero end-frame sentinel handled cleanly
    assert any("sentinel" in n for n in flags.metadata.sentinel_notes)
    # Period 2 jump frames 71279-71282 sit inside pre_kickoff_window
    for fid in (71279, 71280, 71281, 71282):
        idx = match.frame_index(fid)
        assert bool(flags.pre_kickoff_window[idx]) is True
        assert bool(flags.any_player_speed_implausible[idx]) is True
    # Ball teleport frames 77580-77581 caught
    for fid in (77580, 77581):
        idx = match.frame_index(fid)
        assert bool(flags.ball_speed_implausible[idx]) is True

    assert ps.metadata.is_estimated is True
    assert sum(ps.metadata.counts_dict().values()) == match.n_frames
    np.testing.assert_allclose(sum(ps.metadata.percentages_dict().values()), 100.0)


@pytest.mark.skipif(not GAME_2_DIR.exists(), reason="Metrica Game 2 not present")
def test_integration_quality_metrica_game_2():
    match = load_metrica_match(GAME_2_DIR, match_id="metrica_game_2")
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)

    # Period 2 jump frames 67960-67964 sit inside pre_kickoff_window
    for fid in (67960, 67961, 67962, 67963, 67964):
        idx = match.frame_index(fid)
        assert bool(flags.pre_kickoff_window[idx]) is True
        assert bool(flags.any_player_speed_implausible[idx]) is True
    # Ball teleport frames 8147-8148 caught
    for fid in (8147, 8148):
        idx = match.frame_index(fid)
        assert bool(flags.ball_speed_implausible[idx]) is True

    assert ps.metadata.is_estimated is True
    assert sum(ps.metadata.counts_dict().values()) == match.n_frames
    np.testing.assert_allclose(sum(ps.metadata.percentages_dict().values()), 100.0)
