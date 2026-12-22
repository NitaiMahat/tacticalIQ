"""Unit and integration tests for TrackingData, coordinates, Metrica loader, and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from tactiq import (
    CoordinateSpec,
    FrameFlag,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    transform_tracking_coordinates,
    transform_xy,
)
from tactiq.loading import load_metrica_match
from tactiq.loading.metrica import _validate_and_merge_ball
from tactiq.visualization.animation import _split_trail_segments, animate_interval
from tactiq.visualization.pitch import plot_frame

ROOT = Path(__file__).resolve().parents[1]
GAME_1_DIR = ROOT / "data/raw/metrica/game_1"
GAME_2_DIR = ROOT / "data/raw/metrica/game_2"


def _make_synthetic_tracking(
    n_frames: int = 6,
    n_home: int = 3,
    n_away: int = 2,
    frame_ids: np.ndarray | None = None,
    timestamps_s: np.ndarray | None = None,
    dtype: np.dtype | type = np.float32,
) -> TrackingData:
    n_players = n_home + n_away
    fids = np.arange(10, 10 + n_frames, dtype=np.int32) if frame_ids is None else frame_ids
    ts = np.arange(n_frames, dtype=np.float64) * 0.1 if timestamps_s is None else timestamps_s
    periods = np.where(np.arange(n_frames) < max(1, n_frames // 2), 1, 2).astype(np.uint8)

    rng = np.random.default_rng(42)
    p_xy = rng.uniform(0.1, 0.9, size=(n_frames, n_players, 2)).astype(dtype)
    if n_frames >= 3 and n_players >= 2:
        p_xy[1, 0, :] = np.nan  # missing pair
        p_xy[2, 1, 0] = np.nan  # partial pair (x NaN, y finite)
        p_xy[0, 0, 0] = -0.03  # OOB negative x
        p_xy[0, 0, 1] = 1.05  # OOB positive y

    b_xy = rng.uniform(0.1, 0.9, size=(n_frames, 2)).astype(dtype)
    if n_frames >= 4:
        b_xy[2, :] = np.nan
    b_obs = np.where(
        np.isfinite(b_xy).all(axis=1),
        ObservationStatus.OBSERVED,
        np.where(
            np.isfinite(b_xy).any(axis=1), ObservationStatus.PARTIAL_PAIR, ObservationStatus.MISSING
        ),
    ).astype(np.uint8)
    p_obs = np.where(
        np.isfinite(p_xy).all(axis=-1),
        ObservationStatus.OBSERVED,
        np.where(
            np.isfinite(p_xy).any(axis=-1),
            ObservationStatus.PARTIAL_PAIR,
            ObservationStatus.MISSING,
        ),
    ).astype(np.uint8)
    p_part = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)
    flags = np.zeros(n_frames, dtype=np.uint16)

    teams = (
        TeamMetadata(team_id="home", raw_label="Home"),
        TeamMetadata(team_id="away", raw_label="Away"),
    )
    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=f"H{i + 1}" if i < n_home else f"A{i - n_home + 1}",
            team_id="home" if i < n_home else "away",
            jersey_number=i + 1,
            provider_label=f"P{i + 1}",
        )
        for i in range(n_players)
    )
    spec = CoordinateSpec(
        unit="normalized",
        origin="top_left",
        x_direction="right",
        y_direction="down",
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        pitch_dimensions_source="assumed",
        nominal_bounds=((0.0, 1.0), (0.0, 1.0)),
    )
    meta = MatchMetadata(match_id="synthetic_match", provider="synthetic", sampling_rate_hz=10.0)
    return TrackingData(
        player_xy=p_xy,
        player_obs_status=p_obs,
        player_part_status=p_part,
        ball_xy=b_xy,
        ball_obs_status=b_obs,
        frame_ids=fids,
        timestamps_s=ts,
        periods=periods,
        frame_flags=flags,
        coordinate_spec=spec,
        metadata=meta,
        teams=teams,
        players=players,
    )


def _write_metrica_fixture(
    directory: Path,
    home_rows: list[list[object]],
    away_rows: list[list[object]],
    event_rows: list[dict[str, object]],
    home_players: tuple[str, ...] = ("Player1", "Player2"),
    away_players: tuple[str, ...] = ("Player15", "Player16"),
) -> None:
    def _write_team(
        path: Path, team: str, players: tuple[str, ...], rows: list[list[object]]
    ) -> None:
        r1 = ["", "", ""]
        r2 = ["", "", ""]
        r3 = ["Period", "Frame", "Time [s]"]
        for idx, pid in enumerate(players, start=1):
            r1.extend([team, ""])
            r2.extend([str(idx), ""])
            r3.extend([pid, ""])
        r1.extend(["", ""])
        r2.extend(["", ""])
        r3.extend(["Ball", ""])
        lines = [",".join(r1), ",".join(r2), ",".join(r3)]
        for row in rows:
            lines.append(",".join("" if v is None else str(v) for v in row))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_team(directory / "Sample_RawTrackingData_Home_Team.csv", "Home", home_players, home_rows)
    _write_team(directory / "Sample_RawTrackingData_Away_Team.csv", "Away", away_players, away_rows)
    pd.DataFrame(event_rows).to_csv(directory / "Sample_RawEventsData.csv", index=False)


def test_frame_id_vs_array_index_and_team_selection():
    data = _make_synthetic_tracking(
        n_frames=5,
        n_home=3,
        n_away=2,
        frame_ids=np.array([100, 102, 105, 110, 111], dtype=np.int32),
    )
    assert data.n_frames == 5
    assert data.n_players == 5
    assert data.frame_index(105) == 2

    snap_by_idx = data.get_frame_by_index(2)
    snap_by_id = data.get_frame_by_id(105)
    assert snap_by_idx.frame_id == snap_by_id.frame_id == 105
    np.testing.assert_array_equal(snap_by_idx.player_xy, snap_by_id.player_xy)

    with pytest.raises(KeyError):
        data.get_frame_by_id(2)  # index 2 is NOT frame_id 2

    assert len(data.team_players("home")) == 3
    assert len(data.team_players("away")) == 2
    assert data.team_xy("home").shape == (5, 3, 2)
    assert data.team_xy("away").shape == (5, 2, 2)

    traj, obs = data.player_trajectory("H1")
    assert traj.shape == (5, 2)
    assert obs.shape == (5,)
    assert obs[1] == ObservationStatus.MISSING
    assert data.player_obs_status[2, 1] == ObservationStatus.PARTIAL_PAIR

    # Lazy long and wide views preserve partial pairs and missing values
    long_all = data.to_long_dataframe(observed_only=False)
    assert len(long_all) == 25
    long_obs = data.to_long_dataframe(observed_only=True)
    assert len(long_obs) == int(data.observed_player_mask().sum())
    wide = data.to_wide_dataframe(frame_indices=slice(0, 3), team_id="home")
    assert len(wide) == 3
    assert "H1_x" in wide.columns and "A1_x" not in wide.columns


def test_source_immutability_and_zero_copy_slice():
    data = _make_synthetic_tracking()
    with pytest.raises(ValueError, match="read-only"):
        data.player_xy[0, 0, 0] = 9.0
    with pytest.raises(ValueError, match="read-only"):
        data.ball_xy[0, 0] = 9.0
    with pytest.raises(ValueError, match="read-only"):
        data.get_frame_by_index(0).player_xy[0, 0] = 9.0

    sliced = data.slice_frames(11, 13)
    assert sliced.n_frames == 3
    assert np.shares_memory(sliced.player_xy, data.player_xy)

    metric = transform_tracking_coordinates(data, "metric_center")
    assert data.coordinate_spec.unit == "normalized"
    assert metric.coordinate_spec.unit == "meters"
    assert metric.coordinate_spec.origin == "center"
    assert not np.shares_memory(metric.player_xy, data.player_xy)


def test_validation_rejects_inconsistent_metadata_and_order():
    data = _make_synthetic_tracking()
    # Non-monotonic frame_ids
    with pytest.raises(ValueError, match="strictly increasing"):
        TrackingData(
            player_xy=data.player_xy.copy(),
            player_obs_status=data.player_obs_status.copy(),
            player_part_status=data.player_part_status.copy(),
            ball_xy=data.ball_xy.copy(),
            ball_obs_status=data.ball_obs_status.copy(),
            frame_ids=np.array([1, 3, 2, 4, 5, 6], dtype=np.int32),
            timestamps_s=data.timestamps_s.copy(),
            periods=data.periods.copy(),
            frame_flags=data.frame_flags.copy(),
            coordinate_spec=data.coordinate_spec,
            metadata=data.metadata,
            teams=data.teams,
            players=data.players,
        )
    # Wrong obs status
    bad_obs = data.player_obs_status.copy()
    bad_obs[1, 0] = ObservationStatus.OBSERVED
    with pytest.raises(ValueError, match="inconsistent"):
        TrackingData(
            player_xy=data.player_xy.copy(),
            player_obs_status=bad_obs,
            player_part_status=data.player_part_status.copy(),
            ball_xy=data.ball_xy.copy(),
            ball_obs_status=data.ball_obs_status.copy(),
            frame_ids=data.frame_ids.copy(),
            timestamps_s=data.timestamps_s.copy(),
            periods=data.periods.copy(),
            frame_flags=data.frame_flags.copy(),
            coordinate_spec=data.coordinate_spec,
            metadata=data.metadata,
            teams=data.teams,
            players=data.players,
        )
    # Bad player slot_index
    bad_players = list(data.players)
    bad_players[0] = PlayerMetadata(slot_index=9, player_id="H1", team_id="home")
    with pytest.raises(ValueError, match="slot_index"):
        TrackingData(
            player_xy=data.player_xy.copy(),
            player_obs_status=data.player_obs_status.copy(),
            player_part_status=data.player_part_status.copy(),
            ball_xy=data.ball_xy.copy(),
            ball_obs_status=data.ball_obs_status.copy(),
            frame_ids=data.frame_ids.copy(),
            timestamps_s=data.timestamps_s.copy(),
            periods=data.periods.copy(),
            frame_flags=data.frame_flags.copy(),
            coordinate_spec=data.coordinate_spec,
            metadata=data.metadata,
            teams=data.teams,
            players=tuple(bad_players),
        )


def test_coordinate_transforms_round_trip_nan_and_oob():
    pts = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [-0.05, 1.06],
            [np.nan, np.nan],
            [0.25, np.nan],
        ],
        dtype=np.float64,
    )
    center = transform_xy(
        pts, "normalized_top_left", "metric_center", 105.0, 68.0, dtype=np.float64
    )
    np.testing.assert_allclose(center[0], [-52.5, 34.0])
    np.testing.assert_allclose(center[1], [0.0, 0.0])
    np.testing.assert_allclose(center[2], [52.5, -34.0])
    np.testing.assert_allclose(center[3], [(-0.05 - 0.5) * 105.0, (0.5 - 1.06) * 68.0])
    assert np.isnan(center[4]).all()
    assert np.isfinite(center[5, 0]) and np.isnan(center[5, 1])

    for sys_b in ("metric_top_left", "metric_bottom_left", "metric_center"):
        fwd = transform_xy(pts, "normalized_top_left", sys_b, 105.0, 68.0, dtype=np.float64)
        inv = transform_xy(fwd, sys_b, "normalized_top_left", 105.0, 68.0, dtype=np.float64)
        np.testing.assert_allclose(inv[:4], pts[:4], atol=1e-12)
        assert np.isnan(inv[4]).all()
        assert np.isfinite(inv[5, 0]) and np.isnan(inv[5, 1])

    # float32 transform precision remains well under 1e-4 m
    f32 = transform_xy(
        pts[:4], "normalized_top_left", "metric_center", 105.0, 68.0, dtype=np.float32
    )
    back = transform_xy(f32, "metric_center", "normalized_top_left", 105.0, 68.0, dtype=np.float32)
    assert f32.dtype == np.float32
    np.testing.assert_allclose(back, pts[:4].astype(np.float32), atol=1e-5)


def test_ball_conflict_and_missingness_mismatch_raise():
    home = pd.DataFrame(
        {
            "Period": [1, 1],
            "Frame": [1, 2],
            "Time [s]": [0.04, 0.08],
            "Ball_x": [0.5, 0.6],
            "Ball_y": [0.5, 0.6],
        }
    )
    away_diff = pd.DataFrame(
        {
            "Period": [1, 1],
            "Frame": [1, 2],
            "Time [s]": [0.04, 0.08],
            "Ball_x": [0.5, 0.62],
            "Ball_y": [0.5, 0.6],
        }
    )
    with pytest.raises(ValueError, match="Conflicting Home vs Away ball"):
        _validate_and_merge_ball(home, away_diff, ball_tolerance=1e-6)

    away_nan = pd.DataFrame(
        {
            "Period": [1, 1],
            "Frame": [1, 2],
            "Time [s]": [0.04, 0.08],
            "Ball_x": [0.5, np.nan],
            "Ball_y": [0.5, np.nan],
        }
    )
    with pytest.raises(ValueError, match="mask mismatch"):
        _validate_and_merge_ball(home, away_nan, ball_tolerance=1e-6)


def test_metrica_loader_fixture_partial_overlap_and_sentinel(tmp_path):
    # Variable player counts (2 home, 2 away), partial coord pair, OOB, sentinel End Frame == 0
    home_rows = [
        [1, 1, 0.04, 0.10, 0.50, None, None, 0.50, 0.50],
        [1, 2, 0.08, 0.12, 1.05, 0.45, None, None, None],  # OOB + partial pair + ball missing
        [2, 3, 0.12, 0.88, 0.50, 0.46, 0.40, 0.40, 0.40],
    ]
    away_rows = [
        [1, 1, 0.04, 0.90, 0.50, 0.60, 0.40, 0.50, 0.50],
        [1, 2, 0.08, 0.89, 0.50, 0.61, 0.41, None, None],
        [2, 3, 0.12, 0.11, 0.50, 0.62, 0.42, 0.40, 0.40],
    ]
    events = [
        {
            "Team": "Away",
            "Type": "SET PIECE",
            "Subtype": "KICK OFF",
            "Period": 1,
            "Start Frame": 1,
            "Start Time [s]": 0.04,
            "End Frame": 0,
            "End Time [s]": 0.0,
            "From": "Player15",
            "To": None,
            "Start X": None,
            "Start Y": None,
            "End X": None,
            "End Y": None,
        },
        {
            "Team": "Home",
            "Type": "PASS",
            "Subtype": None,
            "Period": 2,
            "Start Frame": 3,
            "Start Time [s]": 0.12,
            "End Frame": 3,
            "End Time [s]": 0.12,
            "From": "Player1",
            "To": "Player2",
            "Start X": 0.4,
            "Start Y": 0.4,
            "End X": 0.46,
            "End Y": 0.4,
        },
    ]
    _write_metrica_fixture(tmp_path, home_rows, away_rows, events)
    match = load_metrica_match(tmp_path, match_id="fixture_1")

    assert match.player_xy.dtype == np.float32
    assert match.timestamps_s.dtype == np.float64
    assert match.player_xy.shape == (3, 4, 2)
    assert match.player_obs_status[1, 1] == ObservationStatus.PARTIAL_PAIR
    assert match.player_part_status.max() == ParticipationStatus.UNKNOWN
    assert match.ball_obs_status[1] == ObservationStatus.MISSING
    assert match.frame_flags[1] & FrameFlag.OOB_PLAYER
    assert match.frame_flags[1] & FrameFlag.PARTIAL_PLAYER_PAIR
    assert match.frame_flags[1] & FrameFlag.BALL_MISSING
    assert match.frame_flags[1] & FrameFlag.PERIOD_BOUNDARY
    assert match.events is not None
    assert bool(match.events.loc[0, "is_zero_end_frame_sentinel"]) is True
    assert pd.isna(match.events.loc[0, "end_frame_id"])
    assert int(match.events.loc[0, "end_frame_raw"]) == 0
    assert bool(match.events.loc[1, "is_zero_end_frame_sentinel"]) is False
    # Check GK-inferred direction is explicitly marked inferred
    assert match.teams[0].attacking_direction(1).source == "inferred_gk"
    assert match.teams[0].attacking_direction(1).direction == "+x"
    assert match.teams[0].attacking_direction(2).direction == "-x"


def test_trail_splitting_and_non_interactive_plots(tmp_path):
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=np.float64)
    obs = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)  # missing at index 2
    per = np.array([1, 1, 1, 1, 2, 2], dtype=np.uint8)  # period change at index 4
    segs = _split_trail_segments(xy, obs, per)
    # Expect [0..1] and [4..5] only (index 3 alone cannot form a segment across period break)
    assert len(segs) == 2
    np.testing.assert_array_equal(segs[0], xy[0:2])
    np.testing.assert_array_equal(segs[1], xy[4:6])

    data = _make_synthetic_tracking(n_frames=6)
    fig, _ = plot_frame(data, frame_id=10, save_path=tmp_path / "f10.png")
    plt.close(fig)
    fig_miss, _ = plot_frame(data, frame_id=12, save_path=tmp_path / "f12_miss.png")
    plt.close(fig_miss)
    assert (tmp_path / "f10.png").stat().st_size > 1000
    assert (tmp_path / "f12_miss.png").stat().st_size > 1000

    gif_path = tmp_path / "clip.gif"
    animate_interval(
        data, 10, 15, output_path=gif_path, target_fps=5.0, trail_duration_s=0.3, dpi=60
    )
    assert gif_path.stat().st_size > 500


@pytest.mark.skipif(not GAME_1_DIR.exists(), reason="Metrica Game 1 not present")
def test_integration_metrica_game_1_regression():
    m = load_metrica_match(GAME_1_DIR, match_id="metrica_game_1", verify_checksums=True)
    assert m.player_xy.shape == (145006, 28, 2)
    assert m.player_xy.dtype == np.float32
    assert m.timestamps_s.dtype == np.float64
    assert int((m.ball_obs_status == ObservationStatus.MISSING).sum()) == 56755
    assert int((m.frame_flags & FrameFlag.TEAM_COUNT_GT_11 != 0).sum()) == 6
    assert int((m.frame_flags & FrameFlag.OOB_PLAYER != 0).sum()) == 24422
    assert int((m.frame_flags & FrameFlag.OOB_BALL != 0).sum()) == 2423
    assert len(m.inferred_substitutions) == 6
    assert all(not s.confirmed and s.exact_coord_overlap for s in m.inferred_substitutions)
    assert m.events is not None and len(m.events) == 1745
    assert int(m.events["is_zero_end_frame_sentinel"].sum()) == 1
    assert np.all(m.player_part_status == ParticipationStatus.UNKNOWN)


@pytest.mark.skipif(not GAME_2_DIR.exists(), reason="Metrica Game 2 not present")
def test_integration_metrica_game_2_loads():
    m = load_metrica_match(GAME_2_DIR, match_id="metrica_game_2", verify_checksums=True)
    assert m.n_frames > 100000
    assert m.player_xy.dtype == np.float32
    assert m.timestamps_s.dtype == np.float64
    assert m.events is not None and len(m.events) > 0
