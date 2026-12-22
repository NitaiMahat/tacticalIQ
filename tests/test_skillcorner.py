"""Unit and integration tests for SkillCorner Open Data loader (DEC-008)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tactiq.loading import SkillCornerExtras, load_skillcorner_match
from tactiq.tracking import EstimateSource, ObservationStatus, ParticipationStatus

ROOT = Path(__file__).resolve().parents[1]
SC_SAMPLE_DIR = ROOT / "data/raw/skillcorner/match_1996435"


def _write_synthetic_skillcorner_dir(tmp_path: Path) -> Path:
    mdir = tmp_path / "match_999"
    mdir.mkdir()
    meta = {
        "id": 999,
        "pitch_length": 106,
        "pitch_width": 68,
        "home_team": {"id": 10, "name": "Home FC"},
        "away_team": {"id": 20, "name": "Away FC"},
        "home_team_side": ["left_to_right", "right_to_left"],
        "players": [
            {
                "id": 101,
                "team_id": 10,
                "number": 1,
                "short_name": "H. GK",
                "player_role": {"acronym": "GK"},
                "playing_time": {
                    "by_period": [
                        {"name": "period_1", "start_frame": 10, "end_frame": 11},
                        {"name": "period_2", "start_frame": 20, "end_frame": 20},
                    ]
                },
            },
            {
                "id": 102,
                "team_id": 10,
                "number": 9,
                "short_name": "H. ST",
                "player_role": {"acronym": "CF"},
                "playing_time": {
                    "by_period": [{"name": "period_1", "start_frame": 10, "end_frame": 10}]
                },
            },
            {
                # Unused sub without playing_time -> must remain UNKNOWN
                "id": 103,
                "team_id": 10,
                "number": 12,
                "short_name": "H. Bench",
                "player_role": {"acronym": "CM"},
                "playing_time": {"by_period": []},
            },
            {
                "id": 201,
                "team_id": 20,
                "number": 1,
                "short_name": "A. GK",
                "player_role": {"acronym": "GK"},
                "playing_time": {
                    "by_period": [
                        {"name": "period_1", "start_frame": 10, "end_frame": 11},
                        {"name": "period_2", "start_frame": 20, "end_frame": 20},
                    ]
                },
            },
        ],
    }
    (mdir / "999_match.json").write_text(json.dumps(meta), encoding="utf-8")

    cam_ok = {
        "x_top_left": -30.0,
        "y_top_left": 35.0,
        "x_bottom_left": -10.0,
        "y_bottom_left": -34.0,
        "x_bottom_right": 10.0,
        "y_bottom_right": -34.0,
        "x_top_right": 30.0,
        "y_top_right": 35.0,
    }
    cam_none = dict.fromkeys(cam_ok, None)
    lines = [
        # Pre-kickoff padding (period=None) -> skipped by default keep_only_in_period=True
        {
            "frame": 0,
            "timestamp": None,
            "period": None,
            "ball_data": {"x": None, "y": None, "z": None, "is_detected": None},
            "image_corners_projection": cam_none,
            "player_data": [],
        },
        # Period 1, frame 10: H.GK detected, H.ST extrapolated, A.GK detected, ball detected
        {
            "frame": 10,
            "timestamp": "00:00:00.00",
            "period": 1,
            "ball_data": {"x": 1.0, "y": 2.0, "z": 0.3, "is_detected": True},
            "image_corners_projection": cam_ok,
            "player_data": [
                {"player_id": 101, "x": -45.0, "y": 0.5, "is_detected": True},
                {"player_id": 102, "x": 12.5, "y": -20.0, "is_detected": False},
                {"player_id": 201, "x": 46.0, "y": -0.2, "is_detected": True},
            ],
        },
        # Period 1, frame 11: camera cut (no cam poly), ball extrapolated
        {
            "frame": 11,
            "timestamp": "00:00:00.10",
            "period": 1,
            "ball_data": {"x": 3.0, "y": 4.0, "z": 1.1, "is_detected": False},
            "image_corners_projection": cam_none,
            "player_data": [
                {"player_id": 101, "x": -44.0, "y": 0.6, "is_detected": False},
                {"player_id": 201, "x": 45.5, "y": 0.1, "is_detected": False},
            ],
        },
        # Period 2, frame 20: camera present again, ball missing
        {
            "frame": 20,
            "timestamp": "00:00:00.00",
            "period": 2,
            "ball_data": {"x": None, "y": None, "z": None, "is_detected": None},
            "image_corners_projection": cam_ok,
            "player_data": [
                {"player_id": 101, "x": 46.0, "y": 0.0, "is_detected": True},
                {"player_id": 201, "x": -46.0, "y": 0.0, "is_detected": True},
            ],
        },
    ]
    with (mdir / "999_tracking_extrapolated.jsonl").open("w", encoding="utf-8") as fh:
        for obj in lines:
            fh.write(json.dumps(obj) + "\n")
    return mdir


def test_detected_only_masking_participation_and_extras(tmp_path: Path) -> None:
    mdir = _write_synthetic_skillcorner_dir(tmp_path)
    tracking, extras = load_skillcorner_match(
        mdir, mode="detected_only", verify_checksums=False, include_companion_events=False
    )
    assert isinstance(extras, SkillCornerExtras)
    assert tracking.n_frames == 3
    assert tracking.n_players == 4
    assert tracking.coordinate_spec.origin == "center"
    assert tracking.coordinate_spec.unit == "meters"
    assert tracking.coordinate_spec.y_direction == "up"
    assert tracking.coordinate_spec.pitch_length_m == 106.0
    assert tracking.coordinate_spec.pitch_width_m == 68.0
    assert tracking.coordinate_spec.pitch_dimensions_source == "provider_documented"

    # Strict monotonicity across period reset
    assert list(tracking.frame_ids) == [10, 11, 20]
    assert np.all(np.diff(tracking.timestamps_s) > 0)

    # Check player 102 (slot 1): extrapolated at frame 10 -> NaN/MISSING in TrackingData,
    # preserved in SkillCornerExtras tagged EstimateSource.EXTRAPOLATED
    s102 = tracking.player_slot_index("102")
    assert tracking.player_obs_status[0, s102] == ObservationStatus.MISSING
    assert np.all(np.isnan(tracking.player_xy[0, s102]))
    assert extras.player_estimate_source[0, s102] == EstimateSource.EXTRAPOLATED
    np.testing.assert_allclose(extras.extrapolated_player_xy[0, s102], [12.5, -20.0])

    # Detected player 101 (slot 0) at frame 10: OBSERVED, EstimateSource.NONE
    s101 = tracking.player_slot_index("101")
    assert tracking.player_obs_status[0, s101] == ObservationStatus.OBSERVED
    np.testing.assert_allclose(tracking.player_xy[0, s101], [-45.0, 0.5])
    assert extras.player_estimate_source[0, s101] == EstimateSource.NONE
    assert np.all(np.isnan(extras.extrapolated_player_xy[0, s101]))

    # Authoritative playing_time mapping
    assert tracking.player_part_status[0, s102] == ParticipationStatus.CONFIRMED_ACTIVE
    assert tracking.player_part_status[1, s102] == ParticipationStatus.CONFIRMED_INACTIVE
    assert tracking.player_part_status[2, s102] == ParticipationStatus.CONFIRMED_INACTIVE
    s103 = tracking.player_slot_index("103")
    assert np.all(tracking.player_part_status[:, s103] == ParticipationStatus.UNKNOWN)

    # Ball status separation: detected, extrapolated, missing
    assert list(tracking.ball_obs_status) == [
        ObservationStatus.OBSERVED,
        ObservationStatus.MISSING,
        ObservationStatus.MISSING,
    ]
    assert list(extras.ball_estimate_source) == [
        EstimateSource.NONE,
        EstimateSource.EXTRAPOLATED,
        EstimateSource.NONE,
    ]
    np.testing.assert_allclose(extras.extrapolated_ball_xy[1], [3.0, 4.0])
    np.testing.assert_allclose(extras.ball_z[:2], [0.3, 1.1], rtol=1e-5)
    assert np.isnan(extras.ball_z[2])

    # Camera polygon shapes, dtypes, and read-only enforcement
    assert extras.camera_polygon.shape == (3, 4, 2)
    assert extras.camera_polygon.dtype == np.float32
    assert extras.camera_present.shape == (3,)
    assert extras.camera_present.dtype == bool
    assert list(extras.camera_present) == [True, False, True]
    assert not extras.camera_polygon.flags.writeable
    assert not extras.camera_present.flags.writeable
    assert not extras.extrapolated_player_xy.flags.writeable
    assert not extras.player_estimate_source.flags.writeable
    assert not extras.ball_z.flags.writeable

    with pytest.raises(ValueError, match="Unsupported mode"):
        load_skillcorner_match(mdir, mode="include_extrapolated", verify_checksums=False)  # type: ignore[arg-type]


@pytest.mark.skipif(not SC_SAMPLE_DIR.exists(), reason="SkillCorner match 1996435 not present")
def test_integration_skillcorner_match_1996435() -> None:
    tracking, extras = load_skillcorner_match(SC_SAMPLE_DIR, mode="detected_only")
    assert tracking.n_frames == 57602
    assert tracking.n_players == 36
    assert tracking.metadata.sampling_rate_hz == 10.0
    assert tracking.coordinate_spec.pitch_length_m == 105.0
    assert tracking.coordinate_spec.pitch_width_m == 68.0
    assert int(extras.camera_present.sum()) == 38270
    assert extras.camera_polygon.shape == (57602, 4, 2)
    assert (extras.player_estimate_source == EstimateSource.EXTRAPOLATED).sum() == 327537
    assert (tracking.player_obs_status == ObservationStatus.OBSERVED).sum() == 630145
    assert tracking.events is not None and len(tracking.events) == 5171
    assert extras.phases_of_play is not None and len(extras.phases_of_play) == 442
