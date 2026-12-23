"""Unit tests for Phase 16A broadcast-CV adapter contract & provenance rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tactiq.loading import (
    HomographyQualityFlag,
    compute_camera_polygon,
    load_broadcast_cv_clip,
    project_pixel_points,
    summarize_cv_clip_audit,
)
from tactiq.tracking import EstimateSource, FrameFlag, ObservationStatus, ParticipationStatus


def _affine_pixel_to_pitch_h() -> list[list[float]]:
    """Simple invertible 1280x720 -> metric_center transform (approx 60 m wide x 34 m tall)."""
    return [
        [0.05, 0.0, -32.0],
        [0.0, -0.05, 18.0],
        [0.0, 0.0, 1.0],
    ]


def _write_fixture_clip(tmp_path: Path) -> Path:
    h_ok = _affine_pixel_to_pitch_h()
    h_sing = [[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]]
    payload = {
        "clip_id": "synth_cv_clip_01",
        "source_video": "synth_30s.mp4",
        "fps": 25.0,
        "image_width": 1280,
        "image_height": 720,
        "pitch_length_m": 105.0,
        "pitch_width_m": 68.0,
        "dimensions_verified": False,
        "frames": [
            # Frame 0: valid homography, 1 detected home, 1 tracker-predicted away, 1 OOB detected
            {
                "frame_id": 0,
                "timestamp_s": 0.0,
                "period": 1,
                "homography_px_to_pitch": h_ok,
                "reproj_error_m": 0.35,
                "reproj_error_px": 2.4,
                "homography_inliers": 12,
                "camera_present": True,
                "tracks": [
                    {
                        "track_id": "t1",
                        "team_id": "home",
                        "bbox_xyxy": [600, 300, 620, 350],
                        "foot_px": [640, 360],
                        "confidence": 0.91,
                        "is_detected": True,
                    },
                    {
                        "track_id": "t2",
                        "team_id": "away",
                        "bbox_xyxy": [700, 310, 720, 360],
                        "foot_px": [740, 360],
                        "confidence": 0.55,
                        "is_detected": False,
                        "estimate_source": "EXTRAPOLATED",
                    },
                    {
                        "track_id": "t3",
                        "team_id": "home",
                        "bbox_xyxy": [10, 10, 30, 50],
                        "foot_px": [1800, 360],  # projects to x = +58 m (OOB, must NOT clip)
                        "confidence": 0.80,
                        "is_detected": True,
                    },
                ],
                "ball": {
                    "foot_px": [640, 360],
                    "confidence": 0.72,
                    "is_detected": True,
                },
            },
            # Frame 1: high reprojection error -> must mask out of OBSERVED TrackingData
            {
                "frame_id": 1,
                "timestamp_s": 0.04,
                "period": 1,
                "homography_px_to_pitch": h_ok,
                "reproj_error_m": 3.5,
                "reproj_error_px": 14.0,
                "homography_inliers": 10,
                "tracks": [
                    {
                        "track_id": "t1",
                        "team_id": "home",
                        "foot_px": [640, 360],
                        "confidence": 0.88,
                        "is_detected": True,
                    },
                ],
            },
            # Frame 2: missing homography (camera cut) + team unresolved
            {
                "frame_id": 2,
                "timestamp_s": 0.08,
                "period": 1,
                "homography_px_to_pitch": None,
                "tracks": [
                    {
                        "track_id": "t4",
                        "team_id": None,
                        "pitch_xy": [1.0, 2.0],
                        "is_detected": False,
                    }
                ],
            },
            # Frame 3: singular determinant homography
            {
                "frame_id": 3,
                "timestamp_s": 0.12,
                "period": 1,
                "homography_px_to_pitch": h_sing,
                "homography_inliers": 2,
                "tracks": [
                    {
                        "track_id": "t1",
                        "team_id": "home",
                        "foot_px": [640, 360],
                        "is_detected": True,
                    }
                ],
            },
        ],
    }
    clip_path = tmp_path / "clip.json"
    clip_path.write_text(json.dumps(payload), encoding="utf-8")
    return clip_path


def test_project_pixel_points_and_camera_polygon() -> None:
    h = np.asarray(_affine_pixel_to_pitch_h(), dtype=np.float64)
    pts = project_pixel_points(np.array([[640.0, 360.0], [1800.0, 360.0]]), h)
    np.testing.assert_allclose(pts[0], [0.0, 0.0])
    np.testing.assert_allclose(pts[1], [58.0, 0.0])  # unclipped OOB

    poly = compute_camera_polygon(1280.0, 720.0, h)
    assert poly.shape == (4, 2)
    np.testing.assert_allclose(poly[0], [-32.0, 18.0])  # TL
    np.testing.assert_allclose(poly[2], [32.0, -18.0])  # BR

    # Singular matrix yields NaNs cleanly
    h_sing = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.all(np.isnan(project_pixel_points(np.array([[10.0, 20.0]]), h_sing)))


def test_broadcast_cv_provenance_immutability_and_flags(tmp_path: Path) -> None:
    clip_path = _write_fixture_clip(tmp_path)
    tr, ex = load_broadcast_cv_clip(clip_path, max_reproj_error_m=1.0, max_reproj_error_px=8.0)

    # Read-only immutability on TrackingData & every BroadcastCVExtras array
    assert not tr.player_xy.flags.writeable
    for name in (
        "homography_matrix",
        "homography_valid",
        "reproj_error_m",
        "reproj_error_px",
        "homography_inliers",
        "homography_flags",
        "camera_present",
        "camera_polygon",
        "player_bbox_xyxy",
        "player_det_conf",
        "model_player_xy",
        "player_estimate_source",
        "ball_det_conf",
        "model_ball_xy",
        "ball_estimate_source",
    ):
        arr = getattr(ex, name)
        assert not arr.flags.writeable, f"{name} must be read-only"
        with pytest.raises(ValueError):
            arr.flat[0] = 0

    # Metadata & participation rules (DEC-008)
    assert tr.coordinate_spec.pitch_dimensions_source == "assumed"
    assert np.all(tr.player_part_status == ParticipationStatus.UNKNOWN)

    # Slot order is sorted track IDs: ['t1', 't2', 't3', 't4']
    # Frame 0: t1 detected OBSERVED, t2 EXTRAPOLATED (isolated in extras), t3 OOB unclipped
    assert tr.player_obs_status[0, 0] == ObservationStatus.OBSERVED
    np.testing.assert_allclose(tr.player_xy[0, 0], [0.0, 0.0])
    assert ex.player_estimate_source[0, 0] == EstimateSource.NONE

    assert tr.player_obs_status[0, 1] == ObservationStatus.MISSING
    assert np.all(np.isnan(tr.player_xy[0, 1]))
    assert ex.player_estimate_source[0, 1] == EstimateSource.EXTRAPOLATED
    np.testing.assert_allclose(ex.model_player_xy[0, 1], [5.0, 0.0])

    assert tr.player_obs_status[0, 2] == ObservationStatus.OBSERVED
    np.testing.assert_allclose(tr.player_xy[0, 2], [58.0, 0.0])
    assert (tr.frame_flags[0] & FrameFlag.OOB_PLAYER) != 0
    assert tr.ball_obs_status[0] == ObservationStatus.OBSERVED

    # Frame 1: high reproj error masks out OBSERVED coordinates
    assert not ex.homography_valid[1]
    assert (ex.homography_flags[1] & HomographyQualityFlag.HIGH_REPROJ_ERROR) != 0
    assert tr.player_obs_status[1, 0] == ObservationStatus.MISSING
    assert np.all(np.isnan(tr.player_xy[1, 0]))
    assert (ex.homography_flags[1] & HomographyQualityFlag.BALL_UNRESOLVED) != 0

    # Frame 2: missing homography + team unresolved + MODEL_ESTIMATED sidecar preserved
    assert not ex.homography_valid[2]
    assert not ex.camera_present[2]
    assert (ex.homography_flags[2] & HomographyQualityFlag.NO_HOMOGRAPHY) != 0
    assert (ex.homography_flags[2] & HomographyQualityFlag.TEAM_UNRESOLVED) != 0
    assert tr.player_obs_status[2, 3] == ObservationStatus.MISSING
    assert ex.player_estimate_source[2, 3] == EstimateSource.MODEL_ESTIMATED
    np.testing.assert_allclose(ex.model_player_xy[2, 3], [1.0, 2.0])

    # Frame 3: degenerate determinant + low inliers
    assert not ex.homography_valid[3]
    assert (ex.homography_flags[3] & HomographyQualityFlag.DEGENERATE_DET) != 0
    assert (ex.homography_flags[3] & HomographyQualityFlag.LOW_INLIERS) != 0
    assert np.all(np.isnan(ex.camera_polygon[3]))

    # Audit summary is strictly JSON-serializable and accurate
    summary = summarize_cv_clip_audit(tr, ex)
    json.dumps(summary)
    assert summary["n_frames"] == 4
    assert summary["homography_valid_pct"] == 25.0
    assert summary["n_model_estimated_cells"] == 1
    assert summary["n_extrapolated_cells"] == 1
    assert summary["homography_flag_counts"]["NO_HOMOGRAPHY"] == 1
    assert summary["homography_flag_counts"]["HIGH_REPROJ_ERROR"] == 1
    assert summary["homography_flag_counts"]["DEGENERATE_DET"] == 1
