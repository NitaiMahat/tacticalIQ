"""Broadcast-CV clip adapter contract returning read-only TrackingData + BroadcastCVExtras.

Zero external CV dependencies (pure NumPy + stdlib JSON) so the core `tactiq` package
stays lightweight. Any upstream detector/tracker/calibrator (e.g., YOLO + ByteTrack +
homography estimator) emits a single JSON clip artifact matching the documented schema,
and `load_broadcast_cv_clip` maps it non-destructively into TactIQ's DEC-008 core.

Provenance rules (matching `SkillCornerExtras`):
  - Only directly detected observations (`is_detected=True`) projected through a **valid**
    homography (`homography_valid=True`) enter `TrackingData.player_xy` as
    `ObservationStatus.OBSERVED` with `EstimateSource.NONE`.
  - Tracker-predicted/extrapolated positions (`is_detected=False`) stay `NaN` /
    `ObservationStatus.MISSING` inside `TrackingData` and are isolated inside
    `BroadcastCVExtras.model_player_xy` with `EstimateSource.MODEL_ESTIMATED` or
    `EXTRAPOLATED`.
  - Frames failing homography quality checks (missing matrix, singular determinant,
    low inliers, or residual exceeding configured thresholds) are flagged via
    `HomographyQualityFlag` and excluded from `OBSERVED` pitch coordinates.
  - `ParticipationStatus` stays `UNKNOWN` unless explicitly confirmed.
  - Out-of-bounds pitch projections are preserved unclipped and flagged via `FrameFlag`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntFlag
from pathlib import Path

import numpy as np

from tactiq.tracking import (
    AttackingDirectionInfo,
    CoordinateSpec,
    EstimateSource,
    FrameFlag,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    _freeze_array,
    classify_coord_pairs,
)

CV_SCHEMA_VERSION = "1.0.0"


class HomographyQualityFlag(IntFlag):
    """Per-frame bitmask documenting camera-cut and homography-registration quality."""

    NONE = 0
    NO_HOMOGRAPHY = 1 << 0
    DEGENERATE_DET = 1 << 1
    LOW_INLIERS = 1 << 2
    HIGH_REPROJ_ERROR = 1 << 3
    TEAM_UNRESOLVED = 1 << 4
    BALL_UNRESOLVED = 1 << 5


@dataclass(frozen=True)
class BroadcastCVExtras:
    """Read-only broadcast CV sidecar arrays kept separate from TrackingData.

    Mirrors `SkillCornerExtras`: preserves homography matrices/residuals, raw image-space
    bounding boxes, detector confidences, projected camera frustum polygons, and
    tracker-predicted (`is_detected=False`) pitch coordinates separately from observed
    `TrackingData` arrays.
    """

    homography_matrix: np.ndarray  # [T, 3, 3] float64 (pixel -> metric_center m)
    homography_valid: np.ndarray  # [T] bool
    reproj_error_m: np.ndarray  # [T] float64 (NaN when unavailable)
    reproj_error_px: np.ndarray  # [T] float64 (NaN when unavailable)
    homography_inliers: np.ndarray  # [T] int32 (-1 when unavailable)
    homography_flags: np.ndarray  # [T] uint16 (HomographyQualityFlag)
    camera_present: np.ndarray  # [T] bool
    camera_polygon: np.ndarray  # [T, 4, 2] float64 [TL, BL, BR, TR] in metric_center m
    player_bbox_xyxy: np.ndarray  # [T, N, 4] float32 (image pixels)
    player_det_conf: np.ndarray  # [T, N] float32
    model_player_xy: np.ndarray  # [T, N, 2] float32/float64 (NaN unless MODEL_ESTIMATED/EXTRAP)
    player_estimate_source: np.ndarray  # [T, N] uint8 (EstimateSource)
    ball_det_conf: np.ndarray  # [T] float32
    model_ball_xy: np.ndarray  # [T, 2] float32/float64
    ball_estimate_source: np.ndarray  # [T] uint8 (EstimateSource)

    def __post_init__(self) -> None:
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
            object.__setattr__(self, name, _freeze_array(getattr(self, name)))


def project_pixel_points(
    points_px: np.ndarray,
    homography_px_to_pitch: np.ndarray,
    *,
    min_abs_w: float = 1e-9,
    min_abs_det: float = 1e-12,
) -> np.ndarray:
    """Project 2D image-pixel points `[K, 2]` into pitch coordinates via `3x3` `H_t`.

    Returns `NaN` pairs if `H_t` is non-finite/singular or a point lies on the vanishing
    line (`|w| < min_abs_w`). Never clips out-of-bounds pitch projections.
    """
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_px must have shape [K, 2], got {pts.shape}")
    out = np.full(pts.shape, np.nan, dtype=np.float64)
    if pts.shape[0] == 0:
        return out

    h = np.asarray(homography_px_to_pitch, dtype=np.float64)
    if h.shape != (3, 3) or not np.all(np.isfinite(h)):
        return out
    if abs(float(np.linalg.det(h))) < min_abs_det:
        return out

    finite = np.all(np.isfinite(pts), axis=1)
    if not np.any(finite):
        return out
    homog = np.column_stack([pts[finite], np.ones(int(finite.sum()), dtype=np.float64)])
    proj = homog @ h.T
    w = proj[:, 2]
    ok_w = np.abs(w) >= min_abs_w
    idx = np.flatnonzero(finite)[ok_w]
    out[idx, 0] = proj[ok_w, 0] / w[ok_w]
    out[idx, 1] = proj[ok_w, 1] / w[ok_w]
    return out


def compute_camera_polygon(
    image_width: float,
    image_height: float,
    homography_px_to_pitch: np.ndarray,
) -> np.ndarray:
    """Project image corners `[TL, BL, BR, TR]` into `metric_center` pitch coordinates."""
    corners = np.array(
        [
            [0.0, 0.0],
            [0.0, float(image_height)],
            [float(image_width), float(image_height)],
            [float(image_width), 0.0],
        ],
        dtype=np.float64,
    )
    return project_pixel_points(corners, homography_px_to_pitch)


def _evaluate_homography(
    h_raw: object,
    reproj_m: float,
    reproj_px: float,
    inliers: int,
    *,
    max_reproj_error_m: float,
    max_reproj_error_px: float,
    min_inliers: int,
    min_abs_det: float = 1e-12,
) -> tuple[np.ndarray, bool, int]:
    """Validate one frame's homography matrix and return `(H [3,3], valid, flags)`."""
    if h_raw is None:
        return (
            np.full((3, 3), np.nan, dtype=np.float64),
            False,
            int(HomographyQualityFlag.NO_HOMOGRAPHY),
        )
    h = np.asarray(h_raw, dtype=np.float64)
    if h.shape != (3, 3) or not np.all(np.isfinite(h)):
        return (
            np.full((3, 3), np.nan, dtype=np.float64),
            False,
            int(HomographyQualityFlag.DEGENERATE_DET),
        )

    flags = int(HomographyQualityFlag.NONE)
    if abs(float(np.linalg.det(h))) < min_abs_det:
        flags |= int(HomographyQualityFlag.DEGENERATE_DET)
    if inliers >= 0 and inliers < min_inliers:
        flags |= int(HomographyQualityFlag.LOW_INLIERS)
    if np.isfinite(reproj_m) and reproj_m > max_reproj_error_m:
        flags |= int(HomographyQualityFlag.HIGH_REPROJ_ERROR)
    if np.isfinite(reproj_px) and reproj_px > max_reproj_error_px:
        flags |= int(HomographyQualityFlag.HIGH_REPROJ_ERROR)

    valid = flags == 0
    return h, valid, flags


def _parse_estimate_source(raw: object, *, is_detected: bool) -> EstimateSource:
    if is_detected:
        return EstimateSource.NONE
    if raw is None:
        return EstimateSource.MODEL_ESTIMATED
    text = str(raw).strip().upper()
    if text == "EXTRAPOLATED":
        return EstimateSource.EXTRAPOLATED
    if text == "INTERPOLATED":
        return EstimateSource.INTERPOLATED
    return EstimateSource.MODEL_ESTIMATED


def _compute_cv_frame_flags(
    player_obs: np.ndarray,
    ball_obs: np.ndarray,
    player_xy: np.ndarray,
    ball_xy: np.ndarray,
    home_slots: np.ndarray,
    away_slots: np.ndarray,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    n_frames = player_xy.shape[0]
    flags = np.zeros(n_frames, dtype=np.uint16)
    p_comp = player_obs == ObservationStatus.OBSERVED
    p_part = player_obs == ObservationStatus.PARTIAL_PAIR
    if home_slots.size > 0:
        h_cnt = p_comp[:, home_slots].sum(axis=1)
        flags[h_cnt < 11] |= np.uint16(FrameFlag.TEAM_COUNT_LT_11)
        flags[h_cnt > 11] |= np.uint16(FrameFlag.TEAM_COUNT_GT_11)
    if away_slots.size > 0:
        a_cnt = p_comp[:, away_slots].sum(axis=1)
        flags[a_cnt < 11] |= np.uint16(FrameFlag.TEAM_COUNT_LT_11)
        flags[a_cnt > 11] |= np.uint16(FrameFlag.TEAM_COUNT_GT_11)
    flags[np.any(p_part, axis=1)] |= np.uint16(FrameFlag.PARTIAL_PLAYER_PAIR)
    flags[ball_obs == ObservationStatus.PARTIAL_PAIR] |= np.uint16(FrameFlag.PARTIAL_BALL_PAIR)
    flags[ball_obs == ObservationStatus.MISSING] |= np.uint16(FrameFlag.BALL_MISSING)

    # Preserve OOB unclipped and flag explicitly
    with np.errstate(invalid="ignore"):
        oob_p = p_comp & (
            (np.abs(player_xy[..., 0]) > half_l) | (np.abs(player_xy[..., 1]) > half_w)
        )
        oob_b = (ball_obs == ObservationStatus.OBSERVED) & (
            (np.abs(ball_xy[:, 0]) > half_l) | (np.abs(ball_xy[:, 1]) > half_w)
        )
    flags[np.any(oob_p, axis=1)] |= np.uint16(FrameFlag.OOB_PLAYER)
    flags[oob_b] |= np.uint16(FrameFlag.OOB_BALL)
    return flags


def load_broadcast_cv_clip(
    clip_json_path: str | Path,
    *,
    max_reproj_error_m: float = 1.0,
    max_reproj_error_px: float = 8.0,
    min_inliers: int = 4,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    dimensions_verified: bool | None = None,
    coord_dtype: np.dtype | type[np.floating] = np.float32,
) -> tuple[TrackingData, BroadcastCVExtras]:
    """Load a standardized broadcast-CV clip JSON into read-only TrackingData + BroadcastCVExtras.

    Required top-level JSON keys:
      - `clip_id`: str
      - `fps`: float
      - `image_width`, `image_height`: int/float
      - `frames`: list of per-frame dicts containing `frame_id`, `timestamp_s`, `period`,
        `homography_px_to_pitch` (3x3 list or null), optional `reproj_error_m`,
        `reproj_error_px`, `homography_inliers`, `camera_present`, `tracks` (list of
        dicts with `track_id`, `team_id`, `bbox_xyxy`, `foot_px`, `confidence`,
        `is_detected`, optional `estimate_source`, optional `pitch_xy`), and optional
        `ball` dict (`foot_px` or `pitch_xy`, `confidence`, `is_detected`,
        `estimate_source`).
    """
    path = Path(clip_json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = raw.get("frames", [])
    if not frames:
        raise ValueError(f"Broadcast CV clip {path} contains no frames.")

    fps = float(raw["fps"])
    img_w = float(raw["image_width"])
    img_h = float(raw["image_height"])
    p_len = float(
        pitch_length_m if pitch_length_m is not None else raw.get("pitch_length_m", 105.0)
    )
    p_wid = float(pitch_width_m if pitch_width_m is not None else raw.get("pitch_width_m", 68.0))
    dim_ver = bool(
        dimensions_verified
        if dimensions_verified is not None
        else raw.get("dimensions_verified", False)
    )

    # Discover stable sorted player slots & teams
    team_ids_set: set[str] = set()
    track_team: dict[str, str] = {}
    for fr in frames:
        for trk in fr.get("tracks", []):
            tid_raw = trk.get("team_id")
            team_id = str(tid_raw) if tid_raw is not None else "unknown"
            tr_id = str(trk["track_id"])
            team_ids_set.add(team_id)
            if tr_id not in track_team or (track_team[tr_id] == "unknown" and team_id != "unknown"):
                track_team[tr_id] = team_id

    team_ids = sorted(team_ids_set) if team_ids_set else ["home", "away"]
    track_ids = sorted(track_team.keys())
    track_to_slot = {tid: i for i, tid in enumerate(track_ids)}

    n_frames = len(frames)
    n_players = len(track_ids)
    dt_f = np.dtype(coord_dtype)

    player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=dt_f)
    model_player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=dt_f)
    player_est_src = np.full((n_frames, n_players), EstimateSource.NONE, dtype=np.uint8)
    player_bbox = np.full((n_frames, n_players, 4), np.nan, dtype=np.float32)
    player_conf = np.full((n_frames, n_players), np.nan, dtype=np.float32)

    ball_xy = np.full((n_frames, 2), np.nan, dtype=dt_f)
    model_ball_xy = np.full((n_frames, 2), np.nan, dtype=dt_f)
    ball_est_src = np.full(n_frames, EstimateSource.NONE, dtype=np.uint8)
    ball_conf = np.full(n_frames, np.nan, dtype=np.float32)

    homog_mat = np.full((n_frames, 3, 3), np.nan, dtype=np.float64)
    homog_valid = np.zeros(n_frames, dtype=bool)
    reproj_m_arr = np.full(n_frames, np.nan, dtype=np.float64)
    reproj_px_arr = np.full(n_frames, np.nan, dtype=np.float64)
    inliers_arr = np.full(n_frames, -1, dtype=np.int32)
    homog_flags = np.zeros(n_frames, dtype=np.uint16)
    cam_present = np.zeros(n_frames, dtype=bool)
    cam_poly = np.full((n_frames, 4, 2), np.nan, dtype=np.float64)

    frame_ids = np.zeros(n_frames, dtype=np.int32)
    timestamps_s = np.zeros(n_frames, dtype=np.float64)
    periods = np.zeros(n_frames, dtype=np.uint8)

    for t, fr in enumerate(frames):
        frame_ids[t] = int(fr["frame_id"])
        timestamps_s[t] = float(fr.get("timestamp_s", frame_ids[t] / fps))
        periods[t] = int(fr.get("period", 1))

        rm = float(fr["reproj_error_m"]) if fr.get("reproj_error_m") is not None else float("nan")
        rp = float(fr["reproj_error_px"]) if fr.get("reproj_error_px") is not None else float("nan")
        inl = int(fr["homography_inliers"]) if fr.get("homography_inliers") is not None else -1
        reproj_m_arr[t] = rm
        reproj_px_arr[t] = rp
        inliers_arr[t] = inl

        h, h_ok, h_fl = _evaluate_homography(
            fr.get("homography_px_to_pitch"),
            rm,
            rp,
            inl,
            max_reproj_error_m=max_reproj_error_m,
            max_reproj_error_px=max_reproj_error_px,
            min_inliers=min_inliers,
        )
        homog_mat[t] = h
        homog_valid[t] = h_ok
        cp = bool(fr.get("camera_present", h_ok))
        cam_present[t] = cp
        if cp and np.all(np.isfinite(h)) and not (h_fl & int(HomographyQualityFlag.DEGENERATE_DET)):
            cam_poly[t] = compute_camera_polygon(img_w, img_h, h)

        tracks = fr.get("tracks", [])
        unresolved_team = False
        for trk in tracks:
            slot = track_to_slot[str(trk["track_id"])]
            if trk.get("team_id") is None or str(trk.get("team_id")) == "unknown":
                unresolved_team = True
            if trk.get("bbox_xyxy") is not None:
                player_bbox[t, slot] = np.asarray(trk["bbox_xyxy"], dtype=np.float32)
            if trk.get("confidence") is not None:
                player_conf[t, slot] = float(trk["confidence"])

            is_det = bool(trk.get("is_detected", True))
            pt_pitch: np.ndarray | None = None
            if trk.get("pitch_xy") is not None:
                pt_pitch = np.asarray(trk["pitch_xy"], dtype=np.float64)
            elif h_ok and trk.get("foot_px") is not None:
                pt_pitch = project_pixel_points(np.asarray([trk["foot_px"]], dtype=np.float64), h)[
                    0
                ]

            if pt_pitch is not None and np.all(np.isfinite(pt_pitch)):
                if is_det and h_ok:
                    player_xy[t, slot] = pt_pitch.astype(dt_f)
                    player_est_src[t, slot] = EstimateSource.NONE
                elif not is_det:
                    model_player_xy[t, slot] = pt_pitch.astype(dt_f)
                    player_est_src[t, slot] = np.uint8(
                        _parse_estimate_source(trk.get("estimate_source"), is_detected=False)
                    )
        if unresolved_team:
            h_fl |= int(HomographyQualityFlag.TEAM_UNRESOLVED)

        ball = fr.get("ball")
        ball_resolved = False
        if isinstance(ball, dict):
            if ball.get("confidence") is not None:
                ball_conf[t] = float(ball["confidence"])
            b_det = bool(ball.get("is_detected", True))
            b_pt: np.ndarray | None = None
            if ball.get("pitch_xy") is not None:
                b_pt = np.asarray(ball["pitch_xy"], dtype=np.float64)
            elif h_ok and ball.get("foot_px") is not None:
                b_pt = project_pixel_points(np.asarray([ball["foot_px"]], dtype=np.float64), h)[0]
            if b_pt is not None and np.all(np.isfinite(b_pt)):
                if b_det and h_ok:
                    ball_xy[t] = b_pt.astype(dt_f)
                    ball_est_src[t] = EstimateSource.NONE
                    ball_resolved = True
                elif not b_det:
                    model_ball_xy[t] = b_pt.astype(dt_f)
                    ball_est_src[t] = np.uint8(
                        _parse_estimate_source(ball.get("estimate_source"), is_detected=False)
                    )
        if not ball_resolved:
            h_fl |= int(HomographyQualityFlag.BALL_UNRESOLVED)

        homog_flags[t] = np.uint16(h_fl)

    player_obs = classify_coord_pairs(player_xy)
    ball_obs = classify_coord_pairs(ball_xy)
    player_part = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)

    teams = tuple(
        TeamMetadata(
            team_id=tid,
            raw_label=tid,
            name=tid,
            attacking_direction_by_period=(
                (int(p), AttackingDirectionInfo("unknown", "unknown")) for p in np.unique(periods)
            ),
        )
        for tid in team_ids
    )
    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=tid,
            team_id=track_team[tid],
            provider_label=tid,
            role_hint=None,
            role_source="unknown",
        )
        for i, tid in enumerate(track_ids)
    )

    home_slots = np.array(
        [p.slot_index for p in players if p.team_id == team_ids[0]], dtype=np.intp
    )
    away_slots = (
        np.array([p.slot_index for p in players if p.team_id == team_ids[1]], dtype=np.intp)
        if len(team_ids) > 1
        else np.array([], dtype=np.intp)
    )
    f_flags = _compute_cv_frame_flags(
        player_obs, ball_obs, player_xy, ball_xy, home_slots, away_slots, 0.5 * p_len, 0.5 * p_wid
    )

    tracking = TrackingData(
        player_xy=player_xy,
        player_obs_status=player_obs,
        player_part_status=player_part,
        ball_xy=ball_xy,
        ball_obs_status=ball_obs,
        frame_ids=frame_ids,
        timestamps_s=timestamps_s,
        periods=periods,
        frame_flags=f_flags,
        coordinate_spec=CoordinateSpec(
            unit="meters",
            origin="center",
            x_direction="right",
            y_direction="up",
            pitch_length_m=p_len,
            pitch_width_m=p_wid,
            pitch_dimensions_source="provider_documented" if dim_ver else "assumed",
        ),
        metadata=MatchMetadata(
            match_id=str(raw.get("clip_id", path.stem)),
            provider="broadcast_cv",
            sampling_rate_hz=fps,
            nominal_dt_s=1.0 / fps if fps > 0 else None,
            source_format=f"broadcast_cv_json_v{CV_SCHEMA_VERSION}",
            notes=(
                (
                    f"source_video={raw.get('source_video', 'unspecified')}; "
                    f"max_reproj_m={max_reproj_error_m}; max_reproj_px={max_reproj_error_px}; "
                    f"min_inliers={min_inliers}"
                ),
            ),
        ),
        teams=teams,
        players=players,
    )
    extras = BroadcastCVExtras(
        homography_matrix=homog_mat,
        homography_valid=homog_valid,
        reproj_error_m=reproj_m_arr,
        reproj_error_px=reproj_px_arr,
        homography_inliers=inliers_arr,
        homography_flags=homog_flags,
        camera_present=cam_present,
        camera_polygon=cam_poly,
        player_bbox_xyxy=player_bbox,
        player_det_conf=player_conf,
        model_player_xy=model_player_xy,
        player_estimate_source=player_est_src,
        ball_det_conf=ball_conf,
        model_ball_xy=model_ball_xy,
        ball_estimate_source=ball_est_src,
    )
    return tracking, extras


def summarize_cv_clip_audit(tracking: TrackingData, extras: BroadcastCVExtras) -> dict[str, object]:
    """Produce a JSON-serializable single-clip audit summary for Phase 16A reports."""
    obs = tracking.player_obs_status == ObservationStatus.OBSERVED
    n_t = tracking.n_frames
    rm_fin = extras.reproj_error_m[np.isfinite(extras.reproj_error_m)]
    rp_fin = extras.reproj_error_px[np.isfinite(extras.reproj_error_px)]
    flag_counts = {
        fl.name: int(np.sum((extras.homography_flags & np.uint16(fl)) != 0))
        for fl in HomographyQualityFlag
        if fl != HomographyQualityFlag.NONE
    }
    return {
        "clip_id": tracking.metadata.match_id,
        "n_frames": n_t,
        "n_track_slots": tracking.n_players,
        "sampling_rate_hz": tracking.metadata.sampling_rate_hz,
        "pitch_dims_m": [
            tracking.coordinate_spec.pitch_length_m,
            tracking.coordinate_spec.pitch_width_m,
        ],
        "pitch_dimensions_source": tracking.coordinate_spec.pitch_dimensions_source,
        "homography_valid_pct": float(extras.homography_valid.mean() * 100.0) if n_t else 0.0,
        "camera_present_pct": float(extras.camera_present.mean() * 100.0) if n_t else 0.0,
        "mean_observed_tracks_per_valid_frame": (
            float(obs[extras.homography_valid].sum(axis=1).mean())
            if extras.homography_valid.any()
            else 0.0
        ),
        "n_model_estimated_cells": int(
            np.sum(extras.player_estimate_source == EstimateSource.MODEL_ESTIMATED)
        ),
        "n_extrapolated_cells": int(
            np.sum(extras.player_estimate_source == EstimateSource.EXTRAPOLATED)
        ),
        "ball_observed_pct": float(
            (tracking.ball_obs_status == ObservationStatus.OBSERVED).mean() * 100.0
        )
        if n_t
        else 0.0,
        "reproj_error_m_median": float(np.median(rm_fin)) if rm_fin.size else None,
        "reproj_error_m_p95": float(np.percentile(rm_fin, 95)) if rm_fin.size else None,
        "reproj_error_px_median": float(np.median(rp_fin)) if rp_fin.size else None,
        "reproj_error_px_p95": float(np.percentile(rp_fin, 95)) if rp_fin.size else None,
        "homography_flag_counts": flag_counts,
    }
