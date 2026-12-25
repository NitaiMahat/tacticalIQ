"""Universal broadcast-video pipeline wrapper for the TactIQ Streamlit demo (`demo/app.py`).

Uses pretrained **Soccana YOLOv11-pose** (29 standard FIFA pitch keypoints, trained on
SoccerNet; `soccana_keypoint.pt`, gitignored via `*.pt`) for universal camera calibration
across arbitrary broadcast angles (kickoff, midfield, penalty box, corner, any league),
bridged between keypoint keyframes with masked pitch-plane PyrLK optical flow.

Reuses TactIQ's DEC-008 modules (`src/tactiq/loading/broadcast_cv.py`,
`src/tactiq/loading/cv_postprocess.py`, `src/tactiq/imputation/baselines.py`,
and `src/tactiq/metrics/team_shape.py`) without mutating `data/raw/` or existing
Phase 2–16E outputs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from ultralytics import YOLO

from tactiq.imputation import constant_velocity_extrapolation
from tactiq.loading import (
    CV_SCHEMA_VERSION,
    HomographyQualityFlag,
    detect_shot_boundaries,
    filter_imputation_to_internal_gaps,
    load_broadcast_cv_clip,
    project_pixel_points,
    stitch_tracklets,
    summarize_cv_clip_audit,
)
from tactiq.metrics import compute_team_shape
from tactiq.tracking import ObservationStatus

ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = ROOT / "yolo11n.pt"
SOCCANA_WEIGHTS = ROOT / "soccana_keypoint.pt"
DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0
_HL = DEFAULT_PITCH_LENGTH_M / 2.0
_HW = DEFAULT_PITCH_WIDTH_M / 2.0
SEED = 42

# Exact 29-keypoint FIFA template matching Adit-jain/Soccana_Keypoint (verified against
# upstream tactical_analysis/homography.py), expressed in TactIQ metric_center (+x right, +y up).
SOCCANA_KP_METRIC_CENTER = np.array(
    [
        [-_HL, +_HW],  # 0: sideline_top_left
        [-_HL, +20.16],  # 1: big_rect_left_top_pt1 (goal line)
        [-_HL + 16.5, +20.16],  # 2: big_rect_left_top_pt2 (inner)
        [-_HL, -20.16],  # 3: big_rect_left_bottom_pt1 (goal line)
        [-_HL + 16.5, -20.16],  # 4: big_rect_left_bottom_pt2 (inner)
        [-_HL, +9.16],  # 5: small_rect_left_top_pt1 (goal line)
        [-_HL + 5.5, +9.16],  # 6: small_rect_left_top_pt2 (inner)
        [-_HL, -9.16],  # 7: small_rect_left_bottom_pt1 (goal line)
        [-_HL + 5.5, -9.16],  # 8: small_rect_left_bottom_pt2 (inner)
        [-_HL, -_HW],  # 9: sideline_bottom_left
        [-_HL + 11.0 + 9.15, 0.0],  # 10: left_semicircle_right
        [0.0, +_HW],  # 11: center_line_top
        [0.0, -_HW],  # 12: center_line_bottom
        [0.0, +9.15],  # 13: center_circle_top
        [0.0, -9.15],  # 14: center_circle_bottom
        [0.0, 0.0],  # 15: field_center
        [+_HL, +_HW],  # 16: sideline_top_right
        [+_HL, +20.16],  # 17: big_rect_right_top_pt1 (goal line)
        [+_HL - 16.5, +20.16],  # 18: big_rect_right_top_pt2 (inner)
        [+_HL, -20.16],  # 19: big_rect_right_bottom_pt1 (goal line)
        [+_HL - 16.5, -20.16],  # 20: big_rect_right_bottom_pt2 (inner)
        [+_HL, +9.16],  # 21: small_rect_right_top_pt1 (goal line)
        [+_HL - 5.5, +9.16],  # 22: small_rect_right_top_pt2 (inner)
        [+_HL, -9.16],  # 23: small_rect_right_bottom_pt1 (goal line)
        [+_HL - 5.5, -9.16],  # 24: small_rect_right_bottom_pt2 (inner)
        [+_HL, -_HW],  # 25: sideline_bottom_right
        [+_HL - 11.0 - 9.15, 0.0],  # 26: right_semicircle_left
        [-9.15, 0.0],  # 27: center_circle_left
        [+9.15, 0.0],  # 28: center_circle_right
    ],
    dtype=np.float64,
)

# BGR fallback colors aligned with Okabe-Ito colorblind-safe accents
_BGR_WHITE_TEAM = (250, 250, 250)
_BGR_WHITE_EDGE = (66, 41, 15)
_BGR_LIME_TEAM = (115, 158, 0)
_BGR_TEAM_A = (178, 114, 0)  # Okabe-Ito blue (#0072B2)
_BGR_TEAM_B = (0, 94, 213)  # Okabe-Ito vermilion (#D55E00)
_BGR_UNKNOWN = (170, 160, 150)
_BGR_BALL_OBS = (0, 159, 230)  # Okabe-Ito orange (#E69F00)
_BGR_PITCH_LINE = (233, 180, 86)  # Okabe-Ito sky blue (#56B4E9)
_BGR_ALERT = (0, 94, 213)

ProgressFn = Callable[[float, str], None]


def detect_compute_device() -> str:
    """Detect best available PyTorch compute device (`mps`, `cuda`, or `cpu`)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def has_soccana_weights() -> bool:
    """Return True if pretrained universal pitch-keypoint weights exist locally."""
    return SOCCANA_WEIGHTS.exists() and SOCCANA_WEIGHTS.stat().st_size > 10_000_000


def _emit(cb: ProgressFn | None, frac: float, msg: str) -> None:
    if cb is not None:
        cb(float(np.clip(frac, 0.0, 1.0)), msg)


def _make_tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    if w == 1920 and h == 1080:
        return [
            (0, 0, 1060, 620),
            (860, 0, 1920, 620),
            (0, 460, 1060, 1080),
            (860, 460, 1920, 1080),
        ]
    mx, my = int(w * 0.55), int(h * 0.57)
    ox, oy = int(w * 0.45), int(h * 0.43)
    return [(0, 0, mx, my), (ox, 0, w, my), (0, oy, mx, h), (ox, oy, w, h)]


def _green_pitch_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([28, 30, 35]), np.array([88, 255, 235]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num_lbl <= 1:
        return closed
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = (lbl == best).astype(np.uint8) * 255
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(main)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def _hsv_signature(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    small = cv2.resize(bgr, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel().astype(np.float64)
    hist /= max(hist.sum(), 1.0)
    return hist, float(np.mean(hsv[..., 2]))


def _homography_sane(
    h_i2p: np.ndarray,
    img_w: int,
    img_h: int,
) -> bool:
    """Reject degenerate, mirrored, or grossly impossible pitch-to-image mappings."""
    if not np.all(np.isfinite(h_i2p)):
        return False
    det = float(np.linalg.det(h_i2p))
    if abs(det) < 1e-12:
        return False
    # Check center + corners map inside reasonable bounds around a football pitch
    test_px = np.array(
        [[img_w * 0.5, img_h * 0.5], [img_w * 0.2, img_h * 0.7], [img_w * 0.8, img_h * 0.7]],
        dtype=np.float64,
    )
    pts_m = project_pixel_points(test_px, h_i2p)
    if not np.all(np.isfinite(pts_m)):
        return False
    if np.any(np.abs(pts_m[:, 0]) > 90.0) or np.any(np.abs(pts_m[:, 1]) > 75.0):
        return False
    # Check orientation: right image side must not collapse onto left side
    dx_m = float(pts_m[2, 0] - pts_m[1, 0])
    return 4.0 <= abs(dx_m) <= 130.0


def _estimate_homography_soccana(
    bgr: np.ndarray,
    kp_model: YOLO,
    device: str,
    *,
    conf_kp: float = 0.40,
    prev_h_i2p: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float, float, int]:
    """Universal 29-keypoint FIFA homography via Soccana YOLOv11-pose (`pixel -> metric_center`)."""
    res = kp_model.predict(bgr, device=device, conf=0.30, imgsz=640, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return None, float("nan"), float("nan"), 0
    kxy = res.keypoints.xy[0].cpu().numpy().astype(np.float64)
    kcf = res.keypoints.conf[0].cpu().numpy().astype(np.float64)
    mask = (kcf >= conf_kp) & (kxy[:, 0] > 2.0) & (kxy[:, 1] > 2.0)
    if int(mask.sum()) < 4:
        return None, float("nan"), float("nan"), int(mask.sum())

    # Reject near-collinear point sets (e.g., 4 points all on the halfway line)
    src_m = SOCCANA_KP_METRIC_CENTER[mask]
    dst_px = kxy[mask]
    if np.ptp(src_m[:, 0]) < 5.0 or np.ptp(src_m[:, 1]) < 5.0:
        return None, float("nan"), float("nan"), int(mask.sum())

    h_p2i, inl_m = cv2.findHomography(src_m, dst_px, cv2.RANSAC, ransacReprojThreshold=8.0)
    if h_p2i is None or inl_m is None or not np.all(np.isfinite(h_p2i)):
        return None, float("nan"), float("nan"), 0
    inl = inl_m.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < 4:
        return None, float("nan"), float("nan"), n_inl
    if np.ptp(src_m[inl, 0]) < 5.0 or np.ptp(src_m[inl, 1]) < 5.0:
        return None, float("nan"), float("nan"), n_inl

    # Refit cleanly on all RANSAC inliers
    if n_inl > 4:
        h_refit, _ = cv2.findHomography(src_m[inl], dst_px[inl], method=0)
        if h_refit is not None and np.all(np.isfinite(h_refit)):
            h_p2i = h_refit

    try:
        h_i2p = np.linalg.inv(h_p2i)
    except np.linalg.LinAlgError:
        return None, float("nan"), float("nan"), 0
    if abs(float(h_i2p[2, 2])) < 1e-12:
        return None, float("nan"), float("nan"), 0
    h_i2p /= h_i2p[2, 2]

    if not _homography_sane(h_i2p, bgr.shape[1], bgr.shape[0]):
        return None, float("nan"), float("nan"), 0

    # Reprojection residual on inliers
    ph = np.column_stack([src_m[inl], np.ones(n_inl)]) @ h_p2i.T
    px_err = np.linalg.norm(ph[:, :2] / ph[:, 2:3] - dst_px[inl], axis=1)
    med_px = float(np.median(px_err))
    if med_px > 18.0:
        return None, float("nan"), float("nan"), n_inl
    mh = project_pixel_points(dst_px[inl], h_i2p)
    med_m = float(np.median(np.linalg.norm(mh - src_m[inl], axis=1)))

    # Temporal jump guard against single-frame mislabeled keypoints
    if prev_h_i2p is not None:
        p_mid = np.array([[bgr.shape[1] * 0.5, bgr.shape[0] * 0.5]], dtype=np.float64)
        c_new = project_pixel_points(p_mid, h_i2p)[0]
        c_old = project_pixel_points(p_mid, prev_h_i2p)[0]
        if (
            np.all(np.isfinite(c_new))
            and np.all(np.isfinite(c_old))
            and float(np.linalg.norm(c_new - c_old)) > 14.0
            and (n_inl < 5 or med_px > 6.0)
        ):
            return None, float("nan"), float("nan"), n_inl

    return h_i2p, med_px, med_m, n_inl


def _track_pyrlk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pitch_mask: np.ndarray,
    prev_boxes: np.ndarray,
    curr_boxes: np.ndarray,
    h_prev: np.ndarray,
) -> tuple[np.ndarray | None, float, float, int]:
    h_im, w_im = prev_gray.shape[:2]
    mask = cv2.erode(pitch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    # Mask top/bottom broadcast HUD, scorebug, and watermark corners
    mask[: int(h_im * 0.12), :] = 0
    mask[int(h_im * 0.89) :, :] = 0
    mask[int(h_im * 0.78) :, int(w_im * 0.76) :] = 0
    mask[int(h_im * 0.82) :, : int(w_im * 0.22)] = 0
    for boxes in (prev_boxes, curr_boxes):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                mask,
                (max(0, round(x1) - 14), max(0, round(y1) - 14)),
                (min(w_im - 1, round(x2) + 14), min(h_im - 1, round(y2) + 14)),
                0,
                -1,
            )
    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=500, qualityLevel=0.015, minDistance=16, mask=mask
    )
    if pts_prev is None or len(pts_prev) < 12:
        return None, float("nan"), float("nan"), 0
    lk = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    pc, sf, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_prev, None, **lk)
    pb, sb, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pc, None, **lk)
    fb = np.linalg.norm((pts_prev - pb).reshape(-1, 2), axis=1)
    good = (sf.ravel() == 1) & (sb.ravel() == 1) & (fb < 1.5)
    if int(good.sum()) < 10:
        return None, float("nan"), float("nan"), int(good.sum())
    sc = pc[good].reshape(-1, 2)
    dp = pts_prev[good].reshape(-1, 2)
    h_c2p, inl_m = cv2.findHomography(sc, dp, cv2.RANSAC, ransacReprojThreshold=2.0)
    if h_c2p is None or inl_m is None:
        return None, float("nan"), float("nan"), 0
    inl = inl_m.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < 8:
        return None, float("nan"), float("nan"), n_inl
    pp = np.column_stack([sc[inl], np.ones(n_inl)]) @ h_c2p.T
    pp = pp[:, :2] / pp[:, 2:3]
    rpx = float(np.median(np.linalg.norm(pp - dp[inl], axis=1)))
    h_cand = h_prev @ h_c2p
    if abs(float(h_cand[2, 2])) < 1e-12:
        return None, float("nan"), float("nan"), 0
    h_cand /= h_cand[2, 2]
    mc = project_pixel_points(sc[inl], h_cand)
    mp = project_pixel_points(dp[inl], h_prev)
    ok_m = np.all(np.isfinite(mc), axis=1) & np.all(np.isfinite(mp), axis=1)
    rm = (
        float(np.median(np.linalg.norm(mc[ok_m] - mp[ok_m], axis=1)))
        if ok_m.any()
        else float("nan")
    )
    return h_c2p, rpx, rm, n_inl


def _jersey_feat_and_rgb(bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract upper-torso CIELAB `(L, a, b)` + median RGB color (works on dark & bright kits!)."""
    h_im, w_im = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 18:
        return None
    crop = bgr[
        max(0, round(y1 + 0.14 * bh)) : min(h_im, round(y1 + 0.50 * bh)),
        max(0, round(x1 + 0.22 * bw)) : min(w_im, round(x2 - 0.22 * bw)),
    ]
    if crop.size < 36:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Remove green pitch background pixels inside torso crop (preserves dark, red, blue, white, neon)
    grass = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 84) & (hsv[..., 1] >= 48) & (hsv[..., 2] <= 170)
    fg = ~grass
    if int(fg.sum()) < 10:
        fg = np.ones(hsv.shape[:2], dtype=bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float64)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float64)
    feat = np.array(
        [
            float(np.median(lab[fg, 0])),
            float(np.median(lab[fg, 1])),
            float(np.median(lab[fg, 2])),
        ],
        dtype=np.float64,
    )
    med_rgb = np.array(
        [
            float(np.median(rgb[fg, 0])),
            float(np.median(rgb[fg, 1])),
            float(np.median(rgb[fg, 2])),
        ],
        dtype=np.float64,
    )
    return feat, med_rgb


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return _BGR_UNKNOWN
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _draw_projected_pitch_lines(bgr: np.ndarray, h_px_to_m: np.ndarray) -> None:
    """Overlay full 105 × 68 m pitch (touchlines, boxes, halfway, center circle)."""
    try:
        h_inv = np.linalg.inv(h_px_to_m)
    except np.linalg.LinAlgError:
        return
    h_im, w_im = bgr.shape[:2]

    def _proj(pts_m: np.ndarray) -> np.ndarray | None:
        hom = np.column_stack([pts_m, np.ones(len(pts_m))]) @ h_inv.T
        ok = np.abs(hom[:, 2]) > 1e-5
        if ok.sum() < 2:
            return None
        px = np.full((len(pts_m), 2), np.nan, dtype=np.float64)
        px[ok] = hom[ok, :2] / hom[ok, 2:3]
        keep = (
            np.all(np.isfinite(px), axis=1)
            & (np.abs(px[:, 0]) < max(w_im, h_im) * 3.5)
            & (np.abs(px[:, 1]) < max(w_im, h_im) * 3.5)
        )
        if keep.sum() < 2:
            return None
        return np.round(px[keep]).astype(np.int32)

    lines_m = [
        ((-52.5, -34.0), (52.5, -34.0)),
        ((-52.5, 34.0), (52.5, 34.0)),
        ((-52.5, -34.0), (-52.5, 34.0)),
        ((52.5, -34.0), (52.5, 34.0)),
        ((0.0, -34.0), (0.0, 34.0)),
        # Left penalty box & 6-yard box
        ((-52.5, -20.16), (-36.0, -20.16)),
        ((-36.0, -20.16), (-36.0, 20.16)),
        ((-36.0, 20.16), (-52.5, 20.16)),
        ((-52.5, -9.16), (-47.0, -9.16)),
        ((-47.0, -9.16), (-47.0, 9.16)),
        ((-47.0, 9.16), (-52.5, 9.16)),
        # Right penalty box & 6-yard box
        ((52.5, -20.16), (36.0, -20.16)),
        ((36.0, -20.16), (36.0, 20.16)),
        ((36.0, 20.16), (52.5, 20.16)),
        ((52.5, -9.16), (47.0, -9.16)),
        ((47.0, -9.16), (47.0, 9.16)),
        ((47.0, 9.16), (52.5, 9.16)),
    ]
    for (x1, y1), (x2, y2) in lines_m:
        dense = np.column_stack([np.linspace(x1, x2, 24), np.linspace(y1, y2, 24)])
        px = _proj(dense)
        if px is not None:
            cv2.polylines(bgr, [px], False, _BGR_PITCH_LINE, 2, cv2.LINE_AA)

    theta = np.linspace(0.0, 2.0 * np.pi, 56)
    circle_m = np.column_stack([9.15 * np.cos(theta), 9.15 * np.sin(theta)])
    cpx = _proj(circle_m)
    if cpx is not None and len(cpx) >= 3:
        cv2.polylines(bgr, [cpx], True, _BGR_PITCH_LINE, 2, cv2.LINE_AA)


def annotate_video_frame(
    bgr: np.ndarray,
    frame_entry: dict[str, Any],
    *,
    shot_id: int | None = None,
    team_colors_hex: dict[str, str] | None = None,
    show_unknown: bool = True,
    show_labels: bool = True,
) -> np.ndarray:
    """Return an annotated BGR frame showing full pitch lines, team boxes, ball, and HUD."""
    out = bgr.copy()
    h_im, w_im = out.shape[:2]

    h_raw = frame_entry.get("homography_px_to_pitch")
    h_valid = h_raw is not None and bool(frame_entry.get("camera_present", False))
    if h_valid:
        _draw_projected_pitch_lines(out, np.asarray(h_raw, dtype=np.float64))

    for trk in frame_entry.get("tracks", []):
        tid = trk.get("team_id") or "unknown"
        if tid == "unknown" and not show_unknown:
            continue
        box = trk.get("bbox_xyxy")
        if box is None or len(box) != 4:
            continue
        x1, y1, x2, y2 = [round(float(v)) for v in box]
        if team_colors_hex and tid in team_colors_hex:
            color = _hex_to_bgr(team_colors_hex[tid])
            txt_bg = (22, 28, 36)
        elif tid == "team_white":
            color, txt_bg = _BGR_WHITE_TEAM, _BGR_WHITE_EDGE
        elif tid == "team_lime":
            color, txt_bg = _BGR_LIME_TEAM, (24, 62, 16)
        elif tid == "team_a":
            color, txt_bg = _BGR_TEAM_A, (22, 42, 66)
        elif tid == "team_b":
            color, txt_bg = _BGR_TEAM_B, (66, 26, 18)
        else:
            color, txt_bg = _BGR_UNKNOWN, (48, 42, 38)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if show_labels:
            lbl = str(trk.get("track_id", "")).replace("st_", "")
            cv2.rectangle(out, (x1, max(0, y1 - 18)), (x1 + max(24, 9 * len(lbl)), y1), txt_bg, -1)
            cv2.putText(
                out,
                lbl,
                (x1 + 3, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    ball = frame_entry.get("ball")
    ball_status = "MISSING"
    if ball is not None and ball.get("foot_px") is not None:
        bx, by = round(float(ball["foot_px"][0])), round(float(ball["foot_px"][1]))
        if bool(ball.get("is_detected", False)):
            ball_status = "OBSERVED"
            cv2.circle(out, (bx, by), 9, (18, 18, 18), -1, cv2.LINE_AA)
            cv2.circle(out, (bx, by), 7, _BGR_BALL_OBS, -1, cv2.LINE_AA)
        else:
            ball_status = str(ball.get("estimate_source") or "INTERPOLATED")
            cv2.circle(out, (bx, by), 8, _BGR_BALL_OBS, 2, cv2.LINE_AA)

    bar_h = max(38, int(h_im * 0.044))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w_im, bar_h), (18, 28, 42), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    fid = int(frame_entry.get("frame_id", 0))
    ts = float(frame_entry.get("timestamp_s", 0.0))
    h_txt = "OBSERVED (H_t VALID)" if h_valid else "NO_HOMOGRAPHY"
    h_col = (115, 210, 120) if h_valid else _BGR_ALERT
    shot_txt = f"  |  SHOT {shot_id}" if shot_id is not None else ""
    hud = (
        f"FRAME {fid:03d}  |  t={ts:5.2f}s{shot_txt}  |  "
        f"{h_txt}  |  BALL: {ball_status}  |  n={len(frame_entry.get('tracks', []))}"
    )
    scale = max(0.48, min(0.75, w_im / 1920.0 * 0.72))
    cv2.putText(out, hud, (14, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, scale, h_col, 2)
    return out


def render_annotated_preview(
    video_path: Path,
    clip_data: dict[str, Any],
    out_mp4: Path,
    *,
    shot_ids: list[int] | None = None,
    max_width: int = 1280,
    progress_callback: ProgressFn | None = None,
) -> Path:
    """Encode browser-playable H.264 MP4 preview using PyAV (`libx264`, `yuv420p`)."""
    frames_meta = clip_data.get("frames", [])
    team_colors = clip_data.get("team_colors_hex")
    n_total = len(frames_meta)
    fps = float(clip_data.get("fps", 25.0))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_width / max(src_w, 1))
    out_w = max(2, round(src_w * scale / 2.0) * 2)
    out_h = max(2, round(src_h * scale / 2.0) * 2)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_mp4), mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=max(round(fps), 1))
    stream.width = out_w
    stream.height = out_h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "25", "preset": "veryfast"}

    try:
        for fi in range(n_total):
            ok, bgr = cap.read()
            if not ok:
                break
            sid = int(shot_ids[fi]) if (shot_ids is not None and fi < len(shot_ids)) else None
            ann = annotate_video_frame(
                bgr, frames_meta[fi], shot_id=sid, team_colors_hex=team_colors
            )
            if ann.shape[1] != out_w or ann.shape[0] != out_h:
                ann = cv2.resize(ann, (out_w, out_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
            av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
            if progress_callback is not None and (fi % 20 == 0 or fi == n_total - 1):
                _emit(
                    progress_callback,
                    0.82 + 0.16 * ((fi + 1) / max(n_total, 1)),
                    f"Encoding H.264 preview ({fi + 1}/{n_total})…",
                )
        for packet in stream.encode():
            container.mux(packet)
    finally:
        cap.release()
        container.close()
    return out_mp4


def _build_stitched_clip_dict(
    base_clip: dict[str, Any],
    tr_st: Any,
    ex_st: Any,
    raw_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    frames_out: list[dict[str, Any]] = []
    n_frames = len(raw_frames)
    player_team_ids = [p.team_id for p in tr_st.players]
    player_ids = [p.player_id for p in tr_st.players]

    for fi in range(n_frames):
        rf = raw_frames[fi]
        f_tracks: list[dict[str, Any]] = []
        for s_idx in range(tr_st.player_obs_status.shape[1]):
            if tr_st.player_obs_status[fi, s_idx] != ObservationStatus.OBSERVED:
                continue
            xy = tr_st.player_xy[fi, s_idx]
            bb = ex_st.player_bbox_xyxy[fi, s_idx]
            conf = float(ex_st.player_det_conf[fi, s_idx])
            tid = player_team_ids[s_idx]
            f_tracks.append(
                {
                    "track_id": player_ids[s_idx],
                    "team_id": None if tid == "unknown" else tid,
                    "bbox_xyxy": [round(float(v), 1) for v in bb]
                    if np.all(np.isfinite(bb))
                    else None,
                    "pitch_xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
                    "confidence": round(conf, 3) if np.isfinite(conf) else None,
                    "is_detected": True,
                }
            )
        frames_out.append(
            {
                "frame_id": int(rf["frame_id"]),
                "timestamp_s": rf["timestamp_s"],
                "period": rf["period"],
                "homography_px_to_pitch": rf["homography_px_to_pitch"],
                "reproj_error_m": rf["reproj_error_m"],
                "reproj_error_px": rf["reproj_error_px"],
                "homography_inliers": rf["homography_inliers"],
                "camera_present": rf["camera_present"],
                "tracks": f_tracks,
                "ball": rf["ball"],
            }
        )
    return {**base_clip, "frames": frames_out}


def _compute_spatial_summary(tr_st: Any, valid_mask: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for team in tr_st.teams:
        if team.team_id == "unknown":
            continue
        sh = compute_team_shape(tr_st, team.team_id, exclude_inferred_gk=False, min_players=3)
        ok = valid_mask & np.isfinite(sh.width_trimmed) & np.isfinite(sh.length_trimmed)
        if not np.any(ok):
            out[team.team_id] = {
                "n_valid_frames": 0,
                "width_trimmed_mean_m": None,
                "length_trimmed_mean_m": None,
                "spread_mean_m": None,
                "convex_hull_area_mean_m2": None,
            }
            continue
        hull_ok = ok & np.isfinite(sh.convex_hull_area)
        out[team.team_id] = {
            "n_valid_frames": int(ok.sum()),
            "width_trimmed_mean_m": float(np.mean(sh.width_trimmed[ok])),
            "length_trimmed_mean_m": float(np.mean(sh.length_trimmed[ok])),
            "spread_mean_m": float(np.mean(sh.spread[ok])),
            "convex_hull_area_mean_m2": (
                float(np.mean(sh.convex_hull_area[hull_ok])) if hull_ok.any() else None
            ),
        }
    return out


def _filter_static_ball_fps(
    raw_frames: list[dict[str, Any]],
) -> int:
    """Drop ball detections repeating identically on the pitch across >= 15 frames."""
    counts: dict[tuple[int, int], int] = {}
    for rf in raw_frames:
        b = rf.get("ball")
        h_raw = rf.get("homography_px_to_pitch")
        if b is None or h_raw is None:
            continue
        px = np.array([b["foot_px"]], dtype=np.float64)
        xm, ym = project_pixel_points(px, np.asarray(h_raw, dtype=np.float64))[0]
        if not (np.isfinite(xm) and np.isfinite(ym)):
            continue
        key = (int(np.floor(xm / 1.2)), int(np.floor(ym / 1.2)))
        counts[key] = counts.get(key, 0) + 1
    static_bins = {k for k, v in counts.items() if v >= 15}
    removed = 0
    for rf in raw_frames:
        b = rf.get("ball")
        h_raw = rf.get("homography_px_to_pitch")
        if b is None or h_raw is None:
            continue
        px = np.array([b["foot_px"]], dtype=np.float64)
        xm, ym = project_pixel_points(px, np.asarray(h_raw, dtype=np.float64))[0]
        if not (np.isfinite(xm) and np.isfinite(ym)):
            continue
        key = (int(np.floor(xm / 1.2)), int(np.floor(ym / 1.2)))
        if key in static_bins:
            rf["ball"] = None
            removed += 1
    return removed


def run_tactiq_demo_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    max_seconds: int = 30,
    use_tiled_ball: bool = True,
    use_cut_detection: bool = True,
    keypoint_stride: int = 5,
    progress_callback: ProgressFn | None = None,
) -> dict[str, Any]:
    """Run universal broadcast CV pipeline on any official football match clip."""
    t0 = time.perf_counter()
    vpath = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    device = detect_compute_device()
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {vpath}")
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = (
        min(total_src_frames, max(1, round(fps * max_seconds)))
        if total_src_frames > 0
        else max(1, round(fps * max_seconds))
    )

    _emit(progress_callback, 0.04, f"Pass 1: segmenting {max_frames} frames ({device.upper()})…")
    hists: list[np.ndarray] = []
    lumas: list[float] = []
    while len(hists) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        hh, ll = _hsv_signature(bgr)
        hists.append(hh)
        lumas.append(ll)
    cap.release()
    n_frames = len(hists)
    if n_frames == 0:
        raise RuntimeError(f"Video contains zero readable frames: {vpath}")

    if use_cut_detection:
        shot_res = detect_shot_boundaries(
            np.vstack(hists), np.asarray(lumas), hist_corr_thresh=0.65, luma_diff_thresh=28.0
        )
        shot_ids = shot_res.shot_ids
        cut_indices = list(shot_res.cut_indices)
    else:
        shot_ids = np.zeros(n_frames, dtype=np.int32)
        cut_indices = []
    n_shots = int(shot_ids.max()) + 1

    weights_path = YOLO_WEIGHTS if YOLO_WEIGHTS.exists() else Path("yolo11n.pt")
    yolo = YOLO(str(weights_path))
    kp_model = YOLO(str(SOCCANA_WEIGHTS)) if has_soccana_weights() else None
    calibrator_name = "soccana_yolov11_pose_29kp" if kp_model is not None else "unavailable"
    tiles = _make_tiles(img_w, img_h)

    cap = cv2.VideoCapture(str(vpath))
    frames_raw: list[dict[str, Any]] = []
    # (frame_idx, track_idx, lab_feat, rgb_color, is_on_pitch)
    jersey_samples: list[tuple[int, int, np.ndarray, np.ndarray, bool]] = []
    reanchor_frames: list[int] = []
    tactical_flags = np.zeros(n_frames, dtype=bool)
    shot_is_tactical: dict[int, bool] = {}
    shot_consecutive_no_kp: dict[int, int] = {}

    prev_gray: np.ndarray | None = None
    prev_boxes = np.empty((0, 4), dtype=np.float32)
    prev_shot = -1
    h_curr: np.ndarray | None = None
    frames_since_kp = 999

    for fi in range(n_frames):
        ok, bgr = cap.read()
        if not ok:
            break
        sid = int(shot_ids[fi])
        if sid != prev_shot:
            h_curr = None
            prev_gray = None
            prev_boxes = np.empty((0, 4), dtype=np.float32)
            prev_shot = sid
            frames_since_kp = 999
            shot_consecutive_no_kp[sid] = 0
            shot_is_tactical[sid] = True

        # Check calibration via Soccana at shot start, every `keypoint_stride` frames,
        # or whenever tracking loses homography.
        need_kp = h_curr is None or prev_gray is None or frames_since_kp >= max(1, keypoint_stride)
        reproj_px = reproj_m = float("nan")
        n_inl = 0
        did_reanchor = False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if kp_model is not None and need_kp:
            h_kp, rpx_kp, rm_kp, inl_kp = _estimate_homography_soccana(
                bgr, kp_model, device, prev_h_i2p=h_curr
            )
            if h_kp is not None:
                h_curr = h_kp
                reproj_px, reproj_m, n_inl = rpx_kp, rm_kp, inl_kp
                frames_since_kp = 0
                did_reanchor = True
                reanchor_frames.append(fi)
                shot_consecutive_no_kp[sid] = 0
                shot_is_tactical[sid] = True
            else:
                shot_consecutive_no_kp[sid] = shot_consecutive_no_kp.get(sid, 0) + 1
                frames_since_kp += 1

        # Reject sustained close-ups / replays where Soccana sees no field geometry
        if kp_model is not None and h_curr is None and use_cut_detection:
            tactical_flags[fi] = False
            frames_raw.append(
                {
                    "frame_id": fi,
                    "timestamp_s": round(fi / fps, 4),
                    "period": 1,
                    "homography_px_to_pitch": None,
                    "reproj_error_m": None,
                    "reproj_error_px": None,
                    "homography_inliers": -1,
                    "camera_present": False,
                    "tracks": [],
                    "ball": None,
                }
            )
            prev_gray = gray
            continue

        # Track players with ByteTrack
        res = yolo.track(
            bgr,
            device=device,
            imgsz=1280,
            conf=0.22,
            classes=[0],
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            curr_boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = (
                res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None
                else np.arange(len(curr_boxes))
            )
        else:
            curr_boxes = np.empty((0, 4), dtype=np.float32)
            confs = np.empty((0,), dtype=np.float32)
            ids = np.empty((0,), dtype=int)

        # Reject obvious close-ups (huge person boxes > 38% of frame height)
        if use_cut_detection and len(curr_boxes) > 0:
            max_bh_ratio = float(np.max(curr_boxes[:, 3] - curr_boxes[:, 1])) / max(img_h, 1)
            if max_bh_ratio > 0.38:
                h_curr = None
                tactical_flags[fi] = False
                shot_is_tactical[sid] = False
                frames_raw.append(
                    {
                        "frame_id": fi,
                        "timestamp_s": round(fi / fps, 4),
                        "period": 1,
                        "homography_px_to_pitch": None,
                        "reproj_error_m": None,
                        "reproj_error_px": None,
                        "homography_inliers": -1,
                        "camera_present": False,
                        "tracks": [],
                        "ball": None,
                    }
                )
                prev_gray = gray
                prev_boxes = curr_boxes
                continue

        # Bridge between keypoint frames using masked PyrLK
        if not did_reanchor and h_curr is not None and prev_gray is not None:
            pmask = _green_pitch_mask(bgr)
            h_c2p, rpx_lk, rm_lk, inl_lk = _track_pyrlk(
                prev_gray, gray, pmask, prev_boxes, curr_boxes, h_curr
            )
            if h_c2p is not None and inl_lk >= 10 and (not np.isfinite(rpx_lk) or rpx_lk < 3.5):
                h_cand = h_curr @ h_c2p
                h_cand /= h_cand[2, 2]
                if _homography_sane(h_cand, img_w, img_h):
                    h_curr = h_cand
                    reproj_px, reproj_m, n_inl = rpx_lk, rm_lk, inl_lk
                    frames_since_kp += 1
                else:
                    h_curr = None
            else:
                # Try immediate Soccana rescue if PyrLK lost track
                if kp_model is not None:
                    h_kp, rpx_kp, rm_kp, inl_kp = _estimate_homography_soccana(
                        bgr, kp_model, device, conf_kp=0.35, prev_h_i2p=h_curr
                    )
                    if h_kp is not None:
                        h_curr = h_kp
                        reproj_px, reproj_m, n_inl = rpx_kp, rm_kp, inl_kp
                        frames_since_kp = 0
                        reanchor_frames.append(fi)
                    else:
                        h_curr = None
                else:
                    h_curr = None

        tactical_flags[fi] = h_curr is not None

        # Collect player tracks — strictly keeping only plausible on-pitch players
        f_tracks: list[dict[str, Any]] = []
        for j in range(len(curr_boxes)):
            box = curr_boxes[j]
            fx, fy = 0.5 * float(box[0] + box[2]), float(box[3])
            on_pitch = True
            if h_curr is not None:
                xm, ym = project_pixel_points(np.array([[fx, fy]], dtype=np.float64), h_curr)[0]
                if not (np.isfinite(xm) and np.isfinite(ym)):
                    continue
                # Drop crowd, dugout coaches, ball boys, and far off-pitch spectators
                if abs(xm) > _HL + 2.5 or abs(ym) > _HW + 2.0:
                    continue
                on_pitch = abs(xm) <= _HL + 1.0 and abs(ym) <= _HW + 1.0
            jinfo = _jersey_feat_and_rgb(bgr, box)
            if jinfo is not None:
                jersey_samples.append((fi, len(f_tracks), jinfo[0], jinfo[1], on_pitch))
            f_tracks.append(
                {
                    "track_id": f"s{sid}_trk_{int(ids[j])}",
                    "team_id": None,
                    "bbox_xyxy": [round(float(v), 1) for v in box],
                    "foot_px": [round(fx, 1), round(fy, 1)],
                    "confidence": round(float(confs[j]), 3),
                    "is_detected": True,
                }
            )

        # Ball detection (2x2 tiled or single-frame) restricted to pitch interior
        best_b: tuple[float, float, float] | None = None
        if use_tiled_ball:
            crops = [bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
            b_res = yolo.predict(
                crops, device=device, imgsz=1024, conf=0.16, classes=[32], verbose=False
            )
            for (xo, yo, _, _), br in zip(tiles, b_res, strict=True):
                if br.boxes is None or len(br.boxes) == 0:
                    continue
                for bb, bc in zip(
                    br.boxes.xyxy.cpu().numpy(), br.boxes.conf.cpu().numpy(), strict=True
                ):
                    bw, bh = float(bb[2] - bb[0]), float(bb[3] - bb[1])
                    if max(bw, bh) > 42.0 or min(bw, bh) < 4.0:
                        continue
                    cx = 0.5 * float(bb[0] + bb[2]) + xo
                    cy = 0.5 * float(bb[1] + bb[3]) + yo
                    if h_curr is not None:
                        bm = project_pixel_points(np.array([[cx, cy]], dtype=np.float64), h_curr)[0]
                        if not (np.isfinite(bm[0]) and np.isfinite(bm[1])):
                            continue
                        if abs(bm[0]) > _HL + 1.5 or abs(bm[1]) > _HW + 1.5:
                            continue
                    if best_b is None or float(bc) > best_b[2]:
                        best_b = (cx, cy, float(bc))
        else:
            b_res = yolo.predict(
                bgr, device=device, imgsz=1280, conf=0.20, classes=[32], verbose=False
            )[0]
            if b_res.boxes is not None and len(b_res.boxes) > 0:
                confs_b = b_res.boxes.conf.cpu().numpy()
                top = int(np.argmax(confs_b))
                bb = b_res.boxes.xyxy.cpu().numpy()[top]
                cx, cy = 0.5 * float(bb[0] + bb[2]), 0.5 * float(bb[1] + bb[3])
                best_b = (cx, cy, float(confs_b[top]))

        frames_raw.append(
            {
                "frame_id": fi,
                "timestamp_s": round(fi / fps, 4),
                "period": 1,
                "homography_px_to_pitch": None if h_curr is None else h_curr.tolist(),
                "reproj_error_m": round(reproj_m, 4) if np.isfinite(reproj_m) else None,
                "reproj_error_px": round(reproj_px, 3) if np.isfinite(reproj_px) else None,
                "homography_inliers": n_inl,
                "camera_present": h_curr is not None,
                "tracks": f_tracks,
                "ball": (
                    {
                        "foot_px": [round(best_b[0], 1), round(best_b[1], 1)],
                        "confidence": round(best_b[2], 3),
                        "is_detected": True,
                    }
                    if best_b is not None
                    else None
                ),
            }
        )
        prev_gray = gray
        prev_boxes = curr_boxes
        if fi % 10 == 0 or fi == n_frames - 1:
            _emit(
                progress_callback,
                0.08 + 0.66 * ((fi + 1) / max(n_frames, 1)),
                f"Pass 2: calibrating & tracking {fi + 1}/{n_frames} ({device.upper()})…",
            )
    cap.release()

    # Drop stationary false-positive ball clusters (e.g., white spots / corner markers)
    static_ball_removed = _filter_static_ball_fps(frames_raw)

    # Universal CIELAB team clustering (works for dark, striped, bright, and white kits!)
    team_colors_hex: dict[str, str] = {"team_a": "#0072b2", "team_b": "#d55e00"}
    if len(jersey_samples) >= 20:
        fmat = np.vstack([s[2] for s in jersey_samples])
        rgb_mat = np.vstack([s[3] for s in jersey_samples])
        on_p = np.asarray([s[4] for s in jersey_samples], dtype=bool)
        fit_mask = on_p if int(on_p.sum()) >= 20 else np.ones(len(fmat), dtype=bool)
        mu = fmat[fit_mask].mean(axis=0)
        sd = np.where(fmat[fit_mask].std(axis=0) > 1e-6, fmat[fit_mask].std(axis=0), 1.0)
        fz = (fmat - mu) / sd
        km = KMeans(n_clusters=2, n_init=15, random_state=SEED).fit(fz[fit_mask])
        # Assign brighter L* cluster deterministically to team_a, darker/saturated to team_b
        l_centers = km.cluster_centers_[:, 0] * sd[0] + mu[0]
        bright_idx = int(np.argmax(l_centers))
        lmap = {bright_idx: "team_a", 1 - bright_idx: "team_b"}

        dists = km.transform(fz)
        dmin = np.min(dists, axis=1)
        best_c = np.argmin(dists, axis=1)
        # Reject referees & goalkeepers far from both outfield jersey clusters
        d_p80 = float(np.percentile(dmin[fit_mask], 80))
        d_th = max(1.65, d_p80 * 1.55)
        for (f_i, tj, _, _, _), di, ci, row_d in zip(
            jersey_samples, dmin, best_c, dists, strict=True
        ):
            margin = float(abs(row_d[0] - row_d[1]))
            frames_raw[f_i]["tracks"][tj]["team_id"] = (
                None if (di > d_th or margin < 0.18) else lmap[int(ci)]
            )

        # Record real median kit RGB for crisp, intuitive visualization
        for cid, tname in lmap.items():
            sel = fit_mask & (best_c == cid) & (dmin <= d_th)
            if sel.any():
                team_colors_hex[tname] = _rgb_to_hex(np.median(rgb_mat[sel], axis=0))

    _emit(progress_callback, 0.76, "Stitching tracklets & running DEC-008 dead-ID guard…")
    base_meta: dict[str, Any] = {
        "clip_id": vpath.stem,
        "source_video": vpath.name,
        "schema_version": CV_SCHEMA_VERSION,
        "fps": fps,
        "image_width": img_w,
        "image_height": img_h,
        "pitch_length_m": DEFAULT_PITCH_LENGTH_M,
        "pitch_width_m": DEFAULT_PITCH_WIDTH_M,
        "dimensions_verified": False,
        "calibrator": calibrator_name,
        "team_colors_hex": team_colors_hex,
    }
    raw_json_path = out_dir / "clip_raw.json"
    raw_json_path.write_text(
        json.dumps({**base_meta, "frames": frames_raw}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    tr_raw, ex_raw = load_broadcast_cv_clip(raw_json_path)
    tr_st, ex_st, st_rep = stitch_tracklets(
        tr_raw,
        ex_raw,
        max_gap_s=6.0,
        max_speed_mps=9.5,
        max_merge_cost_m=15.0,
        shot_ids=shot_ids[: len(frames_raw)],
    )
    audit = summarize_cv_clip_audit(tr_st, ex_st)
    cv_guard = filter_imputation_to_internal_gaps(
        constant_velocity_extrapolation(tr_st, max_gap_s=1.5), tr_st
    )
    spatial = _compute_spatial_summary(
        tr_st, tactical_flags[: len(frames_raw)] & ex_st.homography_valid
    )

    stitched_dict = _build_stitched_clip_dict(base_meta, tr_st, ex_st, frames_raw)
    clip_json_path = out_dir / "clip_stitched.json"
    clip_json_path.write_text(
        json.dumps(stitched_dict, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    preview_mp4 = out_dir / "annotated_preview.mp4"
    render_annotated_preview(
        vpath,
        stitched_dict,
        preview_mp4,
        shot_ids=shot_ids[: len(frames_raw)].tolist(),
        progress_callback=progress_callback,
    )

    summary = {
        "metadata": {
            "device": device,
            "calibrator": calibrator_name,
            "keypoint_stride": keypoint_stride,
            "use_tiled_ball": use_tiled_ball,
            "use_cut_detection": use_cut_detection,
            "max_seconds": max_seconds,
            "n_frames_processed": len(frames_raw),
            "fps": fps,
            "static_ball_fp_removed": static_ball_removed,
            "team_colors_hex": team_colors_hex,
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
        "shots": {
            "n_shots": n_shots,
            "cut_indices": cut_indices,
            "shot_is_tactical": {str(k): v for k, v in shot_is_tactical.items()},
            "n_tactical_frames": int(tactical_flags[: len(frames_raw)].sum()),
            "n_rejected_frames": int((~tactical_flags[: len(frames_raw)]).sum()),
            "reanchor_frames": reanchor_frames,
        },
        "stitch_report": {
            "n_slots_before": st_rep.n_slots_before,
            "n_slots_after": st_rep.n_slots_after,
            "n_merges": st_rep.n_merges,
            "n_overlapping_pairs_after": st_rep.n_overlapping_pairs_after,
        },
        "dead_id_guard": {
            "cv_trailing_reverted": cv_guard.n_reverted_trailing,
            "cv_internal_kept": cv_guard.n_kept_internal,
        },
        "audit": audit,
        "spatial_summary": spatial,
        "timelines": {
            "t_s": [round(float(v), 3) for v in tr_st.timestamps_s],
            "shot_ids": shot_ids[: len(frames_raw)].tolist(),
            "tactical": tactical_flags[: len(frames_raw)].astype(int).tolist(),
            "reproj_error_m": [
                round(float(v), 5) if np.isfinite(v) else None for v in ex_st.reproj_error_m
            ],
            "ball_obs": (tr_st.ball_obs_status == ObservationStatus.OBSERVED).astype(int).tolist(),
            "n_players_obs": (tr_st.player_obs_status == ObservationStatus.OBSERVED)
            .sum(axis=1)
            .tolist(),
            "no_homography": (
                (ex_st.homography_flags & np.uint16(HomographyQualityFlag.NO_HOMOGRAPHY)) != 0
            )
            .astype(int)
            .tolist(),
        },
    }
    audit_path = out_dir / "audit_summary.json"
    audit_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _emit(progress_callback, 1.0, f"Done in {summary['metadata']['runtime_s']:.1f} s!")
    return {
        "clip_json_path": str(clip_json_path),
        "audit_json_path": str(audit_path),
        "preview_mp4_path": str(preview_mp4),
        "clip_data": stitched_dict,
        "summary": summary,
    }
