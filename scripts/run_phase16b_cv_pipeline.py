"""Phase 16B: End-to-end single-clip broadcast CV extraction -> Phase 16A JSON contract.

Pipeline (Apple Silicon MPS if available, else CPU):
  1. Frame-0 pitch homography `H_0` (`pixel -> metric_center` m, assumed 105 x 68 m) via
     automated white-line Huber fitting + center-circle ellipse nonlinear refinement.
  2. Frame-to-frame homography propagation `H_t = H_{t-1} @ H_{t->t-1}` via masked
     pitch-plane Shi-Tomasi corners + forward-backward PyrLK optical flow + RANSAC,
     excluding player boxes, crowd, LED boards, and watermarks.
  3. Player/ball detection via pretrained Ultralytics YOLO (`yolo11n.pt`, fallback
     `yolov8n.pt`; weights gitignored) + ByteTrack multi-object tracking.
  4. Jersey-color 2-cluster K-Means (CIELAB + HSV on grass-masked upper torso) with
     explicit outlier rejection -> `team_id=None` (`HomographyQualityFlag.TEAM_UNRESOLVED`)
     for referees, goalkeepers, or ambiguous detections.
  5. Exports standardized Phase 16A JSON to `data/derived/cv_clips/sample_clip.json` and
     saves a 4-frame visual verification overlay (`frame 0, 250, 500, 749`).

Does NOT touch raw video, raw tracking data, or Phase 2-15.5 outputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from sklearn.cluster import KMeans
from ultralytics import YOLO

from tactiq.loading import CV_SCHEMA_VERSION, project_pixel_points

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "data/raw/video/sample_clip.mp4"
OUT_JSON = ROOT / "data/derived/cv_clips/sample_clip.json"
OUT_OVERLAY_PNG = ROOT / "reports/figures/phase16/fig11_phase16b_cv_overlay_check.png"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
ON_PITCH_MARGIN_M = 2.0
SEED = 42


def _proj(h_mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)]) @ h_mat.T
    return ph[:, :2] / ph[:, 2:3]


def _green_pitch_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([28, 35, 40]), np.array([85, 255, 230]))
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


def _fit_frame0_homography(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Fit pixel->metric_center `H_0` from frame-0 white lines + center circle ellipse."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 55, 255]))

    def _refine_line(
        p1: tuple[float, float],
        p2: tuple[float, float],
        tol: float = 6.0,
        ymin: int = 225,
        ymax: int = 1030,
        xmin: int = 0,
        xmax: int = 1920,
    ) -> np.ndarray:
        m = np.zeros_like(white)
        m[ymin:ymax, xmin:xmax] = white[ymin:ymax, xmin:xmax]
        ys, xs = np.where(m > 0)
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1
        ln = np.hypot(dx, dy)
        dist = np.abs(dy * (xs - x1) - dx * (ys - y1)) / ln
        t = ((xs - x1) * dx + (ys - y1) * dy) / (ln * ln)
        sel = (dist <= tol) & (t >= 0.0) & (t <= 1.0)
        pts = np.column_stack([xs[sel], ys[sel]]).astype(np.float64)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([float(vy), float(-vx), float(vy * x0 - vx * y0)], dtype=np.float64)

    def _intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        d = a1 * b2 - a2 * b1
        return np.array([(c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d], dtype=np.float64)

    l_hw = _refine_line((427, 255), (528, 999), tol=5.0)
    l_top = _refine_line((100, 265), (1750, 228), tol=6.0, ymin=224, ymax=285)
    l_bot = _refine_line((486, 1003), (1852, 902), tol=6.0, ymin=895, ymax=1025)
    l_pen_f = _refine_line((1464, 304), (1919, 523), tol=5.0, ymin=295, ymax=550, xmin=1450)
    vp_x = _intersect(l_top, l_bot)

    cc_mask = np.zeros_like(white)
    cc_mask[355:600, 60:840] = white[355:600, 60:840]
    ys_c, xs_c = np.where(cc_mask > 0)
    keep = np.abs(l_hw[0] * xs_c + l_hw[1] * ys_c - l_hw[2]) > 10.0
    pts_c = np.column_stack([xs_c[keep], ys_c[keep]]).astype(np.float32)
    ell = cv2.fitEllipse(pts_c)
    pts_inl = pts_c
    for _ in range(3):
        (cx_e, cy_e), (ma, mi), ang = ell
        th = np.radians(ang)
        dx = pts_c[:, 0] - cx_e
        dy = pts_c[:, 1] - cy_e
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        rx, ry = ma / 2.0, mi / 2.0
        err = np.abs(np.hypot(u / rx, v / ry) - 1.0) * 0.5 * (rx + ry)
        pts_inl = pts_c[err < 5.0]
        ell = cv2.fitEllipse(pts_inl)

    def _score_pen_top(y0: float) -> int:
        pa = np.array([1465.0, y0])
        dv = vp_x - pa
        dv /= np.linalg.norm(dv)
        a, b = -dv[1], dv[0]
        c = a * pa[0] + b * pa[1]
        ys_s, xs_s = np.where(white[240:320, 1470:1820] > 0)
        return int(np.sum(np.abs(a * (xs_s + 1470) + b * (ys_s + 240) - c) < 2.5))

    best_y = max(np.linspace(296.0, 314.0, 73), key=_score_pen_top)
    pa = np.array([1465.0, best_y])
    dv = vp_x - pa
    dv /= np.linalg.norm(dv)
    l_pen_top = np.array([-dv[1], dv[0], -dv[1] * pa[0] + dv[0] * pa[1]])
    p_pen_tl = _intersect(l_pen_f, l_pen_top)

    src_init = np.array(
        [
            _intersect(l_hw, l_top),
            _intersect(l_hw, l_bot),
            _intersect(l_pen_f, l_top),
            _intersect(l_pen_f, l_bot),
        ],
        dtype=np.float64,
    )
    dst_init = np.array([[0.0, 34.0], [0.0, -34.0], [36.0, 34.0], [36.0, -34.0]], dtype=np.float64)
    h_init, _ = cv2.findHomography(dst_init, src_init)

    ys_l = np.linspace(-34.0, 34.0, 6)
    xs_l = np.linspace(-15.0, 52.0, 8)
    circle_pts = pts_inl.astype(np.float64)

    def _residuals(params: np.ndarray) -> np.ndarray:
        hm = np.append(params, 1.0).reshape(3, 3)
        res = []
        for line, pts_m in (
            (l_hw, np.column_stack([np.zeros_like(ys_l), ys_l])),
            (l_pen_f, np.column_stack([np.full_like(ys_l, 36.0), ys_l])),
            (l_top, np.column_stack([xs_l, np.full_like(xs_l, 34.0)])),
            (l_bot, np.column_stack([xs_l, np.full_like(xs_l, -34.0)])),
        ):
            pi = _proj(hm, pts_m)
            res.append((line[0] * pi[:, 0] + line[1] * pi[:, 1] - line[2]) * 2.0)
        ci = _proj(np.linalg.inv(hm), circle_pts)
        r_err = (np.hypot(ci[:, 0], ci[:, 1]) - 9.15) * 3.0
        res.append(r_err / np.sqrt(len(r_err) / 20.0))
        res.append((_proj(hm, np.array([[36.0, 20.16]]))[0] - p_pen_tl) * 1.5)
        return np.concatenate(res)

    sol = least_squares(_residuals, h_init.ravel()[:8], method="lm")
    h_p2i = np.append(sol.x, 1.0).reshape(3, 3)
    h_i2p = np.linalg.inv(h_p2i)
    h_i2p /= h_i2p[2, 2]
    ci_m = _proj(h_i2p, circle_pts)
    cc_rmse_m = float(np.sqrt(np.mean((np.hypot(ci_m[:, 0], ci_m[:, 1]) - 9.15) ** 2)))
    return h_i2p, h_p2i, cc_rmse_m, len(circle_pts)


def _draw_pitch_overlay(bgr: np.ndarray, h_i2p: np.ndarray, label: str) -> np.ndarray:
    """Draw 105 x 68 m pitch lines onto frame using inverse of pixel->pitch `h_i2p`."""
    ov = bgr.copy()
    try:
        h_p2i = np.linalg.inv(h_i2p)
    except np.linalg.LinAlgError:
        return ov

    def _seg(p1: tuple[float, float], p2: tuple[float, float], col: tuple[int, int, int]) -> None:
        pts = np.linspace(p1, p2, 40)
        pi = _proj(h_p2i, pts)
        if np.all(np.isfinite(pi)):
            cv2.polylines(ov, [pi.astype(np.int32)], False, col, 2, cv2.LINE_AA)

    yel, org = (0, 255, 255), (0, 165, 255)
    for p1, p2 in (
        ((-52.5, 34.0), (52.5, 34.0)),
        ((-52.5, -34.0), (52.5, -34.0)),
        ((-52.5, -34.0), (-52.5, 34.0)),
        ((52.5, -34.0), (52.5, 34.0)),
        ((0.0, -34.0), (0.0, 34.0)),
    ):
        _seg(p1, p2, yel)
    ang = np.linspace(0.0, 2.0 * np.pi, 160)
    circ = _proj(h_p2i, np.column_stack([9.15 * np.cos(ang), 9.15 * np.sin(ang)]))
    if np.all(np.isfinite(circ)):
        cv2.polylines(ov, [circ.astype(np.int32)], True, yel, 2, cv2.LINE_AA)
    for sgn in (-1.0, 1.0):
        bx = sgn * 36.0
        gx = sgn * 52.5
        _seg((bx, -20.16), (bx, 20.16), org)
        _seg((bx, 20.16), (gx, 20.16), org)
        _seg((bx, -20.16), (gx, -20.16), org)
    cv2.putText(ov, label, (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 4)
    cv2.putText(ov, label, (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2)
    return ov


def _jersey_feature(bgr: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Grass-masked upper-torso color descriptor `[L, a, b, S]`."""
    h_im, w_im = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 18:
        return None
    cx1 = max(0, round(x1 + 0.22 * bw))
    cx2 = min(w_im, round(x2 - 0.22 * bw))
    cy1 = max(0, round(y1 + 0.14 * bh))
    cy2 = min(h_im, round(y1 + 0.50 * bh))
    crop = bgr[cy1:cy2, cx1:cx2]
    if crop.size < 36:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Remove typical dark-green pitch grass pixels while KEEPING bright neon-lime jerseys (V > 165)
    grass = (hsv[..., 0] >= 32) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 45) & (hsv[..., 2] <= 165)
    fg = ~grass
    if fg.sum() < 12:
        fg = np.ones(hsv.shape[:2], dtype=bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float64)
    pixels_lab = lab[fg]
    pixels_s = hsv[..., 1][fg].astype(np.float64)
    return np.array(
        [
            float(np.median(pixels_lab[:, 0])),
            float(np.median(pixels_lab[:, 1])),
            float(np.median(pixels_lab[:, 2])),
            float(np.median(pixels_s)),
        ],
        dtype=np.float64,
    )


def _track_frame_homography(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    curr_pitch_mask: np.ndarray,
    prev_boxes: np.ndarray,
    curr_boxes: np.ndarray,
    h_prev: np.ndarray,
) -> tuple[np.ndarray | None, float, float, int]:
    """Estimate `H_{curr -> prev}` on pitch-plane Shi-Tomasi points via FB-checked PyrLK."""
    mask = curr_pitch_mask.copy()
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    for boxes in (prev_boxes, curr_boxes):
        for x1, y1, x2, y2 in boxes:
            pad = 14
            cv2.rectangle(
                mask,
                (max(0, int(x1) - pad), max(0, int(y1) - pad)),
                (min(mask.shape[1] - 1, int(x2) + pad), min(mask.shape[0] - 1, int(y2) + pad)),
                0,
                -1,
            )

    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=500, qualityLevel=0.015, minDistance=16, mask=mask
    )
    if pts_prev is None or len(pts_prev) < 12:
        return None, float("nan"), float("nan"), 0

    lk_params = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    pts_curr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts_prev, None, **lk_params
    )
    pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, pts_curr, None, **lk_params
    )
    fb_err = np.linalg.norm((pts_prev - pts_back).reshape(-1, 2), axis=1)
    good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5)
    if int(good.sum()) < 10:
        return None, float("nan"), float("nan"), int(good.sum())

    src_c = pts_curr[good].reshape(-1, 2)
    dst_p = pts_prev[good].reshape(-1, 2)
    h_c2p, inl_mask = cv2.findHomography(src_c, dst_p, cv2.RANSAC, ransacReprojThreshold=2.0)
    if h_c2p is None or inl_mask is None:
        return None, float("nan"), float("nan"), 0
    inl = inl_mask.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < 6:
        return None, float("nan"), float("nan"), n_inl

    proj_p = _proj(h_c2p, src_c[inl])
    reproj_px = float(np.median(np.linalg.norm(proj_p - dst_p[inl], axis=1)))
    # True pitch-plane residual on matched RANSAC inliers: ||H_curr @ p_c - H_prev @ p_p||_2
    h_curr_cand = h_prev @ h_c2p
    h_curr_cand /= h_curr_cand[2, 2]
    m_c = project_pixel_points(src_c[inl], h_curr_cand)
    m_p = project_pixel_points(dst_p[inl], h_prev)
    ok_m = np.all(np.isfinite(m_c), axis=1) & np.all(np.isfinite(m_p), axis=1)
    reproj_m = (
        float(np.median(np.linalg.norm(m_c[ok_m] - m_p[ok_m], axis=1)))
        if ok_m.any()
        else float("nan")
    )
    return h_c2p, reproj_px, reproj_m, n_inl


def main() -> None:
    t0 = time.perf_counter()
    assert VIDEO_PATH.exists(), f"Missing video clip: {VIDEO_PATH}"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device={device} | video={VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Failed to open {VIDEO_PATH}"
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Clip metadata: {img_w}x{img_h}, {fps:.2f} fps, {n_frames_meta} frames")

    model = YOLO("yolo11n.pt")

    raw_frames_out: list[dict[str, object]] = []
    jersey_samples: list[tuple[int, int, np.ndarray]] = []  # (frame_idx, trk_idx, feat)
    overlay_frames: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, int]]]] = {}
    overlay_targets = {0, 250, 500, max(0, n_frames_meta - 1)}

    prev_gray: np.ndarray | None = None
    prev_boxes = np.empty((0, 4), dtype=np.float32)
    h_curr: np.ndarray | None = None
    h0_rmse_m = float("nan")
    h0_inliers = 0
    n_off_pitch_dropped = 0
    n_ball_frames = 0
    n_person_dets_total = 0

    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        pitch_mask = _green_pitch_mask(bgr)

        # 1. Detect & track players (0) + ball (32) with Ultralytics built-in ByteTrack
        res = model.track(
            bgr,
            device=device,
            imgsz=1280,
            conf=0.20,
            classes=[0, 32],
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )[0]
        boxes_obj = res.boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy_all = boxes_obj.xyxy.cpu().numpy()
            cls_all = boxes_obj.cls.cpu().numpy().astype(int)
            conf_all = boxes_obj.conf.cpu().numpy()
            id_all = (
                boxes_obj.id.cpu().numpy().astype(int)
                if boxes_obj.id is not None
                else np.arange(len(xyxy_all), dtype=int)
            )
            p_mask = cls_all == 0
            b_mask = cls_all == 32
            curr_boxes = xyxy_all[p_mask]
            p_confs = conf_all[p_mask]
            p_ids = id_all[p_mask]
            b_boxes = xyxy_all[b_mask]
            b_confs = conf_all[b_mask]
        else:
            curr_boxes = np.empty((0, 4), dtype=np.float32)
            p_confs = np.empty((0,), dtype=np.float32)
            p_ids = np.empty((0,), dtype=int)
            b_boxes = np.empty((0, 4), dtype=np.float32)
            b_confs = np.empty((0,), dtype=np.float32)

        # 2. Update homography `H_t`
        if frame_idx == 0:
            h_curr, _hp2i, h0_rmse_m, h0_inliers = _fit_frame0_homography(bgr)
            reproj_px = 0.0
            reproj_m = h0_rmse_m
            n_inl = h0_inliers
            print(f"Frame 0 anchor H_0: circle_rmse={h0_rmse_m:.3f} m (inliers={h0_inliers})")
        else:
            assert prev_gray is not None and h_curr is not None
            h_c2p, reproj_px, reproj_m, n_inl = _track_frame_homography(
                prev_gray, gray, pitch_mask, prev_boxes, curr_boxes, h_curr
            )
            if h_c2p is not None and n_inl >= 6:
                h_next = h_curr @ h_c2p
                h_next /= h_next[2, 2]
                h_curr = h_next
            else:
                h_curr = None if h_c2p is None else h_curr
                reproj_m = float("nan")
                reproj_px = float("nan")

        # 3. Record direct ByteTrack matches (`is_detected=True`)
        frame_tracks: list[dict[str, object]] = []
        ov_boxes: list[tuple[np.ndarray, int]] = []
        for j in range(len(curr_boxes)):
            box = curr_boxes[j]
            tid = int(p_ids[j])
            conf = float(p_confs[j])
            fx = 0.5 * float(box[0] + box[2])
            fy = float(box[3])
            # Filter clearly off-pitch staff/coaches outside generous pitch margin
            if h_curr is not None:
                pt_m = project_pixel_points(np.array([[fx, fy]]), h_curr)[0]
                if np.all(np.isfinite(pt_m)) and (
                    abs(float(pt_m[0])) > 0.5 * PITCH_LENGTH_M + ON_PITCH_MARGIN_M
                    or abs(float(pt_m[1])) > 0.5 * PITCH_WIDTH_M + ON_PITCH_MARGIN_M
                ):
                    n_off_pitch_dropped += 1
                    continue
            feat = _jersey_feature(bgr, box)
            if feat is not None:
                jersey_samples.append((frame_idx, len(frame_tracks), feat))
            frame_tracks.append(
                {
                    "track_id": f"trk_{tid}",
                    "team_id": None,  # populated after 2-cluster jersey K-Means
                    "bbox_xyxy": [round(float(v), 1) for v in box],
                    "foot_px": [round(fx, 1), round(fy, 1)],
                    "confidence": round(conf, 3),
                    "is_detected": True,
                }
            )
            ov_boxes.append((box.copy(), tid))
            n_person_dets_total += 1

        # 4. Best on-pitch ball detection
        ball_entry: dict[str, object] | None = None
        if len(b_boxes) > 0:
            order = np.argsort(-b_confs)
            for bi in order:
                bbox = b_boxes[int(bi)]
                bx = 0.5 * float(bbox[0] + bbox[2])
                by = 0.5 * float(bbox[1] + bbox[3])
                bconf = float(b_confs[int(bi)])
                if h_curr is not None:
                    bpt = project_pixel_points(np.array([[bx, by]]), h_curr)[0]
                    if np.all(np.isfinite(bpt)) and (
                        abs(float(bpt[0])) > 0.5 * PITCH_LENGTH_M + ON_PITCH_MARGIN_M
                        or abs(float(bpt[1])) > 0.5 * PITCH_WIDTH_M + ON_PITCH_MARGIN_M
                    ):
                        continue
                ball_entry = {
                    "foot_px": [round(bx, 1), round(by, 1)],
                    "confidence": round(bconf, 3),
                    "is_detected": True,
                }
                n_ball_frames += 1
                break

        raw_frames_out.append(
            {
                "frame_id": frame_idx,
                "timestamp_s": round(frame_idx / fps, 4),
                "period": 1,
                "homography_px_to_pitch": None if h_curr is None else h_curr.tolist(),
                "reproj_error_m": round(reproj_m, 4) if np.isfinite(reproj_m) else None,
                "reproj_error_px": round(reproj_px, 3) if np.isfinite(reproj_px) else None,
                "homography_inliers": n_inl,
                "camera_present": h_curr is not None,
                "tracks": frame_tracks,
                "ball": ball_entry,
            }
        )

        if frame_idx in overlay_targets and h_curr is not None:
            overlay_frames[frame_idx] = (bgr.copy(), h_curr.copy(), ov_boxes)

        prev_gray = gray
        prev_boxes = curr_boxes
        frame_idx += 1
        if frame_idx % 150 == 0:
            print(
                f"  processed {frame_idx}/{n_frames_meta} frames "
                f"(inliers={n_inl}, reproj_px={reproj_px:.2f}, {time.perf_counter() - t0:.1f}s)"
            )
    cap.release()

    # 5. Unsupervised 2-cluster jersey K-Means on early frames + outlier rejection
    print(f"\nFitting 2-cluster jersey K-Means on {len(jersey_samples)} torso samples...")
    feat_mat = np.vstack([s[2] for s in jersey_samples])
    mu_f = feat_mat.mean(axis=0)
    sd_f = np.where(feat_mat.std(axis=0) > 1e-6, feat_mat.std(axis=0), 1.0)
    feat_z = (feat_mat - mu_f) / sd_f

    # Initial fit strictly on bright/saturated outfield subset (exclude dark referee/staff jerseys: L < 80)
    outfield_mask = feat_mat[:, 0] >= 80.0
    fit_z = feat_z[outfield_mask] if int(outfield_mask.sum()) >= 50 else feat_z
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(fit_z)
    # Assign team_white to lowest HSV saturation (neutral white), team_lime to saturated neon lime
    c_raw = km.cluster_centers_ * sd_f + mu_f
    white_idx = int(np.argmin(c_raw[:, 3]))
    lbl_map = {white_idx: "team_white", 1 - white_idx: "team_lime"}
    print(f"  Cluster centers (L, a, b, S): {np.round(c_raw, 1).tolist()} -> {lbl_map}")

    # Compute distances in standardized space; reject outliers (refs/GK/dark coats) > p92 distance
    dists = km.transform(feat_z)
    min_d = np.min(dists, axis=1)
    best_c = np.argmin(dists, axis=1)
    d_thresh = float(np.percentile(min_d[outfield_mask], 95) * 1.35) if outfield_mask.any() else 2.5
    n_assigned = n_unresolved = 0
    for (f_i, trk_j, _feat), dist_i, cl_i, lab_l in zip(
        jersey_samples, min_d, best_c, feat_mat[:, 0], strict=True
    ):
        if lab_l < 80.0 or dist_i > d_thresh:
            raw_frames_out[f_i]["tracks"][trk_j]["team_id"] = None  # type: ignore[index]
            n_unresolved += 1
        else:
            raw_frames_out[f_i]["tracks"][trk_j]["team_id"] = lbl_map[int(cl_i)]  # type: ignore[index]
            n_assigned += 1
    print(
        f"  Jersey assignment: assigned={n_assigned}, unresolved/ref/GK={n_unresolved} "
        f"(d_thresh={d_thresh:.2f})"
    )

    # 6. Write standardized Phase 16A JSON
    payload = {
        "clip_id": "sample_clip",
        "source_video": str(VIDEO_PATH.relative_to(ROOT)),
        "schema_version": CV_SCHEMA_VERSION,
        "fps": fps,
        "image_width": img_w,
        "image_height": img_h,
        "pitch_length_m": PITCH_LENGTH_M,
        "pitch_width_m": PITCH_WIDTH_M,
        "dimensions_verified": False,
        "frames": raw_frames_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    # 7. Save 2x2 visual verification overlay PNG (frames 0, 250, 500, 749)
    tiles = []
    for f_i in sorted(overlay_frames.keys()):
        bgr_f, h_f, boxes_f = overlay_frames[f_i]
        ov = _draw_pitch_overlay(bgr_f, h_f, f"Frame {f_i} ({f_i / fps:.1f} s)")
        # Draw boxes colored by resolved team
        for trk_d, (box_f, _tid) in zip(raw_frames_out[f_i]["tracks"], boxes_f, strict=False):  # type: ignore[arg-type]
            tm = trk_d["team_id"]
            col = (
                (255, 255, 255)
                if tm == "team_white"
                else ((80, 255, 80) if tm == "team_lime" else (0, 128, 255))
            )
            cv2.rectangle(
                ov, (int(box_f[0]), int(box_f[1])), (int(box_f[2]), int(box_f[3])), col, 2
            )
        tiles.append(cv2.resize(ov, (960, 540)))
    if len(tiles) == 4:
        grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
        OUT_OVERLAY_PNG.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT_OVERLAY_PNG), grid)
        print(f"Saved visual overlay check to {OUT_OVERLAY_PNG.relative_to(ROOT)}")

    elapsed = time.perf_counter() - t0
    print(
        f"\nDone in {elapsed:.1f}s | frames={frame_idx} | on_pitch_person_dets={n_person_dets_total} "
        f"| off_pitch_filtered={n_off_pitch_dropped} | ball_frames={n_ball_frames}/{frame_idx}"
    )
    print(f"Saved {OUT_JSON.relative_to(ROOT)} ({OUT_JSON.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
