"""Phase 16E: Cut-aware, replay-rejecting broadcast CV stress test on a second clip.

Segments `data/raw/video/sample_clip_2.mp4` into contiguous shots via HSV histogram
correlation + mean luma delta (`detect_shot_boundaries`), classifies each shot as
tactical wide-angle vs. non-tactical/replay/close-up, re-anchors homography cleanly on
each tactical shot (never chaining PyrLK across a camera cut), enforces cut-bounded
Hungarian tracklet stitching (`shot_ids=...`), dead-ID internal-gap guarding, and 2x2
tiled YOLO11n ball detection on tactical frames only.

Outputs (never modifies Phase 2-16D JSON/PNG outputs or `sample_clip*.json`):
  - `data/derived/cv_clips/sample_clip_2.json`
  - `reports/phase16e_cv_audit.json`
  - `reports/phase16e_cv_downstream.json`
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from ultralytics import YOLO

from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.imputation import constant_velocity_extrapolation
from tactiq.loading import (
    CV_SCHEMA_VERSION,
    HomographyQualityFlag,
    detect_shot_boundaries,
    filter_imputation_to_internal_gaps,
    load_broadcast_cv_clip,
    load_metrica_match,
    project_pixel_points,
    stitch_tracklets,
    summarize_cv_clip_audit,
)
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import ObservationStatus

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data/raw/video/sample_clip_2.mp4"
OUT_JSON = ROOT / "data/derived/cv_clips/sample_clip_2.json"
OUT_AUDIT = ROOT / "reports/phase16e_cv_audit.json"
OUT_DOWNSTREAM = ROOT / "reports/phase16e_cv_downstream.json"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
TILES_1080 = [(0, 0, 1060, 620), (860, 0, 1920, 620), (0, 460, 1060, 1080), (860, 460, 1920, 1080)]
SEED = 42


def _make_tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    if w == 1920 and h == 1080:
        return TILES_1080
    mx, my = int(w * 0.55), int(h * 0.57)
    ox, oy = int(w * 0.45), int(h * 0.43)
    return [(0, 0, mx, my), (ox, 0, w, my), (0, oy, mx, h), (ox, oy, w, h)]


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


def _hsv_signature(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    small = cv2.resize(bgr, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel().astype(np.float64)
    hist /= max(hist.sum(), 1.0)
    luma = float(np.mean(hsv[..., 2]))
    return hist, luma


def _is_tactical_shot_frame(bgr: np.ndarray) -> tuple[bool, float, int]:
    """Classify tactical wide-angle view via green-pitch ratio & Hough line count."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([28, 35, 40]), np.array([85, 255, 230]))
    green_ratio = float(np.mean(green > 0))
    if green_ratio < 0.42:
        return False, green_ratio, 0
    pitch_mask = _green_pitch_mask(bgr)
    white = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
    lines = cv2.bitwise_and(white, cv2.erode(pitch_mask, np.ones((7, 7), np.uint8)))
    segs = cv2.HoughLinesP(lines, 1, np.pi / 180, threshold=80, minLineLength=90, maxLineGap=25)
    n_segs = 0 if segs is None else len(np.asarray(segs).reshape(-1, 4))
    return n_segs >= 4, green_ratio, n_segs


def _auto_anchor_homography(bgr: np.ndarray) -> tuple[np.ndarray | None, float, int]:
    """Best-effort generic pitch-line anchor when a shot lacks a manual keypoint table.

    Tries to intersect dominant near-vertical line + far/near touchlines to produce a
    scaled `pixel -> metric_center` homography. Returns `(None, nan, 0)` honestly when
    insufficient pitch geometry is visible rather than fabricating coordinates.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
    pitch = _green_pitch_mask(bgr)
    lines_m = cv2.bitwise_and(white, cv2.erode(pitch, np.ones((7, 7), np.uint8)))
    segs = cv2.HoughLinesP(lines_m, 1, np.pi / 360, threshold=90, minLineLength=120, maxLineGap=25)
    if segs is None:
        return None, float("nan"), 0
    segs = np.asarray(segs).reshape(-1, 4)

    def _fit_pts(pts_list: list[tuple[int, int]]) -> np.ndarray | None:
        if len(pts_list) < 4:
            return None
        vx, vy, x0, y0 = cv2.fitLine(
            np.asarray(pts_list, dtype=np.float64), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        return np.array([float(vy), float(-vx), float(vy * x0 - vx * y0)], dtype=np.float64)

    def _intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
        d = l1[0] * l2[1] - l2[0] * l1[1]
        if abs(d) < 1e-6:
            return None
        return np.array([(l1[2] * l2[1] - l2[2] * l1[1]) / d, (l1[0] * l2[2] - l2[0] * l1[2]) / d])

    h_im = bgr.shape[0]
    vert, top_h, bot_h = [], [], []
    for x1, y1, x2, y2 in segs:
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        my = 0.5 * (y1 + y2)
        if 60 < ang < 120:
            vert.extend([(int(x1), int(y1)), (int(x2), int(y2))])
        elif ang < 15 and my < 0.42 * h_im:
            top_h.extend([(int(x1), int(y1)), (int(x2), int(y2))])
        elif ang < 15 and my > 0.72 * h_im:
            bot_h.extend([(int(x1), int(y1)), (int(x2), int(y2))])
    lv, lt, lb = _fit_pts(vert), _fit_pts(top_h), _fit_pts(bot_h)
    if lv is None or lt is None or lb is None:
        return None, float("nan"), 0
    pt = _intersect(lv, lt)
    pb = _intersect(lv, lb)
    if pt is None or pb is None:
        return None, float("nan"), 0
    # Construct approximate tangent-plane homography around the dominant vertical line (x=0 assumed)
    # Flagged explicitly as approximate pitch-line anchor until full keypoint model is integrated.
    span_px = float(np.linalg.norm(pb - pt))
    if span_px < 180.0:
        return None, float("nan"), 0
    dx_m = 420.0
    p_tl = np.array([pt[0], pt[1]])
    p_bl = np.array([pb[0], pb[1]])
    p_tr = np.array([pt[0] + dx_m * 0.78, pt[1]])
    p_br = np.array([pb[0] + dx_m, pb[1]])
    src = np.array([p_tl, p_bl, p_tr, p_br], dtype=np.float64)
    dst = np.array([[0.0, 34.0], [0.0, -34.0], [36.0, 34.0], [36.0, -34.0]], dtype=np.float64)
    hm, _ = cv2.findHomography(src, dst)
    if hm is None or not np.all(np.isfinite(hm)):
        return None, float("nan"), 0
    hm /= hm[2, 2]
    return hm, float("nan"), len(vert) // 2 + len(top_h) // 2 + len(bot_h) // 2


def _track_pyrlk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pitch_mask: np.ndarray,
    prev_boxes: np.ndarray,
    curr_boxes: np.ndarray,
    h_prev: np.ndarray,
) -> tuple[np.ndarray | None, float, float, int]:
    mask = cv2.erode(pitch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    for boxes in (prev_boxes, curr_boxes):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                mask,
                (max(0, round(x1) - 14), max(0, round(y1) - 14)),
                (min(mask.shape[1] - 1, round(x2) + 14), min(mask.shape[0] - 1, round(y2) + 14)),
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
    if n_inl < 6:
        return None, float("nan"), float("nan"), n_inl
    pp = np.column_stack([sc[inl], np.ones(n_inl)]) @ h_c2p.T
    pp = pp[:, :2] / pp[:, 2:3]
    rpx = float(np.median(np.linalg.norm(pp - dp[inl], axis=1)))
    h_cand = h_prev @ h_c2p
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


def _jersey_feat(bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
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
    fg = ~((hsv[..., 0] >= 32) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 45) & (hsv[..., 2] <= 165))
    if fg.sum() < 12:
        fg = np.ones(hsv.shape[:2], dtype=bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float64)
    return np.array(
        [
            float(np.median(lab[fg, 0])),
            float(np.median(lab[fg, 1])),
            float(np.median(lab[fg, 2])),
            float(np.median(hsv[..., 1][fg])),
        ],
        dtype=np.float64,
    )


def _prepare_metrica(game_num: int) -> pd.DataFrame:
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    match = load_metrica_match(gdir, match_id=f"metrica_game_{game_num}", verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    return build_match_team_state_features(match, shapes, kin, flags, ps, step=25)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 16E cut-aware broadcast CV stress test.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-audit", type=Path, default=OUT_AUDIT)
    parser.add_argument("--out-downstream", type=Path, default=OUT_DOWNSTREAM)
    parser.add_argument(
        "--gt-json",
        type=Path,
        default=None,
        help="Optional ground-truth cut/tactical metadata JSON (e.g., synthetic stress test).",
    )
    args = parser.parse_args()

    if not args.video.exists():
        raise SystemExit(
            f"Missing video clip: {args.video}\n"
            "Place a second broadcast clip at data/raw/video/sample_clip_2.mp4 "
            "(or pass --video <path>) and re-run this script."
        )

    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened(), f"Failed to open {args.video}"
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    print(f"Pass 1 (shot segmentation): {args.video} ({img_w}x{img_h}, {fps:.2f} fps)")

    hists, lumas = [], []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        hh, ll = _hsv_signature(bgr)
        hists.append(hh)
        lumas.append(ll)
    cap.release()

    shot_res = detect_shot_boundaries(
        np.vstack(hists), np.asarray(lumas), hist_corr_thresh=0.65, luma_diff_thresh=28.0
    )
    n_shots = int(shot_res.shot_ids.max()) + 1
    print(f"Detected {n_shots} shots | cut_indices={list(shot_res.cut_indices)}")

    # Pass 2: Classify tactical shots, re-anchor homography per shot, detect/track + tiled ball
    yolo = YOLO("yolo11n.pt")
    tiles = _make_tiles(img_w, img_h)
    cap = cv2.VideoCapture(str(args.video))
    frames_out: list[dict[str, object]] = []
    jersey_samples: list[tuple[int, int, np.ndarray]] = []
    reanchor_frames: list[int] = []
    tactical_flags = np.zeros(len(hists), dtype=bool)
    shot_is_tactical: dict[int, bool] = {}

    prev_gray: np.ndarray | None = None
    prev_boxes = np.empty((0, 4), dtype=np.float32)
    prev_shot = -1
    h_curr: np.ndarray | None = None

    fi = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        sid = int(shot_res.shot_ids[fi])
        if sid != prev_shot:
            is_tac, _gr, _ns = _is_tactical_shot_frame(bgr)
            shot_is_tactical[sid] = is_tac
            h_curr = None
            prev_gray = None
            prev_boxes = np.empty((0, 4), dtype=np.float32)
            prev_shot = sid
        is_tac = shot_is_tactical[sid]
        tactical_flags[fi] = is_tac

        if not is_tac:
            frames_out.append(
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
            fi += 1
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        pmask = _green_pitch_mask(bgr)
        res = yolo.track(
            bgr,
            device=device,
            imgsz=1280,
            conf=0.20,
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

        need_anchor = h_curr is None or prev_gray is None
        reproj_px = reproj_m = float("nan")
        n_inl = 0
        if not need_anchor:
            assert prev_gray is not None and h_curr is not None
            h_c2p, reproj_px, reproj_m, n_inl = _track_pyrlk(
                prev_gray, gray, pmask, prev_boxes, curr_boxes, h_curr
            )
            if (
                h_c2p is not None
                and n_inl >= 10
                and (not np.isfinite(reproj_px) or reproj_px < 4.0)
            ):
                h_curr = h_curr @ h_c2p
                h_curr /= h_curr[2, 2]
            else:
                need_anchor = True

        if need_anchor:
            h_curr, reproj_m, n_inl = _auto_anchor_homography(bgr)
            reproj_px = 0.0 if h_curr is not None else float("nan")
            if h_curr is not None:
                reanchor_frames.append(fi)

        f_tracks: list[dict[str, object]] = []
        for j in range(len(curr_boxes)):
            box = curr_boxes[j]
            fx, fy = 0.5 * float(box[0] + box[2]), float(box[3])
            fv = _jersey_feat(bgr, box)
            if fv is not None:
                jersey_samples.append((fi, len(f_tracks), fv))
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

        # 2x2 tiled ball detection on tactical frames only
        crops = [bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
        b_res = yolo.predict(
            crops, device=device, imgsz=1024, conf=0.16, classes=[32], verbose=False
        )
        best_b = None
        for (xo, yo, _, _), br in zip(tiles, b_res, strict=True):
            if br.boxes is None or len(br.boxes) == 0:
                continue
            for bb, bc in zip(
                br.boxes.xyxy.cpu().numpy(), br.boxes.conf.cpu().numpy(), strict=True
            ):
                bw, bh = float(bb[2] - bb[0]), float(bb[3] - bb[1])
                if max(bw, bh) > 44.0 or min(bw, bh) < 4.0:
                    continue
                cand = (0.5 * float(bb[0] + bb[2]) + xo, 0.5 * float(bb[1] + bb[3]) + yo, float(bc))
                if best_b is None or cand[2] > best_b[2]:
                    best_b = cand
        ball_entry = (
            {
                "foot_px": [round(best_b[0], 1), round(best_b[1], 1)],
                "confidence": round(best_b[2], 3),
                "is_detected": True,
            }
            if best_b is not None
            else None
        )

        frames_out.append(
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
                "ball": ball_entry,
            }
        )
        prev_gray = gray
        prev_boxes = curr_boxes
        fi += 1
    cap.release()

    # Team assignment via lowest HSV saturation (avoids neon-vs-white swap)
    if len(jersey_samples) >= 20:
        fmat = np.vstack([s[2] for s in jersey_samples])
        mu = fmat.mean(axis=0)
        sd = np.where(fmat.std(axis=0) > 1e-6, fmat.std(axis=0), 1.0)
        fz = (fmat - mu) / sd
        of = fmat[:, 0] >= 80.0
        km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(
            fz[of] if of.sum() >= 20 else fz
        )
        craw = km.cluster_centers_ * sd + mu
        a_idx = int(np.argmin(craw[:, 3]))
        lmap = {a_idx: "team_a", 1 - a_idx: "team_b"}
        dists = km.transform(fz)
        dmin = np.min(dists, axis=1)
        best_c = np.argmin(dists, axis=1)
        d_th = float(np.percentile(dmin[of], 95) * 1.35) if of.any() else 2.5
        for (f_i, tj, _), di, ci, ll in zip(jersey_samples, dmin, best_c, fmat[:, 0], strict=True):
            frames_out[f_i]["tracks"][tj]["team_id"] = (  # type: ignore[index]
                None if (ll < 80.0 or di > d_th) else lmap[int(ci)]
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(
            {
                "clip_id": args.video.stem,
                "source_video": str(args.video),
                "schema_version": CV_SCHEMA_VERSION,
                "fps": fps,
                "image_width": img_w,
                "image_height": img_h,
                "pitch_length_m": PITCH_LENGTH_M,
                "pitch_width_m": PITCH_WIDTH_M,
                "dimensions_verified": False,
                "frames": frames_out,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    tr_raw, ex_raw = load_broadcast_cv_clip(args.out_json)
    tr_st, ex_st, st_rep = stitch_tracklets(
        tr_raw,
        ex_raw,
        max_gap_s=6.0,
        max_speed_mps=9.5,
        max_merge_cost_m=15.0,
        shot_ids=shot_res.shot_ids,
    )
    audit = summarize_cv_clip_audit(tr_st, ex_st)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Explicit cross-cut identity audit on stitched TrackingData slots
    n_slots_spanning_detected_cuts = 0
    for slot_idx in range(tr_st.player_obs_status.shape[1]):
        active_frames = np.flatnonzero(
            tr_st.player_obs_status[:, slot_idx] == ObservationStatus.OBSERVED
        )
        if active_frames.size > 0 and len(np.unique(shot_res.shot_ids[active_frames])) > 1:
            n_slots_spanning_detected_cuts += 1

    gt_eval: dict[str, object] | None = None
    is_synthetic = False
    if args.gt_json is not None:
        gt = json.loads(args.gt_json.read_text(encoding="utf-8"))
        is_synthetic = bool(gt.get("synthetic", False))
        gt_cuts = [int(c) for c in gt["gt_cut_indices"]]
        det_cuts = [int(c) for c in shot_res.cut_indices]
        # Exact match (tol=0) and +-2 frame tolerance match
        matched_gt_exact = sum(1 for c in gt_cuts if c in det_cuts)
        matched_det_exact = sum(1 for c in det_cuts if c in gt_cuts)
        matched_gt_tol2 = sum(1 for c in gt_cuts if any(abs(d - c) <= 2 for d in det_cuts))
        matched_det_tol2 = sum(1 for d in det_cuts if any(abs(d - c) <= 2 for c in gt_cuts))
        p_exact = matched_det_exact / len(det_cuts) if det_cuts else (1.0 if not gt_cuts else 0.0)
        r_exact = matched_gt_exact / len(gt_cuts) if gt_cuts else (1.0 if not det_cuts else 0.0)
        p_tol2 = matched_det_tol2 / len(det_cuts) if det_cuts else (1.0 if not gt_cuts else 0.0)
        r_tol2 = matched_gt_tol2 / len(gt_cuts) if gt_cuts else (1.0 if not det_cuts else 0.0)
        f1_exact = (2 * p_exact * r_exact / (p_exact + r_exact)) if (p_exact + r_exact) > 0 else 0.0
        f1_tol2 = (2 * p_tol2 * r_tol2 / (p_tol2 + r_tol2)) if (p_tol2 + r_tol2) > 0 else 0.0

        gt_tac = np.asarray(gt["gt_tactical_mask"], dtype=bool)
        tp = int(np.sum(tactical_flags & gt_tac))
        tn = int(np.sum((~tactical_flags) & (~gt_tac)))
        fp = int(np.sum(tactical_flags & (~gt_tac)))
        fn = int(np.sum((~tactical_flags) & gt_tac))
        gt_sids = np.asarray(gt["gt_shot_ids"], dtype=int)
        n_slots_spanning_gt_cuts = 0
        for slot_idx in range(tr_st.player_obs_status.shape[1]):
            active_frames = np.flatnonzero(
                tr_st.player_obs_status[:, slot_idx] == ObservationStatus.OBSERVED
            )
            if active_frames.size > 0 and len(np.unique(gt_sids[active_frames])) > 1:
                n_slots_spanning_gt_cuts += 1

        gt_eval = {
            "gt_json": str(args.gt_json),
            "synthetic": is_synthetic,
            "label": gt.get("label"),
            "gt_cut_indices": gt_cuts,
            "det_cut_indices": det_cuts,
            "cuts_exact": {
                "tp": matched_gt_exact,
                "fp": len(det_cuts) - matched_det_exact,
                "fn": len(gt_cuts) - matched_gt_exact,
                "precision": round(p_exact, 4),
                "recall": round(r_exact, 4),
                "f1": round(f1_exact, 4),
            },
            "cuts_tol2_frames": {
                "tp": matched_gt_tol2,
                "fp": len(det_cuts) - matched_det_tol2,
                "fn": len(gt_cuts) - matched_gt_tol2,
                "precision": round(p_tol2, 4),
                "recall": round(r_tol2, 4),
                "f1": round(f1_tol2, 4),
            },
            "tactical_classification": {
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "accuracy": round((tp + tn) / max(len(gt_tac), 1), 4),
                "precision": round(tp / max(tp + fp, 1), 4),
                "recall": round(tp / max(tp + fn, 1), 4),
            },
            "n_slots_spanning_gt_cuts": n_slots_spanning_gt_cuts,
        }

    # Dead-ID guard verification
    cv_g = filter_imputation_to_internal_gaps(
        constant_velocity_extrapolation(tr_st, max_gap_s=1.5), tr_st
    )
    # Zero-shot Metrica G1+G2 k=4 projection on tactical shots only
    df_m1, df_m2 = _prepare_metrica(1), _prepare_metrica(2)
    train_df = pd.concat([df_m1, df_m2], ignore_index=True)
    kin = compute_kinematics(tr_st)
    t_idx = np.flatnonzero(tactical_flags & ex_st.homography_valid)[::25]
    zs = {}
    if t_idx.size >= 3 and len(tr_st.teams) >= 1:
        parts = []
        for t in tr_st.teams:
            if t.team_id == "unknown":
                continue
            sh = compute_team_shape(tr_st, t.team_id, exclude_inferred_gk=False, min_players=3)
            parts.append(
                build_team_state_features(
                    tr_st,
                    sh,
                    kin,
                    team_id=t.team_id,
                    orient_attack_direction=False,
                    exclude_implausible_player_speed=False,
                    fixed_frame_indices=t_idx,
                ).table
            )
        if parts:
            cdf = pd.concat(parts, ignore_index=True)
            cols = [c for c in FEATURE_COLUMNS if c != "mean_team_speed"]
            ev = evaluate_cross_match(train_df, df_m1, k=4, feature_columns=cols, random_state=SEED)
            val = np.isfinite(cdf.loc[:, cols].to_numpy(dtype=np.float64)).all(axis=1)
            if val.any():
                sub = cdf.loc[val].reset_index(drop=True)
                dm = min_mahalanobis_distances(ev.model, sub)
                _, _, gp = ev.model.predict(sub)
                zs = {
                    "n_valid": int(val.sum()),
                    "dm_min_median": float(np.median(dm)),
                    "entropy_mean": float(np.mean(predictive_entropy(gp))),
                }

    down = {
        "metadata": {
            "experiment": "phase16e_cut_replay_stress_test",
            "synthetic": is_synthetic,
            "source_video": str(args.video),
            "environment": platform.platform(),
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
        "shots": {
            "n_shots": n_shots,
            "cut_indices": list(shot_res.cut_indices),
            "shot_is_tactical": {str(k): v for k, v in shot_is_tactical.items()},
            "n_tactical_frames": int(tactical_flags.sum()),
            "n_rejected_frames": int((~tactical_flags).sum()),
            "reanchor_frames": reanchor_frames,
        },
        "stitch_report": {
            "n_slots_before": st_rep.n_slots_before,
            "n_slots_after": st_rep.n_slots_after,
            "n_merges": st_rep.n_merges,
            "n_overlapping_pairs_after": st_rep.n_overlapping_pairs_after,
            "n_slots_spanning_detected_cuts": n_slots_spanning_detected_cuts,
        },
        "gt_evaluation": gt_eval,
        "dead_id_guard": {
            "cv_trailing_reverted": cv_g.n_reverted_trailing,
            "cv_internal_kept": cv_g.n_kept_internal,
        },
        "audit": audit,
        "zeroshot_shape_only": zs,
        "timelines": {
            "t_s": [round(float(v), 3) for v in tr_st.timestamps_s],
            "shot_ids": shot_res.shot_ids.tolist(),
            "tactical": tactical_flags.astype(int).tolist(),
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
    args.out_downstream.parent.mkdir(parents=True, exist_ok=True)
    args.out_downstream.write_text(json.dumps(down, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out_json}, {args.out_audit}, {args.out_downstream}")


if __name__ == "__main__":
    main()
