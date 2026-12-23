"""Phase 16D: Fix real-CV blockers on `sample_clip.mp4` -> `sample_clip_v2.json`.

Addresses the two bottlenecks identified in Phase 16C without touching `sample_clip.json`
or any Phase 2-16C outputs:
  1. Offline deterministic tracklet stitching (`stitch_tracklets`, Hungarian matching with
     non-overlap, team compatibility, kinematic gate, and CIELAB/HSV jersey appearance)
     plus explicit dead-ID internal-gap guard (`filter_imputation_to_internal_gaps`).
  2. 2x2 overlapping tiled YOLO11n ball detection (`imgsz=1024`, `conf=0.14`, MPS) with
     cross-tile deduplication, box-size filtering, data-driven static-FP rejection, and
     kinematic ball linking (`<= 42 m/s`). Directly detected plausible balls stay
     `OBSERVED` (`NONE`); short internal bridges (`<= 1.0 s`) are isolated strictly in
     `BroadcastCVExtras.model_ball_xy` (`INTERPOLATED`).

Outputs:
  - `data/derived/cv_clips/sample_clip_v2.json`
  - `reports/phase16d_cv_downstream.json`
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.imputation import (
    MaskedTemporalMLP,
    TemporalTrainingConfig,
    apply_temporal_model_imputation,
    build_masked_training_samples,
    constant_velocity_extrapolation,
)
from tactiq.loading import (
    CV_SCHEMA_VERSION,
    HomographyQualityFlag,
    filter_imputation_to_internal_gaps,
    load_broadcast_cv_clip,
    load_metrica_match,
    load_skillcorner_match,
    project_pixel_points,
    stitch_tracklets,
)
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import (
    AttackingDirectionInfo,
    EstimateSource,
    ObservationStatus,
    TeamMetadata,
    TrackingData,
)

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "data/raw/video/sample_clip.mp4"
IN_JSON = ROOT / "data/derived/cv_clips/sample_clip.json"
OUT_V2_JSON = ROOT / "data/derived/cv_clips/sample_clip_v2.json"
PHASE15_JSON = ROOT / "reports/phase15_temporal_eval.json"
PHASE16B_AUDIT = ROOT / "reports/phase16b_cv_audit.json"
PHASE16C_JSON = ROOT / "reports/phase16c_cv_downstream.json"
SC_ROOT = ROOT / "data/raw/skillcorner"
OUT_REPORT_JSON = ROOT / "reports/phase16d_cv_downstream.json"

SEED = 42
K_CLUSTERS = 4
STEP_1HZ = 25
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
TILES = [(0, 0, 1060, 620), (860, 0, 1920, 620), (0, 460, 1060, 1080), (860, 460, 1920, 1080)]
BALL_MAX_SPEED_MPS = 42.0
BALL_BRIDGE_MAX_GAP_S = 1.0
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")


def _jersey_feature(bgr: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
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
    grass = (hsv[..., 0] >= 32) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 45) & (hsv[..., 2] <= 165)
    fg = ~grass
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


def _dedupe_tile_boxes(
    cands: list[tuple[float, float, float, float, float]],
) -> list[tuple[float, float, float, float, float]]:
    """Center-distance NMS across overlapping tiles: `(cx, cy, bw, bh, conf)`."""
    if not cands:
        return []
    ordered = sorted(cands, key=lambda c: -c[4])
    kept: list[tuple[float, float, float, float, float]] = []
    for c in ordered:
        if any(np.hypot(c[0] - k[0], c[1] - k[1]) < 16.0 for k in kept):
            continue
        kept.append(c)
    return kept


def _filter_static_fps(
    cands_by_frame: list[list[tuple[float, float, float, float, float, float, float]]],
    player_xy: np.ndarray,
    player_obs: np.ndarray,
) -> tuple[list[list[tuple[float, float, float, float, float, float, float]]], int]:
    """Drop pitch-plane clusters repeating >= 30 frames with players typically far away."""
    counts: dict[tuple[int, int], int] = {}
    near_hits: dict[tuple[int, int], int] = {}
    for fi, cands in enumerate(cands_by_frame):
        p_ok = player_xy[fi, player_obs[fi]]
        seen_bins: set[tuple[int, int]] = set()
        for c in cands:
            xm, ym = c[5], c[6]
            bkey = (int(np.floor(xm / 1.2)), int(np.floor(ym / 1.2)))
            if bkey in seen_bins:
                continue
            seen_bins.add(bkey)
            counts[bkey] = counts.get(bkey, 0) + 1
            if p_ok.size > 0 and float(np.min(np.hypot(p_ok[:, 0] - xm, p_ok[:, 1] - ym))) < 3.0:
                near_hits[bkey] = near_hits.get(bkey, 0) + 1

    static_bins = {
        bk
        for bk, cnt in counts.items()
        if cnt >= 25 and (near_hits.get(bk, 0) / max(cnt, 1)) < 0.25
    }
    n_removed = 0
    cleaned: list[list[tuple[float, float, float, float, float, float, float]]] = []
    for cands in cands_by_frame:
        keep_f = []
        for c in cands:
            bkey = (int(np.floor(c[5] / 1.2)), int(np.floor(c[6] / 1.2)))
            if bkey in static_bins:
                n_removed += 1
            else:
                keep_f.append(c)
        cleaned.append(keep_f)
    return cleaned, n_removed


def _link_ball_detections(
    cands_by_frame: list[list[tuple[float, float, float, float, float, float, float]]],
    timestamps_s: np.ndarray,
    *,
    max_gap_s: float = 1.2,
    max_speed_mps: float = BALL_MAX_SPEED_MPS,
) -> tuple[list[tuple[float, float, float, float, float, float, float] | None], int]:
    """Select globally consistent moving ball track via dynamic programming (Viterbi-style).

    Prefers high-confidence detections consistent with `dist <= 2.5 + max_speed_mps * dt`.
    Never creates fake detections; unselected frames stay `None`.
    """
    n_t = len(cands_by_frame)
    # Build flat node list sorted by frame
    # Node tuple: (frame_idx, cand_tuple)
    nodes: list[tuple[int, tuple[float, float, float, float, float, float, float]]] = []
    for fi, cands in enumerate(cands_by_frame):
        for c in cands:
            nodes.append((fi, c))
    if not nodes:
        return [None] * n_t, 0

    n_nodes = len(nodes)
    dp = np.array([c[4] for _, c in nodes], dtype=np.float64)
    prev = np.full(n_nodes, -1, dtype=np.int32)
    f_arr = np.array([fi for fi, _ in nodes], dtype=np.int32)

    for j in range(n_nodes):
        fj, cj = nodes[j]
        tj = float(timestamps_s[fj])
        xm_j, ym_j, conf_j = cj[5], cj[6], cj[4]
        # Look back over window <= max_gap_s
        lo = int(np.searchsorted(f_arr, fj - int(np.ceil(max_gap_s * 25.0)) - 1, side="left"))
        best_score = dp[j]
        best_i = -1
        for i in range(lo, j):
            fi, ci = nodes[i]
            if fi == fj:
                break
            dt = tj - float(timestamps_s[fi])
            if dt <= 0.0 or dt > max_gap_s + 1e-9:
                continue
            dist = float(np.hypot(xm_j - ci[5], ym_j - ci[6]))
            if dist > 2.5 + max_speed_mps * dt:
                continue
            # Slight reward for shorter gap & closer spatial match + detection confidence
            score = dp[i] + conf_j - 0.018 * dist - 0.12 * dt
            if score > best_score:
                best_score = score
                best_i = i
        dp[j] = best_score
        prev[j] = best_i

    # Backtrack best chain
    end_idx = int(np.argmax(dp))
    selected: list[tuple[float, float, float, float, float, float, float] | None] = [None] * n_t
    cur = end_idx
    n_obs = 0
    while cur >= 0:
        fi, c = nodes[cur]
        selected[fi] = c
        n_obs += 1
        cur = int(prev[cur])
    return selected, n_obs


def _prepare_metrica(game_num: int) -> pd.DataFrame:
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    match = load_metrica_match(gdir, match_id=f"metrica_game_{game_num}", verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    return build_match_team_state_features(match, shapes, kin, flags, ps, step=STEP_1HZ)


def _with_clip_directions(tr: TrackingData) -> TrackingData:
    dir_map = {"team_white": "+x", "team_lime": "-x", "unknown": "unknown"}
    new_teams = tuple(
        TeamMetadata(
            team_id=t.team_id,
            raw_label=t.raw_label,
            name=t.name,
            attacking_direction_by_period=(
                (
                    1,
                    AttackingDirectionInfo(
                        dir_map.get(t.team_id, "unknown"),  # type: ignore[arg-type]
                        "inferred_gk" if t.team_id in ("team_white", "team_lime") else "unknown",
                    ),
                ),
            ),
        )
        for t in tr.teams
    )
    return TrackingData(
        player_xy=tr.player_xy.copy(),
        player_obs_status=tr.player_obs_status.copy(),
        player_part_status=tr.player_part_status.copy(),
        ball_xy=tr.ball_xy.copy(),
        ball_obs_status=tr.ball_obs_status.copy(),
        frame_ids=tr.frame_ids.copy(),
        timestamps_s=tr.timestamps_s.copy(),
        periods=tr.periods.copy(),
        frame_flags=tr.frame_flags.copy(),
        coordinate_spec=tr.coordinate_spec,
        metadata=tr.metadata,
        teams=new_teams,
        players=tr.players,
        events=None,
    )


def _train_phase15_mlp() -> MaskedTemporalMLP:
    p15 = json.loads(PHASE15_JSON.read_text(encoding="utf-8"))
    split = p15["metadata"]["split"]
    x_tr, y_tr = [], []
    for i, mid in enumerate(split["train_ids"]):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _ = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=1.5,
            max_gap_s=15.0,
            max_samples=5000,
            seed=SEED + i,
        )
        x_tr.append(xi)
        y_tr.append(yi)
    x_va, y_va = [], []
    for i, mid in enumerate(split["val_ids"]):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _ = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=1.5,
            max_gap_s=15.0,
            max_samples=4000,
            seed=100 + SEED + i,
        )
        x_va.append(xi)
        y_va.append(yi)
    mlp = MaskedTemporalMLP(hidden_dim=64, seed=SEED)
    mlp.fit(
        np.concatenate(x_tr, axis=0),
        np.concatenate(y_tr, axis=0),
        np.concatenate(x_va, axis=0),
        np.concatenate(y_va, axis=0),
        TemporalTrainingConfig(
            hidden_dim=64,
            learning_rate=2e-3,
            weight_decay=1e-4,
            batch_size=512,
            max_epochs=45,
            patience=8,
            augment_lateral_flip=True,
            seed=SEED,
        ),
    )
    return mlp


def main() -> None:
    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Phase 16B clip from {IN_JSON.relative_to(ROOT)}...")
    tr_raw, ex_raw = load_broadcast_cv_clip(IN_JSON)
    obs_raw = tr_raw.player_obs_status == ObservationStatus.OBSERVED
    n_t = tr_raw.n_frames
    ts = tr_raw.timestamps_s

    # 1. Single video pass: 2x2 overlapping tiled YOLO ball detection + per-slot jersey appearance
    print(f"Running 2x2 tiled YOLO11n ball detection on {n_t} frames (device={device})...")
    yolo = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Failed to open {VIDEO_PATH}"

    app_samples: dict[int, list[np.ndarray]] = {}
    cands_by_frame: list[list[tuple[float, float, float, float, float, float, float]]] = []
    n_raw_tile_cands = 0

    for fi in range(n_t):
        ok, bgr = cap.read()
        if not ok:
            break
        # Extract jersey appearance vectors (up to 15 frames evenly per slot keeps it fast)
        for s in np.flatnonzero(obs_raw[fi]):
            if len(app_samples.get(int(s), [])) < 15:
                bbox = ex_raw.player_bbox_xyxy[fi, s]
                if np.all(np.isfinite(bbox)):
                    fv = _jersey_feature(bgr, bbox)
                    if fv is not None:
                        app_samples.setdefault(int(s), []).append(fv)

        # Batched 2x2 tiled ball inference
        crops = [bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in TILES]
        results = yolo.predict(
            crops, device=device, imgsz=1024, conf=0.14, classes=[32], verbose=False
        )
        raw_c: list[tuple[float, float, float, float, float]] = []
        for (x1_o, y1_o, _, _), r in zip(TILES, results, strict=True):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for box, cf in zip(xyxy, confs, strict=True):
                bw = float(box[2] - box[0])
                bh = float(box[3] - box[1])
                if max(bw, bh) > 44.0 or min(bw, bh) < 4.0:
                    continue
                if max(bw, bh) / max(min(bw, bh), 1.0) > 2.2:
                    continue
                cx = 0.5 * float(box[0] + box[2]) + x1_o
                cy = 0.5 * float(box[1] + box[3]) + y1_o
                raw_c.append((cx, cy, bw, bh, float(cf)))

        deduped = _dedupe_tile_boxes(raw_c)
        n_raw_tile_cands += len(deduped)
        h_f = ex_raw.homography_matrix[fi]
        pitch_cands: list[tuple[float, float, float, float, float, float, float]] = []
        if ex_raw.homography_valid[fi] and deduped:
            pts_px = np.array([[c[0], c[1]] for c in deduped], dtype=np.float64)
            pts_m = project_pixel_points(pts_px, h_f)
            for c, pm in zip(deduped, pts_m, strict=True):
                if not np.all(np.isfinite(pm)):
                    continue
                if (
                    abs(float(pm[0])) > 0.5 * PITCH_LENGTH_M + 1.0
                    or abs(float(pm[1])) > 0.5 * PITCH_WIDTH_M + 1.0
                ):
                    continue
                pitch_cands.append((c[0], c[1], c[2], c[3], c[4], float(pm[0]), float(pm[1])))
        cands_by_frame.append(pitch_cands)

        if (fi + 1) % 150 == 0:
            print(f"  processed {fi + 1}/{n_t} frames ({time.perf_counter() - t0:.1f}s)")
    cap.release()

    # 2. Static-FP rejection & DP kinematic ball linking
    cleaned_cands, n_static_removed = _filter_static_fps(
        cands_by_frame, tr_raw.player_xy.astype(np.float64), obs_raw
    )
    linked_ball, n_ball_obs = _link_ball_detections(cleaned_cands, ts, max_gap_s=1.2)
    print(
        f"Ball pipeline: raw_tile_cands={n_raw_tile_cands}, static_fp_removed={n_static_removed}, "
        f"linked_OBSERVED={n_ball_obs}/{n_t} ({n_ball_obs / n_t * 100:.1f}%)"
    )

    # Short internal linear bridges (<= 1.0 s) stored strictly in model_ball_xy (INTERPOLATED)
    ball_bridge: dict[int, tuple[float, float]] = {}
    obs_ball_idx = [fi for fi, b in enumerate(linked_ball) if b is not None]
    for k in range(len(obs_ball_idx) - 1):
        i0, i1 = obs_ball_idx[k], obs_ball_idx[k + 1]
        if i1 - i0 <= 1:
            continue
        dt = float(ts[i1] - ts[i0])
        if dt > BALL_BRIDGE_MAX_GAP_S + 1e-9:
            continue
        p0 = np.array([linked_ball[i0][5], linked_ball[i0][6]], dtype=np.float64)  # type: ignore[index]
        p1 = np.array([linked_ball[i1][5], linked_ball[i1][6]], dtype=np.float64)  # type: ignore[index]
        for mid_f in range(i0 + 1, i1):
            alpha = float((ts[mid_f] - ts[i0]) / dt)
            pm = p0 + alpha * (p1 - p0)
            ball_bridge[mid_f] = (float(pm[0]), float(pm[1]))
    print(
        f"  Ball internal INTERPOLATED bridges (<=1.0 s, sidecar only): {len(ball_bridge)} frames"
    )

    # 3. Offline Hungarian tracklet stitching (spatial + appearance)
    slot_app = {s: np.median(np.vstack(vs), axis=0) for s, vs in app_samples.items() if vs}
    st_tr, st_ex, st_rep = stitch_tracklets(
        tr_raw,
        ex_raw,
        max_gap_s=8.0,
        max_speed_mps=9.5,
        base_slack_m=2.0,
        max_merge_cost_m=15.0,
        appearance_vectors=slot_app,
        appearance_weight=0.05,
        max_appearance_dist=55.0,
        allow_unknown_cross_match=False,
        n_passes=5,
    )
    print(
        f"Tracklet stitching: {st_rep.n_slots_before} -> {st_rep.n_slots_after} slots "
        f"(merges={st_rep.n_merges}, by_team={st_rep.n_merges_by_team}, "
        f"overlaps_after={st_rep.n_overlapping_pairs_after})"
    )

    # 4. Write upgraded `data/derived/cv_clips/sample_clip_v2.json` (preserving sample_clip.json)
    st_obs = st_tr.player_obs_status == ObservationStatus.OBSERVED
    v2_frames: list[dict[str, object]] = []
    for fi in range(n_t):
        tracks_f: list[dict[str, object]] = []
        for s in np.flatnonzero(st_obs[fi]):
            pm = st_tr.players[int(s)]
            bb = st_ex.player_bbox_xyxy[fi, s]
            cf = st_ex.player_det_conf[fi, s]
            tracks_f.append(
                {
                    "track_id": pm.player_id,
                    "team_id": None if pm.team_id == "unknown" else pm.team_id,
                    "bbox_xyxy": [round(float(v), 1) for v in bb]
                    if np.all(np.isfinite(bb))
                    else None,
                    "pitch_xy": [
                        round(float(st_tr.player_xy[fi, s, 0]), 4),
                        round(float(st_tr.player_xy[fi, s, 1]), 4),
                    ],
                    "confidence": round(float(cf), 3) if np.isfinite(cf) else None,
                    "is_detected": True,
                }
            )
        b_entry: dict[str, object] | None = None
        if linked_ball[fi] is not None:
            bc = linked_ball[fi]
            b_entry = {
                "foot_px": [round(bc[0], 1), round(bc[1], 1)],  # type: ignore[index]
                "pitch_xy": [round(bc[5], 4), round(bc[6], 4)],  # type: ignore[index]
                "confidence": round(bc[4], 3),  # type: ignore[index]
                "is_detected": True,
            }
        elif fi in ball_bridge:
            bm = ball_bridge[fi]
            b_entry = {
                "pitch_xy": [round(bm[0], 4), round(bm[1], 4)],
                "confidence": None,
                "is_detected": False,
                "estimate_source": "INTERPOLATED",
            }
        v2_frames.append(
            {
                "frame_id": int(st_tr.frame_ids[fi]),
                "timestamp_s": round(float(ts[fi]), 4),
                "period": int(st_tr.periods[fi]),
                "homography_px_to_pitch": (
                    None
                    if not np.all(np.isfinite(st_ex.homography_matrix[fi]))
                    else st_ex.homography_matrix[fi].tolist()
                ),
                "reproj_error_m": (
                    round(float(st_ex.reproj_error_m[fi]), 4)
                    if np.isfinite(st_ex.reproj_error_m[fi])
                    else None
                ),
                "reproj_error_px": (
                    round(float(st_ex.reproj_error_px[fi]), 3)
                    if np.isfinite(st_ex.reproj_error_px[fi])
                    else None
                ),
                "homography_inliers": int(st_ex.homography_inliers[fi]),
                "camera_present": bool(st_ex.camera_present[fi]),
                "tracks": tracks_f,
                "ball": b_entry,
            }
        )

    v2_payload = {
        "clip_id": "sample_clip_v2",
        "source_video": str(VIDEO_PATH.relative_to(ROOT)),
        "schema_version": CV_SCHEMA_VERSION,
        "fps": float(st_tr.metadata.sampling_rate_hz or 25.0),
        "image_width": 1920,
        "image_height": 1080,
        "pitch_length_m": PITCH_LENGTH_M,
        "pitch_width_m": PITCH_WIDTH_M,
        "dimensions_verified": False,
        "frames": v2_frames,
    }
    OUT_V2_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_V2_JSON.write_text(json.dumps(v2_payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {OUT_V2_JSON.relative_to(ROOT)} ({OUT_V2_JSON.stat().st_size / 1024:.1f} KiB)")

    # 5. Re-load v2 via DEC-008 loader and verify guarded imputation + zero-shot Metrica transfer
    tr_v2_raw, ex_v2 = load_broadcast_cv_clip(OUT_V2_JSON)
    tr_v2 = _with_clip_directions(tr_v2_raw)
    obs_v2 = tr_v2.player_obs_status == ObservationStatus.OBSERVED

    mlp = _train_phase15_mlp()
    cv_raw_v2 = constant_velocity_extrapolation(tr_v2, max_gap_s=1.5)
    cv_guard = filter_imputation_to_internal_gaps(cv_raw_v2, tr_v2)
    tm_raw_v2 = apply_temporal_model_imputation(
        tr_v2, mlp, min_gap_s=1.5, max_gap_s=15.0, base_result=cv_guard.imputation
    )
    tm_guard = filter_imputation_to_internal_gaps(tm_raw_v2.imputation, tr_v2)

    out_slots_v2 = np.concatenate(
        [tr_v2.team_slot_indices("team_white"), tr_v2.team_slot_indices("team_lime")]
    )
    g_src_cv = cv_guard.imputation.player_estimate_source[:, out_slots_v2]
    g_src_tm = tm_guard.imputation.player_estimate_source[:, out_slots_v2]
    # Count strictly trailing dead-ID fills on guarded output (MUST BE 0!)
    trailing_cv = trailing_tm = 0
    for s in out_slots_v2:
        ix = np.flatnonzero(obs_v2[:, s])
        if ix.size > 0 and ix[-1] < n_t - 1:
            trailing_cv += int(
                (
                    cv_guard.imputation.player_estimate_source[ix[-1] + 1 :, s]
                    != EstimateSource.NONE
                ).sum()
            )
            trailing_tm += int(
                (
                    tm_guard.imputation.player_estimate_source[ix[-1] + 1 :, s]
                    != EstimateSource.NONE
                ).sum()
            )
    assert trailing_cv == 0 and trailing_tm == 0

    # Spatial metrics & zero-shot Metrica G1+G2 k=4 stability
    kin_v2 = compute_kinematics(tr_v2)
    shapes_v2 = {
        tid: compute_team_shape(tr_v2, tid, exclude_inferred_gk=False, min_players=3)
        for tid in ("team_white", "team_lime")
    }
    df_m1 = _prepare_metrica(1)
    df_m2 = _prepare_metrica(2)
    train_df = pd.concat([df_m1, df_m2], ignore_index=True)
    idx_1hz = np.arange(0, n_t, STEP_1HZ, dtype=np.intp)
    feat_parts = [
        build_team_state_features(
            tr_v2,
            shapes_v2[tid],
            kin_v2,
            quality_flags=None,
            play_state=None,
            team_id=tid,
            orient_attack_direction=True,
            exclude_implausible_player_speed=False,
            fixed_frame_indices=idx_1hz,
        ).table
        for tid in ("team_white", "team_lime")
    ]
    cv_df_1hz = pd.concat(feat_parts, ignore_index=True)
    zs_v2: dict[str, dict[str, object]] = {}
    for v_name, cols in (("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)):
        ev = evaluate_cross_match(
            train_df, df_m1, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        mat = cv_df_1hz.loc[:, list(cols)].to_numpy(dtype=np.float64)
        valid = np.isfinite(mat).all(axis=1)
        sub = cv_df_1hz.loc[valid].reset_index(drop=True)
        km_l, _gm_l, gm_p = ev.model.predict(sub)
        dm = min_mahalanobis_distances(ev.model, sub)
        zs_v2[v_name] = {
            "n_valid": int(valid.sum()),
            "kmeans_cluster_counts": {str(k): int((km_l == k).sum()) for k in range(K_CLUSTERS)},
            "dm_min_median": float(np.median(dm)),
            "dm_min_p95": float(np.percentile(dm, 95)),
            "entropy_mean": float(np.mean(predictive_entropy(gm_p))),
        }

    # Build before vs after slot counts per team & ball status arrays for fig13
    p16b = json.loads(PHASE16B_AUDIT.read_text(encoding="utf-8"))
    p16c = json.loads(PHASE16C_JSON.read_text(encoding="utf-8"))
    before_team_slots = {t.team_id: len(tr_raw.team_slot_indices(t.team_id)) for t in tr_raw.teams}
    after_team_slots = {t.team_id: len(tr_v2.team_slot_indices(t.team_id)) for t in tr_v2.teams}
    after_flag_counts = {
        fl.name: int(np.sum((ex_v2.homography_flags & np.uint16(fl)) != 0))
        for fl in HomographyQualityFlag
        if fl != HomographyQualityFlag.NONE
    }

    report_payload = {
        "metadata": {
            "experiment": "phase16d_cv_fixes_stitching_guard_ball",
            "environment": platform.platform(),
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
        "stitch_report": {
            "n_slots_before": st_rep.n_slots_before,
            "n_slots_after": st_rep.n_slots_after,
            "n_merges": st_rep.n_merges,
            "n_merges_by_team": st_rep.n_merges_by_team,
            "n_overlapping_pairs_after": st_rep.n_overlapping_pairs_after,
            "team_slots_before": before_team_slots,
            "team_slots_after": after_team_slots,
        },
        "ball_upgrade": {
            "raw_tile_candidates": n_raw_tile_cands,
            "static_fp_removed": n_static_removed,
            "before_observed_frames": int(
                (tr_raw.ball_obs_status == ObservationStatus.OBSERVED).sum()
            ),
            "after_observed_frames": int(
                (tr_v2.ball_obs_status == ObservationStatus.OBSERVED).sum()
            ),
            "after_interpolated_bridge_frames": int(
                (ex_v2.ball_estimate_source == EstimateSource.INTERPOLATED).sum()
            ),
            "before_observed_pct": p16b["ball_observed_pct"],
            "after_observed_pct": float(
                (tr_v2.ball_obs_status == ObservationStatus.OBSERVED).mean() * 100.0
            ),
            "before_ball_unresolved": p16b["homography_flag_counts"]["BALL_UNRESOLVED"],
            "after_ball_unresolved": after_flag_counts["BALL_UNRESOLVED"],
        },
        "dead_id_guard": {
            "before_cv_trailing_dead": p16c["raw_unstitched_imputation_audit"][
                "const_vel_on_trailing_dead_ids"
            ],
            "after_cv_trailing_dead": trailing_cv,
            "after_cv_internal_kept": int((g_src_cv == EstimateSource.EXTRAPOLATED).sum()),
            "before_mlp_trailing_dead": p16c["raw_unstitched_imputation_audit"][
                "mlp_on_trailing_dead_ids"
            ],
            "after_mlp_trailing_dead": trailing_tm,
            "after_mlp_internal_kept": int((g_src_tm == EstimateSource.MODEL_ESTIMATED).sum()),
            "guard_reverted_cv_trailing": cv_guard.n_reverted_trailing,
            "guard_reverted_mlp_trailing": tm_guard.n_reverted_trailing,
        },
        "homography_flags_after": after_flag_counts,
        "spatial_metrics_v2": {
            tid: {
                "width_trimmed_mean_m": float(np.nanmean(shapes_v2[tid].width_trimmed)),
                "length_trimmed_mean_m": float(np.nanmean(shapes_v2[tid].length_trimmed)),
                "spread_mean_m": float(np.nanmean(shapes_v2[tid].spread)),
                "convex_hull_area_mean_m2": float(np.nanmean(shapes_v2[tid].convex_hull_area)),
            }
            for tid in ("team_white", "team_lime")
        },
        "zeroshot_metrica_k4_v2": zs_v2,
        "timelines": {
            "t_s": [round(float(v), 3) for v in ts],
            "ball_obs_before": (tr_raw.ball_obs_status == ObservationStatus.OBSERVED)
            .astype(int)
            .tolist(),
            "ball_obs_after": (tr_v2.ball_obs_status == ObservationStatus.OBSERVED)
            .astype(int)
            .tolist(),
            "ball_interp_after": (ex_v2.ball_estimate_source == EstimateSource.INTERPOLATED)
            .astype(int)
            .tolist(),
            "ball_x_after": [
                round(float(v), 3) if np.isfinite(v) else None for v in tr_v2.ball_xy[:, 0]
            ],
            "ball_x_interp": [
                round(float(v), 3) if np.isfinite(v) else None for v in ex_v2.model_ball_xy[:, 0]
            ],
        },
    }
    OUT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_JSON.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== PHASE 16D BEFORE VS AFTER SUMMARY ===")
    print(
        f"  Track slots: {st_rep.n_slots_before} -> {st_rep.n_slots_after} ({before_team_slots} -> {after_team_slots})"
    )
    print(
        f"  Ball OBSERVED: {report_payload['ball_upgrade']['before_observed_frames']} ({p16b['ball_observed_pct']:.1f}%) -> {report_payload['ball_upgrade']['after_observed_frames']} ({report_payload['ball_upgrade']['after_observed_pct']:.1f}%) + {len(ball_bridge)} sidecar bridges"
    )
    print(
        f"  BALL_UNRESOLVED: {report_payload['ball_upgrade']['before_ball_unresolved']} -> {after_flag_counts['BALL_UNRESOLVED']} / 750"
    )
    print(
        f"  TEAM_UNRESOLVED: {p16b['homography_flag_counts']['TEAM_UNRESOLVED']} -> {after_flag_counts['TEAM_UNRESOLVED']} / 750"
    )
    print(
        f"  Trailing dead-ID fills: CV {report_payload['dead_id_guard']['before_cv_trailing_dead']} -> {trailing_cv} | MLP {report_payload['dead_id_guard']['before_mlp_trailing_dead']} -> {trailing_tm}"
    )
    print(
        f"  Internal fills kept (guarded): CV={report_payload['dead_id_guard']['after_cv_internal_kept']} | MLP={report_payload['dead_id_guard']['after_mlp_internal_kept']}"
    )
    print(
        f"  Zero-shot dM_min med: full={zs_v2['full_raw']['dm_min_median']:.2f}, shape={zs_v2['shape_only']['dm_min_median']:.2f}"
    )
    print(f"\nSaved {OUT_REPORT_JSON.relative_to(ROOT)} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
