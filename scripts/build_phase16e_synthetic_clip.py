"""Build a clearly labeled synthetic camera-cut / replay stress-test video.

Splices 3 tactical wide-angle segments from `data/raw/video/sample_clip.mp4` with
2 synthetic non-tactical / replay segments (zoomed close-up crop and blurred/dark
replay transition block) into `data/derived/cv_clips/sample_clip_2_synthetic.mp4`
(gitignored via `*.mp4`), and writes exact ground-truth cut indices and tactical
frame mask to `data/derived/cv_clips/sample_clip_2_synthetic_gt.json`.

Does NOT modify `data/raw/video/sample_clip.mp4` or any existing clip JSONs.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_VIDEO = ROOT / "data/raw/video/sample_clip.mp4"
OUT_VIDEO = ROOT / "data/derived/cv_clips/sample_clip_2_synthetic.mp4"
OUT_GT = ROOT / "data/derived/cv_clips/sample_clip_2_synthetic_gt.json"


def _make_closeup_replay(bgr: np.ndarray) -> np.ndarray:
    """Create a synthetic tight close-up / warm-graded non-tactical frame."""
    h, w = bgr.shape[:2]
    # Tight 4x center crop (drops wide-angle pitch lines, simulates close-up replay)
    ch, cw = h // 4, w // 4
    y1, x1 = (h - ch) // 2, (w - cw) // 2
    crop = bgr[y1 : y1 + ch, x1 : x1 + cw]
    zoom = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    # Shift tone toward warm/magenta broadcast close-up + mild blur + studio border
    graded = zoom.astype(np.float32)
    graded[..., 0] *= 0.65  # B down
    graded[..., 1] *= 0.55  # G down (non-pitch close-up skin/crowd/kit feel)
    graded[..., 2] = np.clip(graded[..., 2] * 1.30 + 30.0, 0.0, 255.0)  # R up
    out = cv2.GaussianBlur(np.clip(graded, 0, 255).astype(np.uint8), (11, 11), 3.0)
    # Synthetic studio/replay lower-third banner
    cv2.rectangle(out, (0, h - 140), (w, h), (24, 24, 38), thickness=-1)
    cv2.putText(
        out,
        "SYNTHETIC CLOSE-UP / REPLAY TEST SEGMENT",
        (64, h - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.45,
        (240, 240, 240),
        3,
        cv2.LINE_AA,
    )
    return out


def _make_dark_blur_transition(bgr: np.ndarray) -> np.ndarray:
    """Create a synthetic heavily blurred, dark replay/transition block."""
    h, w = bgr.shape[:2]
    blurred = cv2.GaussianBlur(bgr, (51, 51), 18.0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    tinted = np.stack(
        [
            np.clip(gray * 0.42 + 28, 0, 255),
            np.clip(gray * 0.28 + 14, 0, 255),
            np.clip(gray * 0.24 + 12, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    cv2.putText(
        tinted,
        "SYNTHETIC DARK / BLURRED REPLAY BLOCK",
        (w // 2 - 470, h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.45,
        (225, 225, 235),
        3,
        cv2.LINE_AA,
    )
    return tinted


def main() -> None:
    if not SRC_VIDEO.exists():
        raise SystemExit(f"Missing source clip: {SRC_VIDEO}")

    cap = cv2.VideoCapture(str(SRC_VIDEO))
    assert cap.isOpened(), f"Failed to open {SRC_VIDEO}"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    src_frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        src_frames.append(frame)
    cap.release()
    assert len(src_frames) >= 725, f"Expected >=725 frames, got {len(src_frames)}"

    segments = [
        ("tactical_0", 0, 150, True, "identity"),
        ("nontactical_closeup_1", 200, 275, False, "closeup"),
        ("tactical_2", 300, 450, True, "identity"),
        ("nontactical_dark_blur_3", 450, 525, False, "dark_blur"),
        ("tactical_4", 575, 725, True, "identity"),
    ]

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO), fourcc, fps, (w, h))
    assert writer.isOpened(), f"Failed to open writer for {OUT_VIDEO}"

    gt_shots = []
    gt_cut_indices: list[int] = []
    gt_tactical_mask: list[int] = []
    gt_shot_ids: list[int] = []
    cursor = 0

    for shot_id, (name, s_idx, e_idx, is_tac, mode) in enumerate(segments):
        if shot_id > 0:
            gt_cut_indices.append(cursor)
        seg_len = e_idx - s_idx
        for src_i in range(s_idx, e_idx):
            frame = src_frames[src_i]
            if mode == "closeup":
                frame = _make_closeup_replay(frame)
            elif mode == "dark_blur":
                frame = _make_dark_blur_transition(frame)
            writer.write(frame)
            gt_tactical_mask.append(1 if is_tac else 0)
            gt_shot_ids.append(shot_id)
        gt_shots.append(
            {
                "shot_id": shot_id,
                "name": name,
                "src_frame_start": s_idx,
                "src_frame_end_excl": e_idx,
                "out_frame_start": cursor,
                "out_frame_end_excl": cursor + seg_len,
                "n_frames": seg_len,
                "duration_s": round(seg_len / fps, 3),
                "is_tactical": is_tac,
                "transform": mode,
            }
        )
        cursor += seg_len

    writer.release()

    gt_payload = {
        "synthetic": True,
        "label": "SYNTHETIC_CUT_REPLAY_STRESS_TEST",
        "source_video": str(SRC_VIDEO.relative_to(ROOT)),
        "output_video": str(OUT_VIDEO.relative_to(ROOT)),
        "fps": fps,
        "image_width": w,
        "image_height": h,
        "total_frames": cursor,
        "duration_s": round(cursor / fps, 3),
        "n_shots": len(segments),
        "gt_cut_indices": gt_cut_indices,
        "gt_tactical_frames": int(sum(gt_tactical_mask)),
        "gt_nontactical_frames": int(cursor - sum(gt_tactical_mask)),
        "shots": gt_shots,
        "gt_shot_ids": gt_shot_ids,
        "gt_tactical_mask": gt_tactical_mask,
    }
    OUT_GT.write_text(json.dumps(gt_payload, indent=2) + "\n", encoding="utf-8")
    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(
        f"Built {OUT_VIDEO.relative_to(ROOT)} ({size_mb:.2f} MiB, {cursor} fr, "
        f"{cursor / fps:.1f} s) | cuts={gt_cut_indices} | "
        f"tactical={sum(gt_tactical_mask)} | non-tactical={cursor - sum(gt_tactical_mask)}"
    )
    print(f"Saved GT metadata: {OUT_GT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
