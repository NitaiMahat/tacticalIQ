"""Generate Sprint 3 real Game 1 figures, 10 s animation, and runtime/memory benchmarks."""

from __future__ import annotations

import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tactiq import FrameFlag, ObservationStatus, transform_tracking_coordinates
from tactiq.loading import load_metrica_match
from tactiq.visualization import animate_interval, plot_frame

ROOT = Path(__file__).resolve().parents[1]
GAME_1_DIR = ROOT / "data/raw/metrica/game_1"
FIG_DIR = ROOT / "reports/figures"


def find_open_play_window(data, length_frames: int = 250) -> tuple[int, int]:
    """Select an actual continuous open-play interval with visible ball and 11v11 counts."""
    ball_obs = data.ball_obs_status == ObservationStatus.OBSERVED
    normal_counts = (data.frame_flags & FrameFlag.TEAM_COUNT_GT_11) == 0
    normal_counts &= (data.frame_flags & FrameFlag.TEAM_COUNT_LT_11) == 0
    same_period_ok = np.ones(data.n_frames, dtype=bool)
    ok = ball_obs & normal_counts & same_period_ok

    # Find first continuous valid window >= length_frames + 100 buffer starting after 5 min (f=7500)
    start_search = min(7500, data.n_frames // 4)
    padded = np.concatenate(([False], ok[start_search:], [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1) + start_search
    ends = np.flatnonzero(diff == -1) - 1 + start_search
    candidates = [
        (int(s), int(e))
        for s, e in zip(starts, ends, strict=True)
        if (e - s + 1) >= length_frames + 150
        and data.periods[s] == data.periods[s + length_frames - 1]
    ]
    if not candidates:
        raise RuntimeError("No continuous open-play window found")
    # Pick one where ball actually travels a healthy distance during the 10 s window
    best_pair = None
    best_travel = -1.0
    for s, e in candidates[:20]:
        w_start = s + 50
        w_end = w_start + length_frames - 1
        b = data.ball_xy[w_start : w_end + 1]
        travel = float(np.sum(np.hypot(np.diff(b[:, 0]), np.diff(b[:, 1]))))
        if travel > best_travel and data.periods[w_start] == data.periods[w_end]:
            best_travel = travel
            best_pair = (w_start, w_end)
    assert best_pair is not None
    return int(data.frame_ids[best_pair[0]]), int(data.frame_ids[best_pair[1]])


def main() -> None:
    print(f"Environment: {platform.platform()}, NumPy {np.__version__}")

    # 1. Load Game 1 benchmark
    t0 = time.perf_counter()
    match = load_metrica_match(GAME_1_DIR, match_id="metrica_game_1", verify_checksums=True)
    load_s = time.perf_counter() - t0
    mem = match.memory_breakdown()
    print(f"Load time (with SHA-256 verify): {load_s:.3f} s")
    print(
        f"Shape: {match.player_xy.shape}, dtype={match.player_xy.dtype}, ts_dtype={match.timestamps_s.dtype}"
    )
    print(
        f"Memory: arrays={mem['arrays_total'] / (1024**2):.2f} MiB, "
        f"events={mem['events_df'] / (1024**2):.3f} MiB, "
        f"total={mem['total'] / (1024**2):.2f} MiB"
    )

    # 2. Frame retrieval benchmark (10,000 random lookups)
    rng = np.random.default_rng(0)
    sample_ids = rng.choice(match.frame_ids, size=10_000, replace=False)
    t0 = time.perf_counter()
    for fid in sample_ids:
        _ = match.get_frame_by_id(int(fid))
    retrieval_s = time.perf_counter() - t0
    print(
        f"Frame retrieval (10,000 by ID): {retrieval_s:.4f} s ({retrieval_s / 10_000 * 1e6:.2f} us/frame)"
    )

    # 3. Coordinate transformation benchmark (full match -> metric_center)
    t0 = time.perf_counter()
    _ = transform_tracking_coordinates(match, "metric_center")
    transform_s = time.perf_counter() - t0
    print(f"Full-match transform (normalized_top_left -> metric_center, f32): {transform_s:.4f} s")

    # 4. Select open-play 10 s window (250 frames at 25 Hz)
    clip_start, clip_end = find_open_play_window(match, length_frames=251)
    recon_frame_id = clip_start + 125
    print(
        f"Selected 10 s open-play clip: frames {clip_start}–{clip_end}; hero frame={recon_frame_id}"
    )

    # Hero reconstruction figure
    hero_path = FIG_DIR / "game_1_first_reconstruction.png"
    fig, _ = plot_frame(
        match,
        frame_id=recon_frame_id,
        title="Game 1 Open-Play Reconstruction (11v11, Ball Observed)",
        save_path=hero_path,
        dpi=160,
    )
    plt.close(fig)
    print(f"Saved {hero_path.relative_to(ROOT)}")

    # Diagnostic 1: missing ball frame
    miss_idx = int(np.flatnonzero(match.ball_obs_status == ObservationStatus.MISSING)[500])
    miss_fid = int(match.frame_ids[miss_idx])
    p_miss = FIG_DIR / "game_1_diag_missing_ball.png"
    fig, _ = plot_frame(
        match,
        frame_id=miss_fid,
        title="Diagnostic: Missing Ball Observation (No Position Invented)",
        save_path=p_miss,
        dpi=160,
    )
    plt.close(fig)
    print(f"Saved {p_miss.relative_to(ROOT)} (frame_id={miss_fid})")

    # Diagnostic 2: substitution overlap frame (first detected overlap)
    ov_fid = match.inferred_substitutions[0].boundary_frame_id
    p_ov = FIG_DIR / "game_1_diag_sub_overlap.png"
    fig, _ = plot_frame(
        match,
        frame_id=ov_fid,
        title=f"Diagnostic: 12-Player Overlap ({match.inferred_substitutions[0].out_player_id} & {match.inferred_substitutions[0].in_player_id} Co-located)",
        save_path=p_ov,
        dpi=160,
    )
    plt.close(fig)
    print(f"Saved {p_ov.relative_to(ROOT)} (frame_id={ov_fid})")

    # Diagnostic 3: out-of-bounds player frame (exact y=-0.05 or y=1.05 clamp example)
    py = match.player_xy[..., 1]
    pfin = np.isfinite(py)
    clamp_frames = np.flatnonzero(
        (pfin & (np.isclose(py, -0.05, atol=1e-5) | np.isclose(py, 1.05, atol=1e-5))).any(axis=1)
    )
    oob_idx = (
        int(clamp_frames[0])
        if clamp_frames.size > 0
        else int(np.flatnonzero(match.frame_flags & FrameFlag.OOB_PLAYER)[0])
    )
    oob_fid = int(match.frame_ids[oob_idx])
    p_oob = FIG_DIR / "game_1_diag_oob_player.png"
    fig, _ = plot_frame(
        match,
        frame_id=oob_fid,
        title="Diagnostic: Out-of-Bounds Player Preserved (Not Clipped)",
        save_path=p_oob,
        dpi=160,
    )
    plt.close(fig)
    print(f"Saved {p_oob.relative_to(ROOT)} (frame_id={oob_fid})")

    # 5. Generate 10-second GIF animation (PillowWriter, no ffmpeg needed)
    gif_path = FIG_DIR / "game_1_clip_10s.gif"
    t0 = time.perf_counter()
    animate_interval(
        match,
        clip_start,
        clip_end,
        output_path=gif_path,
        playback_speed=1.0,
        target_fps=12.5,
        show_labels=True,
        show_trails=True,
        trail_duration_s=2.0,
        show_ball=True,
        dpi=95,
    )
    anim_s = time.perf_counter() - t0
    print(
        f"Saved {gif_path.relative_to(ROOT)} ({gif_path.stat().st_size / (1024**2):.2f} MiB) in {anim_s:.2f} s"
    )


if __name__ == "__main__":
    main()
