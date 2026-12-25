"""TactIQ Interactive Product Demo Web App (Streamlit 1.69+).

Supports two modes without modifying `data/raw/` or existing Phase 2–16E outputs:
  1. Instant Precomputed Demo (30 s Bundesliga `sample_clip_v2.json`).
  2. Upload & Analyze Your Video (`.mp4`) via `demo/pipeline_runner.py`, keeping all
     uploaded videos and generated outputs inside `data/derived/demo_runs/`.

Launch locally:
    .venv/bin/streamlit run demo/app.py
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from mplsoccer import Pitch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.pipeline_runner import (
    annotate_video_frame,
    detect_compute_device,
    has_soccana_weights,
    render_annotated_preview,
    run_tactiq_demo_pipeline,
)

DEMO_RUNS_DIR = ROOT / "data/derived/demo_runs"
PRECOMPUTED_CLIP_JSON = ROOT / "data/derived/cv_clips/sample_clip_v2.json"
PRECOMPUTED_VIDEO = ROOT / "data/raw/video/sample_clip.mp4"
PRECOMPUTED_PREVIEW_MP4 = DEMO_RUNS_DIR / "precomputed_bundesliga/annotated_preview.mp4"
AUDIT_16B_JSON = ROOT / "reports/phase16b_cv_audit.json"
DOWN_16C_JSON = ROOT / "reports/phase16c_cv_downstream.json"
AUDIT_16D_JSON = ROOT / "reports/phase16d_cv_audit.json"
DOWN_16D_JSON = ROOT / "reports/phase16d_cv_downstream.json"

MODE_PRECOMPUTED = "Instant precomputed demo (30 s Bundesliga)"
MODE_UPLOAD = "Upload & analyze your video (.mp4)"

# Okabe-Ito colorblind-safe accents
COLOR_BLUE = "#0072B2"
COLOR_GREEN = "#009E73"
COLOR_ORANGE = "#E69F00"
COLOR_VERMILION = "#D55E00"
COLOR_NAVY = "#0F2942"


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _build_precomputed_summary(
    clip_data: dict[str, Any],
    audit_16d: dict[str, Any] | None,
    down_16d: dict[str, Any] | None,
) -> dict[str, Any]:
    frames = clip_data.get("frames", [])
    t_s = [float(f.get("timestamp_s", 0.0)) for f in frames]
    reproj = [
        None if f.get("reproj_error_m") is None else float(f["reproj_error_m"]) for f in frames
    ]
    n_obs = [len(f.get("tracks", [])) for f in frames]
    ball_obs = [
        1 if (f.get("ball") is not None and bool(f["ball"].get("is_detected", False))) else 0
        for f in frames
    ]
    no_h = [
        0
        if (f.get("homography_px_to_pitch") is not None and bool(f.get("camera_present", False)))
        else 1
        for f in frames
    ]
    spatial = down_16d.get("spatial_metrics_v2", {}) if down_16d else {}
    return {
        "metadata": {
            "device": detect_compute_device(),
            "n_frames_processed": len(frames),
            "fps": float(clip_data.get("fps", 25.0)),
            "source_label": "sample_clip_v2.json (Phase 16D precomputed)",
        },
        "shots": {
            "n_shots": 1,
            "cut_indices": [],
            "n_tactical_frames": len(frames),
            "n_rejected_frames": 0,
            "reanchor_frames": [0] if frames else [],
        },
        "stitch_report": down_16d.get("stitch_report", {}) if down_16d else {},
        "dead_id_guard": down_16d.get("dead_id_guard", {}) if down_16d else {},
        "audit": audit_16d or {},
        "spatial_summary": spatial,
        "timelines": {
            "t_s": t_s,
            "shot_ids": [0] * len(frames),
            "tactical": [1 - v for v in no_h],
            "reproj_error_m": reproj,
            "ball_obs": ball_obs,
            "n_players_obs": n_obs,
            "no_homography": no_h,
        },
    }


def _read_annotated_frame_rgb(
    video_path: Path,
    frame_idx: int,
    frame_entry: dict[str, Any],
    *,
    shot_id: int | None,
    team_colors_hex: dict[str, str] | None = None,
    show_unknown: bool,
    show_labels: bool,
) -> np.ndarray | None:
    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok:
            return None
        ann = annotate_video_frame(
            bgr,
            frame_entry,
            shot_id=shot_id,
            team_colors_hex=team_colors_hex,
            show_unknown=show_unknown,
            show_labels=show_labels,
        )
        return cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _draw_pitch_plot(
    frame: dict[str, Any],
    pitch_length_m: float,
    pitch_width_m: float,
    *,
    team_colors_hex: dict[str, str] | None = None,
    show_unknown: bool,
    show_labels: bool,
    show_interp_ball: bool,
) -> plt.Figure:
    half_l = pitch_length_m / 2.0
    half_w = pitch_width_m / 2.0
    pitch = Pitch(
        pitch_type="custom",
        pitch_length=pitch_length_m,
        pitch_width=pitch_width_m,
        pitch_color="#2a6b3d",
        line_color="#f1f5f2",
        linewidth=1.3,
        stripe=True,
        stripe_color="#266137",
    )
    fig, ax = pitch.draw(figsize=(7.6, 5.0))
    fig.patch.set_facecolor("#ffffff")

    colors = team_colors_hex or {}
    default_styles = {
        "team_white": ("#ffffff", COLOR_NAVY, "team_white (OBSERVED)", 125),
        "team_lime": (COLOR_GREEN, "#0f3d2e", "team_lime (OBSERVED)", 125),
        "team_a": (colors.get("team_a", COLOR_BLUE), COLOR_NAVY, "team_a (OBSERVED)", 125),
        "team_b": (colors.get("team_b", COLOR_VERMILION), "#111827", "team_b (OBSERVED)", 125),
        "unknown": ("#94a3b8", "#1e293b", "unknown / ref / GK", 88),
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for trk in frame.get("tracks", []):
        xy = trk.get("pitch_xy")
        if xy is None or len(xy) != 2:
            continue
        tid = trk.get("team_id") or "unknown"
        grouped.setdefault(tid, []).append(trk)

    ordered_teams = [k for k in ("team_white", "team_lime", "team_a", "team_b") if k in grouped]
    if "unknown" in grouped:
        ordered_teams.append("unknown")

    for tid in ordered_teams:
        if tid == "unknown" and not show_unknown:
            continue
        pts = grouped.get(tid, [])
        if not pts:
            continue
        xs = np.array([float(p["pitch_xy"][0]) + half_l for p in pts])
        ys = np.array([float(p["pitch_xy"][1]) + half_w for p in pts])
        fc, ec, lbl, size = default_styles.get(
            tid, (COLOR_BLUE, COLOR_NAVY, f"{tid} (OBSERVED)", 120)
        )
        ax.scatter(xs, ys, s=size, c=fc, edgecolors=ec, linewidths=1.4, zorder=4, label=lbl)
        if show_labels:
            for p, px, py in zip(pts, xs, ys, strict=True):
                short = str(p.get("track_id", "")).replace("st_", "")
                ax.text(
                    px,
                    py + 1.4,
                    short,
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#f8fafc",
                    fontweight="bold",
                    zorder=5,
                )

    ball = frame.get("ball")
    if ball is not None and ball.get("pitch_xy") is not None:
        bx = float(ball["pitch_xy"][0]) + half_l
        by = float(ball["pitch_xy"][1]) + half_w
        if bool(ball.get("is_detected", False)):
            ax.scatter(
                [bx],
                [by],
                s=105,
                c=COLOR_ORANGE,
                edgecolors="#111111",
                linewidths=1.4,
                zorder=6,
                label="Ball (OBSERVED)",
            )
        elif show_interp_ball:
            ax.scatter(
                [bx],
                [by],
                s=100,
                marker="D",
                facecolors="none",
                edgecolors=COLOR_ORANGE,
                linewidths=2.0,
                zorder=6,
                label="Ball (sidecar INTERPOLATED)",
            )

    fid = int(frame.get("frame_id", 0))
    ts = float(frame.get("timestamp_s", 0.0))
    ax.set_title(
        f"2D pitch ({pitch_length_m:.0f}×{pitch_width_m:.0f} m assumed)  |  Frame {fid} ({ts:.2f} s)",
        fontsize=9.8,
        fontweight="bold",
        color=COLOR_NAVY,
        pad=8,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )
    fig.tight_layout()
    return fig


def _render_tab_video_and_pitch(
    clip_data: dict[str, Any],
    summary: dict[str, Any],
    source_video: Path | None,
    preview_mp4: Path | None,
) -> None:
    frames = clip_data.get("frames", [])
    if not frames:
        st.warning("No frames found in this clip dataset.")
        return

    c_sl, c_t1, c_t2, c_t3 = st.columns([3.0, 1.0, 0.9, 1.0], vertical_alignment="bottom")
    frame_idx = c_sl.slider(
        "Frame scrubber",
        min_value=0,
        max_value=len(frames) - 1,
        value=0,
        step=1,
        key="scrubber_frame_idx",
    )
    show_unknown = c_t1.toggle("Unknown/ref", value=True, key="tog_unknown")
    show_labels = c_t2.toggle("Track IDs", value=True, key="tog_labels")
    show_interp_ball = c_t3.toggle("Sidecar ball", value=True, key="tog_interp_ball")

    frame = frames[frame_idx]
    shot_ids = summary.get("timelines", {}).get("shot_ids", [])
    shot_id = int(shot_ids[frame_idx]) if frame_idx < len(shot_ids) else None

    # Live DEC-008 provenance badge strip
    tracks = frame.get("tracks", [])
    team_colors_hex = clip_data.get("team_colors_hex")
    t_counts: dict[str, int] = {}
    for t in tracks:
        tid = t.get("team_id") or "unknown"
        t_counts[tid] = t_counts.get(tid, 0) + 1
    n_u = t_counts.pop("unknown", 0)
    count_summary = " / ".join(
        f"{v}{k.replace('team_', '')[:1].upper()}" for k, v in sorted(t_counts.items())
    )
    count_badge = f"{count_summary} / {n_u}U" if count_summary else f"{n_u}U"
    h_valid = frame.get("homography_px_to_pitch") is not None and bool(
        frame.get("camera_present", False)
    )
    ball = frame.get("ball")
    rep_m = frame.get("reproj_error_m")

    with st.container(horizontal=True):
        if h_valid:
            st.badge("OBSERVED (H_t valid)", icon=":material/check_circle:", color="green")
        else:
            st.badge("NO_HOMOGRAPHY", icon=":material/warning:", color="red")
        if ball is not None and ball.get("pitch_xy") is not None:
            if bool(ball.get("is_detected", False)):
                st.badge("Ball: OBSERVED", icon=":material/sports_soccer:", color="orange")
            else:
                st.badge("Ball: INTERPOLATED", icon=":material/timeline:", color="yellow")
        else:
            st.badge("BALL_UNRESOLVED", icon=":material/help:", color="red")
        if n_u > 0:
            st.badge(f"TEAM_UNRESOLVED ({n_u})", icon=":material/group:", color="gray")
        st.badge(count_badge, color="blue")
        if shot_id is not None:
            st.badge(f"Shot {shot_id}", color="primary")
        if rep_m is not None:
            st.badge(f"Residual: {rep_m:.4f} m", color="gray")

    left, right = st.columns([1.08, 1.0], gap="medium")
    with left:
        st.markdown("##### Synced annotated broadcast frame")
        rgb = (
            _read_annotated_frame_rgb(
                source_video,
                frame_idx,
                frame,
                shot_id=shot_id,
                team_colors_hex=team_colors_hex,
                show_unknown=show_unknown,
                show_labels=show_labels,
            )
            if source_video is not None
            else None
        )
        if rgb is not None:
            st.image(
                rgb,
                alt=f"Annotated broadcast video frame {frame_idx} with team boxes and pitch overlay",
                width="stretch",
            )
        else:
            st.info(
                "Source video file is unavailable locally for frame seeking. "
                "The 2D pitch plot on the right remains fully interactive.",
                title="Frame preview unavailable",
            )

    with right:
        st.markdown("##### Synced 2D pitch map (`metric_center`)")
        fig = _draw_pitch_plot(
            frame,
            float(clip_data.get("pitch_length_m", 105.0)),
            float(clip_data.get("pitch_width_m", 68.0)),
            team_colors_hex=team_colors_hex,
            show_unknown=show_unknown,
            show_labels=show_labels,
            show_interp_ball=show_interp_ball,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # Full browser-playable H.264 annotated MP4 player
    video_exp = st.expander("Full annotated H.264 video player", icon=":material/videocam:")
    with video_exp:
        if preview_mp4 is not None and preview_mp4.exists():
            st.video(str(preview_mp4))
            st.caption(f"Browser-playable H.264 preview (`{preview_mp4.name}`).")
        elif source_video is not None and source_video.exists():
            st.caption(
                "Generate the browser-playable H.264 preview for the precomputed 30 s clip once "
                "(saved under `data/derived/demo_runs/precomputed_bundesliga/`)."
            )
            if st.button(
                "Render annotated H.264 preview",
                icon=":material/movie:",
                width="content",
            ):
                prog = st.progress(0.0, text="Encoding H.264 preview…")
                render_annotated_preview(
                    source_video,
                    clip_data,
                    PRECOMPUTED_PREVIEW_MP4,
                    shot_ids=shot_ids if shot_ids else None,
                    progress_callback=lambda f, m: prog.progress(f, text=m),
                )
                prog.empty()
                st.rerun()
        else:
            st.info("No local `.mp4` source available to render video preview.")


def _render_tab_audit(
    summary: dict[str, Any],
    *,
    is_precomputed: bool,
) -> None:
    audit = summary.get("audit", {})
    shots = summary.get("shots", {})
    stitch = summary.get("stitch_report", {})
    guard = summary.get("dead_id_guard", {})
    flags = audit.get("homography_flag_counts", {})
    tl = summary.get("timelines", {})

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Active track slots", f"{audit.get('n_track_slots', stitch.get('n_slots_after', '—'))}"
    )
    b_pct = audit.get("ball_observed_pct")
    k2.metric("Ball OBSERVED", f"{b_pct:.1f}%" if b_pct is not None else "—")
    k3.metric("NO_HOMOGRAPHY fr", f"{flags.get('NO_HOMOGRAPHY', 0)}")
    k4.metric("Detected cuts", f"{len(shots.get('cut_indices', []))}")
    rep_med = audit.get("reproj_error_m_median")
    k5.metric(
        "Med. PyrLK residual",
        f"{rep_med:.4f} m" if rep_med is not None else "n/a",
        help="Frame-to-frame pitch-plane PyrLK median residual (not cumulative drift).",
    )

    if tl.get("t_s"):
        tl_df = pd.DataFrame(
            {
                "t_s": tl["t_s"],
                "reproj_error_m": [
                    np.nan if v is None else float(v) for v in tl.get("reproj_error_m", [])
                ],
                "Observed players": tl.get("n_players_obs", []),
                "Tactical (1=yes)": tl.get("tactical", []),
                "NO_HOMOGRAPHY (1=yes)": tl.get("no_homography", []),
            }
        ).set_index("t_s")

        c_l, c_r = st.columns(2)
        with c_l:
            st.caption("Homography residual (`reproj_error_m`) over time")
            st.line_chart(
                tl_df[["reproj_error_m"]],
                color=COLOR_BLUE,
                height=220,
                alt="Per-frame PyrLK homography residual in meters over clip time",
            )
        with c_r:
            st.caption("Observed player track count over time")
            st.line_chart(
                tl_df[["Observed players"]],
                color=COLOR_GREEN,
                height=220,
                alt="Observed player count per frame over clip time",
            )

        st.caption("Shot / tactical view mask vs. `NO_HOMOGRAPHY` frames")
        st.area_chart(
            tl_df[["Tactical (1=yes)", "NO_HOMOGRAPHY (1=yes)"]],
            color=[COLOR_GREEN, COLOR_VERMILION],
            height=190,
            alt="Tactical view versus NO_HOMOGRAPHY flag timeline",
        )

    c_flag, c_stitch = st.columns(2)
    with c_flag:
        st.markdown("##### `HomographyQualityFlag` counts")
        flag_rows = [{"Flag": k, "Frames": v} for k, v in flags.items()]
        st.dataframe(
            pd.DataFrame(flag_rows),
            hide_index=True,
            width="stretch",
            alt="Per-flag frame counts from DEC-008 broadcast CV quality audit",
        )
    with c_stitch:
        st.markdown("##### Tracklet stitching & dead-ID guard")
        rows = [
            (
                "Slots before → after",
                f"{stitch.get('n_slots_before', '—')} → {stitch.get('n_slots_after', '—')}",
            ),
            ("Hungarian merges", f"{stitch.get('n_merges', '—')}"),
            ("Overlaps after stitching", f"{stitch.get('n_overlapping_pairs_after', '—')}"),
            (
                "Dead-ID trailing fills reverted (CV)",
                f"{guard.get('guard_reverted_cv_trailing', guard.get('cv_trailing_reverted', '—'))}",
            ),
            (
                "Internal fills kept (CV)",
                f"{guard.get('after_cv_internal_kept', guard.get('cv_internal_kept', '—'))}",
            ),
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Check", "Result"]),
            hide_index=True,
            width="stretch",
            alt="Offline tracklet stitching and dead-ID boundary guard summary",
        )

    if is_precomputed:
        audit_16b = _load_json_cached(str(AUDIT_16B_JSON))
        down_16c = _load_json_cached(str(DOWN_16C_JSON))
        if audit_16b and down_16c:
            st.markdown("##### Precomputed Phase 16B/C → 16D remediation snapshot")
            raw_imp = down_16c["raw_unstitched_imputation_audit"]
            snap = pd.DataFrame(
                [
                    (
                        "Track slots",
                        f"{audit_16b['n_track_slots']}",
                        f"{audit.get('n_track_slots', 55)}",
                    ),
                    (
                        "Trailing dead-ID fills (CV / MLP)",
                        (
                            f"{raw_imp['const_vel_on_trailing_dead_ids']:,} / "
                            f"{raw_imp['mlp_on_trailing_dead_ids']:,}"
                        ),
                        (
                            f"{guard.get('after_cv_trailing_dead', 0)} / "
                            f"{guard.get('after_mlp_trailing_dead', 0)}"
                        ),
                    ),
                    (
                        "Ball OBSERVED %",
                        f"{audit_16b['ball_observed_pct']:.1f}%",
                        f"{audit.get('ball_observed_pct', 64.9):.1f}%",
                    ),
                    (
                        "BALL_UNRESOLVED frames",
                        f"{audit_16b['homography_flag_counts']['BALL_UNRESOLVED']}",
                        f"{flags.get('BALL_UNRESOLVED', 263)}",
                    ),
                ],
                columns=["Metric", "Raw ByteTrack (16B/C)", "Remediated (16D v2)"],
            )
            st.dataframe(
                snap,
                hide_index=True,
                width="stretch",
                alt="Before versus after comparison from Phase 16B/C to Phase 16D",
            )


def _render_tab_spatial_and_export(
    clip_data: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    st.markdown("##### Per-team spatial metrics (valid tactical frames, `metric_center`)")
    spatial = summary.get("spatial_summary", {})
    if not spatial:
        st.info("No valid team shape frames available for this clip.")
    else:
        cols = st.columns(len(spatial))
        for col, (team_id, metrics) in zip(cols, spatial.items(), strict=True):
            with col, st.container(border=True):
                st.markdown(f"**`{team_id}`**")
                w_m = metrics.get("width_trimmed_mean_m")
                l_m = metrics.get("length_trimmed_mean_m")
                s_m = metrics.get("spread_mean_m")
                h_m = metrics.get("convex_hull_area_mean_m2")
                r1, r2 = st.columns(2)
                r1.metric("Width (p5–p95)", f"{w_m:.2f} m" if w_m is not None else "n/a")
                r2.metric("Length (p5–p95)", f"{l_m:.2f} m" if l_m is not None else "n/a")
                r3, r4 = st.columns(2)
                r3.metric("Spread", f"{s_m:.2f} m" if s_m is not None else "n/a")
                r4.metric("Convex hull", f"{h_m:.0f} m²" if h_m is not None else "n/a")
                if "n_valid_frames" in metrics:
                    st.caption(f"Computed over `{metrics['n_valid_frames']}` valid frames.")

    st.caption(
        "All spatial coordinates assume a `105 × 68 m` pitch (`dimensions_verified=False`) "
        "unless verified camera calibration metadata is supplied."
    )

    st.markdown("##### Export `DEC-008` provenance data")
    clip_id = clip_data.get("clip_id", "tactiq_clip")
    clip_bytes = json.dumps(clip_data, separators=(",", ":")).encode("utf-8")
    summary_bytes = json.dumps(summary, indent=2).encode("utf-8")
    with st.container(horizontal=True):
        st.download_button(
            label="Download TrackingData + BroadcastCVExtras JSON",
            data=clip_bytes,
            file_name=f"{clip_id}_dec008.json",
            mime="application/json",
            icon=":material/download:",
            type="primary",
            width="content",
        )
        st.download_button(
            label="Download audit summary JSON",
            data=summary_bytes,
            file_name=f"{clip_id}_audit_summary.json",
            mime="application/json",
            icon=":material/description:",
            width="content",
        )


def main() -> None:
    st.set_page_config(
        page_title="TactIQ — Interactive Broadcast CV Demo",
        page_icon=":material/sports_soccer:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    device = detect_compute_device()
    if "upload_result" not in st.session_state:
        st.session_state["upload_result"] = None
    if "upload_source_video" not in st.session_state:
        st.session_state["upload_source_video"] = None

    with st.sidebar:
        st.title("TactIQ demo")
        st.caption("Uncertainty-aware football tactical intelligence (`DEC-008`).")
        st.badge(
            f"Hardware: {device.upper()}",
            icon=":material/memory:",
            color="green" if device in ("mps", "cuda") else "gray",
        )
        if has_soccana_weights():
            st.badge("Pitch calibrator: Soccana 29-KP", icon=":material/grid_on:", color="blue")
        else:
            st.badge("Pitch calibrator: weights missing", icon=":material/warning:", color="red")
        st.divider()

        mode = st.radio(
            "Demo mode",
            options=[MODE_PRECOMPUTED, MODE_UPLOAD],
            index=0,
            key="demo_mode",
        )

        if mode == MODE_UPLOAD:
            st.markdown("##### Live pipeline settings")
            uploaded = st.file_uploader(
                "Upload broadcast clip (.mp4)",
                type=["mp4"],
                accept_multiple_files=False,
                help="Stored only under untracked `data/derived/demo_runs/`.",
            )
            max_seconds = st.slider(
                "Clip duration cap (seconds)",
                min_value=5,
                max_value=30,
                value=15,
                step=1,
            )
            use_tiled_ball = st.toggle("2×2 tiled ball detection", value=True)
            use_cut_detection = st.toggle("Shot-boundary / replay detection", value=True)
            run_clicked = st.button(
                "Run TactIQ pipeline",
                icon=":material/play_arrow:",
                type="primary",
                disabled=uploaded is None,
                width="stretch",
            )
            if run_clicked and uploaded is not None:
                run_id = uuid.uuid4().hex[:8]
                run_dir = DEMO_RUNS_DIR / f"upload_{run_id}"
                run_dir.mkdir(parents=True, exist_ok=True)
                input_mp4 = run_dir / "input.mp4"
                input_mp4.write_bytes(uploaded.getvalue())
                prog = st.progress(0.0, text="Starting TactIQ pipeline…")
                try:
                    result = run_tactiq_demo_pipeline(
                        input_mp4,
                        run_dir,
                        max_seconds=max_seconds,
                        use_tiled_ball=use_tiled_ball,
                        use_cut_detection=use_cut_detection,
                        progress_callback=lambda f, m: prog.progress(f, text=m),
                    )
                    prog.empty()
                    st.session_state["upload_result"] = result
                    st.session_state["upload_source_video"] = str(input_mp4)
                    st.success("Pipeline finished cleanly!", title="Ready to explore")
                except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
                    prog.empty()
                    st.error(str(exc), title="Pipeline error")

        st.divider()
        st.markdown("**DEC-008 provenance legend**")
        st.badge("OBSERVED (EstimateSource.NONE)", color="green")
        st.badge("INTERPOLATED (sidecar)", color="yellow")
        st.badge("NO_HOMOGRAPHY / UNRESOLVED", color="red")
        st.caption(
            "All live uploads and outputs stay inside `data/derived/demo_runs/`. "
            "`data/raw/` is never modified."
        )

    st.title("TactIQ — Interactive Broadcast CV Demo")
    st.caption(
        "Explore synced annotated video, 2D `metric_center` tactical pitch reconstruction, "
        "and `DEC-008` provenance audits."
    )

    if mode == MODE_PRECOMPUTED:
        clip_data = _load_json_cached(str(PRECOMPUTED_CLIP_JSON))
        if clip_data is None:
            st.error(
                "Missing `data/derived/cv_clips/sample_clip_v2.json`. Run Phase 16D or switch "
                "to Upload mode in the sidebar.",
                title="Precomputed clip not found",
            )
            return
        audit_16d = _load_json_cached(str(AUDIT_16D_JSON))
        down_16d = _load_json_cached(str(DOWN_16D_JSON))
        summary = _build_precomputed_summary(clip_data, audit_16d, down_16d)
        source_video = PRECOMPUTED_VIDEO if PRECOMPUTED_VIDEO.exists() else None
        preview_mp4 = PRECOMPUTED_PREVIEW_MP4 if PRECOMPUTED_PREVIEW_MP4.exists() else None
        is_precomputed = True
    else:
        result = st.session_state.get("upload_result")
        if result is None:
            st.info(
                "Upload a broadcast `.mp4` clip in the sidebar, choose your duration cap and "
                "detector toggles, then click **Run TactIQ pipeline**.",
                title="Ready for your broadcast clip",
            )
            return
        clip_data = result["clip_data"]
        summary = result["summary"]
        src_str = st.session_state.get("upload_source_video")
        source_video = Path(src_str) if src_str else None
        preview_mp4 = Path(result["preview_mp4_path"])
        is_precomputed = False

    tab1, tab2, tab3 = st.tabs(
        [
            "Annotated video & 2D pitch",
            "DEC-008 provenance & quality audit",
            "Spatial analytics & export",
        ]
    )
    with tab1:
        _render_tab_video_and_pitch(clip_data, summary, source_video, preview_mp4)
    with tab2:
        _render_tab_audit(summary, is_precomputed=is_precomputed)
    with tab3:
        _render_tab_spatial_and_export(clip_data, summary)


if __name__ == "__main__":
    main()
