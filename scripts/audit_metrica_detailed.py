"""Run a detailed, read-only data quality audit and generate figures for Metrica Game 1."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .download_metrica import DATA, FILES, ROOT
    from .inspect_dataset import read_tracking
else:
    from download_metrica import DATA, FILES, ROOT
    from inspect_dataset import read_tracking

REPORT_PATH = ROOT / "reports/data_audit/metrica_game_1_detailed_audit.md"
FIGURES_DIR = ROOT / "reports/figures/data_quality"
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
EXPECTED_DT_S = 0.04
EXPECTED_HZ = 25.0


@dataclass(frozen=True)
class Interval:
    start_idx: int
    end_idx: int
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    start_period: int
    end_period: int

    @property
    def length_frames(self) -> int:
        return self.end_idx - self.start_idx + 1

    @property
    def duration_s(self) -> float:
        return self.length_frames * EXPECTED_DT_S


def find_true_intervals(
    mask: np.ndarray,
    frames: np.ndarray,
    times: np.ndarray,
    periods: np.ndarray,
) -> list[Interval]:
    """Return contiguous maximal runs where boolean `mask` is True."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0 or not arr.any():
        return []
    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return [
        Interval(
            start_idx=int(s),
            end_idx=int(e),
            start_frame=int(frames[s]),
            end_frame=int(frames[e]),
            start_time_s=float(times[s]),
            end_time_s=float(times[e]),
            start_period=int(periods[s]),
            end_period=int(periods[e]),
        )
        for s, e in zip(starts, ends, strict=True)
    ]


def verify_manifest_checksums(data_dir: Path) -> list[dict[str, Any]]:
    """Verify raw files match manifest.json byte sizes and SHA-256 checksums."""
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for entry in manifest:
        path = data_dir / entry["file"]
        raw = path.read_bytes()
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        actual_bytes = len(raw)
        results.append(
            {
                "file": entry["file"],
                "expected_bytes": entry["bytes"],
                "actual_bytes": actual_bytes,
                "sha256_match": actual_sha256 == entry["sha256"],
                "size_match": actual_bytes == entry["bytes"],
                "sha256": actual_sha256,
            }
        )
    return results


def inspect_raw_csv_format(path: Path, header_rows: int) -> dict[str, Any]:
    """Inspect encoding BOM, line endings, and exact header rows without modifying the file."""
    with path.open("rb") as f:
        sample = f.read(4096)
    has_utf8_bom = sample.startswith(b"\xef\xbb\xbf")
    has_crlf = b"\r\n" in sample
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        headers = [next(reader) for _ in range(header_rows)]
        first_data_row = next(reader, [])
    return {
        "has_utf8_bom": has_utf8_bom,
        "line_ending": "CRLF" if has_crlf else "LF",
        "header_lengths": [len(h) for h in headers],
        "headers": headers,
        "first_data_row_len": len(first_data_row),
        "first_data_row_sample": first_data_row[:9],
    }


def extract_players_metadata(headers: list[list[str]], team_label: str) -> list[dict[str, str]]:
    """Parse team, jersey number, and player label from Metrica 3-row header."""
    team_row, jersey_row, name_row = headers
    players = []
    for idx in range(3, len(name_row), 2):
        label = name_row[idx]
        if label == "Ball":
            continue
        players.append(
            {
                "team": team_row[idx] or team_label,
                "jersey": jersey_row[idx],
                "player_id": label,
                "x_col": f"{label}_x",
                "y_col": f"{label}_y",
            }
        )
    return players


def analyze_players(
    df: pd.DataFrame,
    headers: list[list[str]],
    team_label: str,
) -> tuple[pd.DataFrame, dict[str, list[Interval]]]:
    """Compute per-player observation statistics and continuous intervals."""
    frames = df["Frame"].to_numpy()
    times = df["Time [s]"].to_numpy()
    periods = df["Period"].to_numpy()
    players_meta = extract_players_metadata(headers, team_label)
    rows = []
    intervals_by_player: dict[str, list[Interval]] = {}
    for meta in players_meta:
        pid = meta["player_id"]
        x = df[meta["x_col"]].to_numpy(dtype=np.float64)
        y = df[meta["y_col"]].to_numpy(dtype=np.float64)
        x_obs = np.isfinite(x)
        y_obs = np.isfinite(y)
        both_obs = x_obs & y_obs
        partial_obs = x_obs ^ y_obs
        intervals = find_true_intervals(both_obs, frames, times, periods)
        intervals_by_player[pid] = intervals
        if both_obs.any():
            first_idx = int(np.flatnonzero(both_obs)[0])
            last_idx = int(np.flatnonzero(both_obs)[-1])
            first_frame = int(frames[first_idx])
            last_frame = int(frames[last_idx])
            first_period = int(periods[first_idx])
            last_period = int(periods[last_idx])
            first_time = float(times[first_idx])
            last_time = float(times[last_idx])
            span_frames = last_idx - first_idx + 1
            missing_within = int((~both_obs[first_idx : last_idx + 1]).sum())
        else:
            first_frame = last_frame = first_period = last_period = -1
            first_time = last_time = float("nan")
            span_frames = missing_within = 0
        obs_count = int(both_obs.sum())
        rows.append(
            {
                "team": meta["team"],
                "jersey": int(meta["jersey"]) if meta["jersey"].isdigit() else meta["jersey"],
                "player_id": pid,
                "first_period": first_period,
                "first_frame": first_frame,
                "first_time_s": first_time,
                "last_period": last_period,
                "last_frame": last_frame,
                "last_time_s": last_time,
                "observed_frames": obs_count,
                "observed_pct": obs_count / len(df) * 100.0,
                "total_missing_frames": len(df) - obs_count,
                "span_frames": span_frames,
                "missing_within_span": missing_within,
                "partial_coord_frames": int(partial_obs.sum()),
                "num_intervals": len(intervals),
                "min_x": float(np.nanmin(x)) if x_obs.any() else float("nan"),
                "max_x": float(np.nanmax(x)) if x_obs.any() else float("nan"),
                "min_y": float(np.nanmin(y)) if y_obs.any() else float("nan"),
                "max_y": float(np.nanmax(y)) if y_obs.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows), intervals_by_player


def analyze_player_counts(
    df: pd.DataFrame,
    headers: list[list[str]],
    team_label: str,
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze complete observed player counts per frame and unusual intervals."""
    players = [m["player_id"] for m in extract_players_metadata(headers, team_label)]
    obs_matrix = np.column_stack(
        [df[f"{p}_x"].notna().to_numpy() & df[f"{p}_y"].notna().to_numpy() for p in players]
    )
    counts = obs_matrix.sum(axis=1)
    frames = df["Frame"].to_numpy()
    times = df["Time [s]"].to_numpy()
    periods = df["Period"].to_numpy()

    unique, freqs = np.unique(counts, return_counts=True)
    distribution = {
        int(k): {"frames": int(v), "pct": float(v / len(df) * 100.0)}
        for k, v in zip(unique, freqs, strict=True)
    }

    unusual_details = []
    for label, mask in [("<11", counts < 11), (">11", counts > 11)]:
        for iv in find_true_intervals(mask, frames, times, periods):
            active_players_by_frame = []
            for idx in range(iv.start_idx, iv.end_idx + 1):
                active = [players[j] for j in range(len(players)) if obs_matrix[idx, j]]
                active_players_by_frame.append(active)
            # Players appearing in this unusual interval compared to adjacent frames
            before_set = (
                {players[j] for j in range(len(players)) if obs_matrix[iv.start_idx - 1, j]}
                if iv.start_idx > 0
                else set()
            )
            after_set = (
                {players[j] for j in range(len(players)) if obs_matrix[iv.end_idx + 1, j]}
                if iv.end_idx + 1 < len(df)
                else set()
            )
            exiting = sorted(before_set - after_set)
            entering = sorted(after_set - before_set)
            overlap_pair_distances = []
            if len(exiting) == 1 and len(entering) == 1:
                p_out, p_in = exiting[0], entering[0]
                for idx in range(iv.start_idx, iv.end_idx + 1):
                    dx = df[f"{p_out}_x"].iat[idx] - df[f"{p_in}_x"].iat[idx]
                    dy = df[f"{p_out}_y"].iat[idx] - df[f"{p_in}_y"].iat[idx]
                    dist_norm = float(np.hypot(dx, dy))
                    dist_m = float(np.hypot(dx * PITCH_LENGTH_M, dy * PITCH_WIDTH_M))
                    overlap_pair_distances.append(
                        {
                            "frame": int(frames[idx]),
                            "out_xy": (
                                float(df[f"{p_out}_x"].iat[idx]),
                                float(df[f"{p_out}_y"].iat[idx]),
                            ),
                            "in_xy": (
                                float(df[f"{p_in}_x"].iat[idx]),
                                float(df[f"{p_in}_y"].iat[idx]),
                            ),
                            "exact_xy_equal": bool(
                                df[f"{p_out}_x"].iat[idx] == df[f"{p_in}_x"].iat[idx]
                                and df[f"{p_out}_y"].iat[idx] == df[f"{p_in}_y"].iat[idx]
                            ),
                            "dist_norm": dist_norm,
                            "dist_m_assumed_105x68": dist_m,
                        }
                    )
            ball_missing_in_iv = bool(df["Ball_x"].iloc[iv.start_idx : iv.end_idx + 1].isna().all())
            nearby = events[
                (events["Start Frame"] >= iv.start_frame - 250)
                & (events["Start Frame"] <= iv.end_frame + 250)
            ]
            nearest_events = nearby[
                ["Team", "Type", "Subtype", "Period", "Start Frame", "End Frame", "From", "To"]
            ].to_dict("records")
            unusual_details.append(
                {
                    "kind": label,
                    "period": iv.start_period,
                    "start_frame": iv.start_frame,
                    "end_frame": iv.end_frame,
                    "length_frames": iv.length_frames,
                    "duration_s": iv.duration_s,
                    "start_time_s": iv.start_time_s,
                    "end_time_s": iv.end_time_s,
                    "exiting_player": exiting,
                    "entering_player": entering,
                    "overlap_positions": overlap_pair_distances,
                    "ball_missing_all_frames": ball_missing_in_iv,
                    "nearby_events_pm10s": nearest_events,
                }
            )

    return {
        "team": team_label,
        "counts": counts,
        "distribution": distribution,
        "unusual_intervals": unusual_details,
    }


def analyze_substitution_boundaries(
    player_df: pd.DataFrame,
    team_label: str,
) -> list[dict[str, Any]]:
    """Identify pairs of players with complementary non-full-match observation spans."""
    partial = player_df[player_df["observed_frames"] < player_df["span_frames"].max()].copy()
    exiting = partial[partial["first_frame"] == 1].sort_values("last_frame")
    entering = partial[partial["first_frame"] > 1].sort_values("first_frame")
    pairs = []
    # Match each exiting player to the nearest entering player by frame boundary
    used_entering: set[str] = set()
    for _, ex_row in exiting.iterrows():
        candidates = entering[~entering["player_id"].isin(used_entering)].copy()
        if candidates.empty:
            continue
        candidates["frame_diff"] = (candidates["first_frame"] - ex_row["last_frame"]).abs()
        best = candidates.sort_values("frame_diff").iloc[0]
        used_entering.add(str(best["player_id"]))
        gap = int(best["first_frame"] - ex_row["last_frame"])
        # gap == 1 means clean handoff, gap == 0 means 1 frame overlap, gap > 1 means unobserved gap
        pairs.append(
            {
                "team": team_label,
                "out_player": ex_row["player_id"],
                "out_jersey": ex_row["jersey"],
                "out_last_frame": int(ex_row["last_frame"]),
                "out_last_time_s": float(ex_row["last_time_s"]),
                "in_player": best["player_id"],
                "in_jersey": best["jersey"],
                "in_first_frame": int(best["first_frame"]),
                "in_first_time_s": float(best["first_time_s"]),
                "period": int(best["first_period"]),
                "frame_delta_in_minus_out": gap,
                "overlap_frames": max(0, 1 - gap),
                "gap_frames": max(0, gap - 1),
            }
        )
    return pairs


def analyze_ball_missingness(
    df: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Measure missing ball counts, interval distributions, and event context."""
    frames = df["Frame"].to_numpy()
    times = df["Time [s]"].to_numpy()
    periods = df["Period"].to_numpy()
    bx = df["Ball_x"].to_numpy(dtype=np.float64)
    by = df["Ball_y"].to_numpy(dtype=np.float64)
    x_obs = np.isfinite(bx)
    y_obs = np.isfinite(by)
    both_obs = x_obs & y_obs
    partial_obs = x_obs ^ y_obs
    missing = ~both_obs

    miss_intervals = find_true_intervals(missing, frames, times, periods)
    obs_intervals = find_true_intervals(both_obs, frames, times, periods)
    miss_lengths_frames = np.array([iv.length_frames for iv in miss_intervals], dtype=np.int64)
    miss_durations_s = miss_lengths_frames * EXPECTED_DT_S

    per_period = {}
    for p in sorted(np.unique(periods)):
        p_mask = periods == p
        p_total = int(p_mask.sum())
        p_miss = int((missing & p_mask).sum())
        p_ivs = [iv for iv in miss_intervals if iv.start_period == p]
        p_cross = [iv for iv in miss_intervals if iv.start_period <= p <= iv.end_period]
        per_period[int(p)] = {
            "total_frames": p_total,
            "missing_frames": p_miss,
            "missing_pct": p_miss / p_total * 100.0,
            "intervals_starting_in_period": len(p_ivs),
            "intervals_spanning_period": len(p_cross),
        }

    # Duration bins in seconds
    bin_edges = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, float("inf")]
    bin_labels = ["<0.5s", "0.5–1s", "1–2s", "2–5s", "5–10s", "10–30s", "30–60s", ">=60s"]
    bin_counts = {}
    for lo, hi, lbl in zip(bin_edges[:-1], bin_edges[1:], bin_labels, strict=True):
        sel = (miss_durations_s >= lo) & (miss_durations_s < hi)
        bin_counts[lbl] = {
            "intervals": int(sel.sum()),
            "total_frames": int(miss_lengths_frames[sel].sum()),
            "pct_of_missing_frames": (
                float(miss_lengths_frames[sel].sum() / missing.sum() * 100.0)
                if missing.any()
                else 0.0
            ),
        }

    # Relate each missing interval to nearest preceding and following event
    ev_sorted = events.sort_values(["Start Frame", "End Frame"]).reset_index(drop=True)
    ev_starts = ev_sorted["Start Frame"].to_numpy()
    ev_ends = ev_sorted["End Frame"].to_numpy()
    ev_types = ev_sorted["Type"].astype(str).to_numpy()
    ev_subtypes = ev_sorted["Subtype"].astype("object").fillna("(none)").astype(str).to_numpy()

    interval_contexts = []
    for iv in miss_intervals:
        # Preceding event: latest event whose start frame <= iv.start_frame
        prec_idx = np.flatnonzero(ev_starts <= iv.start_frame)
        if prec_idx.size > 0:
            pi = int(prec_idx[-1])
            prec_type = ev_types[pi]
            prec_sub = ev_subtypes[pi]
            prec_start = int(ev_starts[pi])
            prec_end = int(ev_ends[pi])
            prec_gap_frames = iv.start_frame - prec_start
            prec_end_gap_frames = iv.start_frame - prec_end if prec_end > 0 else None
        else:
            prec_type = "(none)"
            prec_sub = "(none)"
            prec_start = prec_end = -1
            prec_gap_frames = prec_end_gap_frames = None

        # Following event: earliest event whose start frame >= iv.end_frame
        foll_idx = np.flatnonzero(ev_starts >= iv.end_frame)
        if foll_idx.size > 0:
            fi = int(foll_idx[0])
            foll_type = ev_types[fi]
            foll_sub = ev_subtypes[fi]
            foll_start = int(ev_starts[fi])
            foll_gap_frames = foll_start - iv.end_frame
        else:
            foll_type = "(none)"
            foll_sub = "(none)"
            foll_start = -1
            foll_gap_frames = None

        # Events strictly inside the missing interval
        inside_mask = (ev_starts > iv.start_frame) & (ev_starts < iv.end_frame)
        interval_contexts.append(
            {
                "start_period": iv.start_period,
                "end_period": iv.end_period,
                "crosses_period": iv.start_period != iv.end_period,
                "start_frame": iv.start_frame,
                "end_frame": iv.end_frame,
                "start_time_s": iv.start_time_s,
                "end_time_s": iv.end_time_s,
                "length_frames": iv.length_frames,
                "duration_s": iv.duration_s,
                "prec_type": prec_type,
                "prec_subtype": prec_sub,
                "prec_start_frame": prec_start,
                "prec_end_frame": prec_end,
                "prec_gap_s": prec_gap_frames * EXPECTED_DT_S
                if prec_gap_frames is not None
                else None,
                "prec_end_gap_s": (
                    prec_end_gap_frames * EXPECTED_DT_S if prec_end_gap_frames is not None else None
                ),
                "foll_type": foll_type,
                "foll_subtype": foll_sub,
                "foll_start_frame": foll_start,
                "foll_gap_s": foll_gap_frames * EXPECTED_DT_S
                if foll_gap_frames is not None
                else None,
                "events_inside_count": int(inside_mask.sum()),
            }
        )

    ctx_df = pd.DataFrame(interval_contexts)
    last_event_end_frame = int(ev_sorted["End Frame"].max())

    # Categorize ball missing intervals by preceding/following event pair
    def classify_interval(row: pd.Series) -> str:
        if row["foll_type"] == "(none)" and row["start_frame"] > last_event_end_frame:
            return "Post-final-event tail (after last event)"
        if row["crosses_period"]:
            return "Halftime / period boundary"
        if row["prec_type"] == "BALL OUT":
            return "After BALL OUT"
        if row["prec_type"] == "SHOT" and "OUT" in str(row["prec_subtype"]):
            return "After SHOT (out/goal)"
        if row["prec_type"] == "SHOT":
            return "After SHOT (other)"
        if row["prec_type"] == "SET PIECE":
            return "During/after SET PIECE"
        if row["prec_type"] in ("FAULT RECEIVED", "CARD"):
            return "After FAULT/CARD"
        if row["prec_type"] == "PASS" and row["foll_type"] == "SET PIECE":
            return "PASS -> SET PIECE stoppage"
        if row["foll_type"] == "SET PIECE":
            return "Preceding SET PIECE"
        return f"Open-play/other ({row['prec_type']} -> {row['foll_type']})"

    ctx_df["context_category"] = ctx_df.apply(classify_interval, axis=1)

    # Event frame ball missingness
    frame_to_idx = pd.Series(np.arange(len(df)), index=frames)
    ev_start_idx = ev_sorted["Start Frame"].map(frame_to_idx)
    ev_end_idx = ev_sorted["End Frame"].map(frame_to_idx)
    ev_sorted["ball_missing_at_start"] = [
        bool(missing[int(i)]) if pd.notna(i) else None for i in ev_start_idx
    ]
    ev_sorted["ball_missing_at_end"] = [
        bool(missing[int(i)]) if pd.notna(i) else None for i in ev_end_idx
    ]
    ev_ball_miss_by_type = (
        ev_sorted.groupby("Type")
        .agg(
            total_events=("Type", "size"),
            ball_missing_at_start=("ball_missing_at_start", "sum"),
            ball_missing_at_end=("ball_missing_at_end", "sum"),
        )
        .reset_index()
    )

    tail_missing_frames = int(missing[frames > last_event_end_frame].sum())
    tail_total_frames = int((frames > last_event_end_frame).sum())

    # Breakdown of missing frames by category
    cat_summary = (
        ctx_df.groupby("context_category")
        .agg(
            intervals=("length_frames", "size"),
            total_frames=("length_frames", "sum"),
            median_duration_s=("duration_s", "median"),
            max_duration_s=("duration_s", "max"),
        )
        .sort_values("total_frames", ascending=False)
        .reset_index()
    )
    cat_summary["pct_of_missing_frames"] = cat_summary["total_frames"] / int(missing.sum()) * 100.0

    # Percentiles
    pcts = [10, 25, 50, 75, 90, 95, 99]
    percentiles_s = {f"p{p}": float(np.percentile(miss_durations_s, p)) for p in pcts}

    return {
        "total_frames": len(df),
        "observed_frames": int(both_obs.sum()),
        "missing_frames": int(missing.sum()),
        "missing_pct": float(missing.mean() * 100.0),
        "partial_coord_frames": int(partial_obs.sum()),
        "per_period": per_period,
        "num_missing_intervals": len(miss_intervals),
        "num_observed_intervals": len(obs_intervals),
        "mean_duration_s": float(miss_durations_s.mean()),
        "std_duration_s": float(miss_durations_s.std(ddof=1)),
        "median_duration_s": float(np.median(miss_durations_s)),
        "min_duration_s": float(miss_durations_s.min()),
        "max_duration_s": float(miss_durations_s.max()),
        "min_frames": int(miss_lengths_frames.min()),
        "max_frames": int(miss_lengths_frames.max()),
        "percentiles_s": percentiles_s,
        "duration_bins": bin_counts,
        "missing_durations_s": miss_durations_s,
        "missing_lengths_frames": miss_lengths_frames,
        "contexts_df": ctx_df,
        "category_summary": cat_summary,
        "event_ball_missing_by_type": ev_ball_miss_by_type,
        "last_event_end_frame": last_event_end_frame,
        "tail_total_frames": tail_total_frames,
        "tail_missing_frames": tail_missing_frames,
        "missing_mask": missing,
        "missing_intervals": miss_intervals,
        "cross_period_intervals": ctx_df[ctx_df["crosses_period"]].to_dict("records"),
    }


def analyze_out_of_bounds(
    home: pd.DataFrame,
    home_headers: list[list[str]],
    away: pd.DataFrame,
    away_headers: list[list[str]],
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze coordinates outside nominal [0, 1] normalized pitch boundaries."""
    entity_rows = []
    overshoot_records: list[dict[str, Any]] = []
    any_home_oob = np.zeros(len(home), dtype=bool)
    any_away_oob = np.zeros(len(away), dtype=bool)
    home_oob_coords: list[tuple[float, float]] = []
    away_oob_coords: list[tuple[float, float]] = []

    for df, headers, team_label, team_mask, coord_store in [
        (home, home_headers, "Home", any_home_oob, home_oob_coords),
        (away, away_headers, "Away", any_away_oob, away_oob_coords),
    ]:
        for meta in extract_players_metadata(headers, team_label):
            pid = meta["player_id"]
            x = df[meta["x_col"]].to_numpy(dtype=np.float64)
            y = df[meta["y_col"]].to_numpy(dtype=np.float64)
            obs = np.isfinite(x) & np.isfinite(y)
            x_lt0 = obs & (x < 0.0)
            x_gt1 = obs & (x > 1.0)
            y_lt0 = obs & (y < 0.0)
            y_gt1 = obs & (y > 1.0)
            oob = x_lt0 | x_gt1 | y_lt0 | y_gt1
            team_mask |= oob
            if oob.any():
                dx_over = np.maximum(np.maximum(-x[oob], x[oob] - 1.0), 0.0)
                dy_over = np.maximum(np.maximum(-y[oob], y[oob] - 1.0), 0.0)
                max_over = np.maximum(dx_over, dy_over)
                coord_store.extend(zip(x[oob].tolist(), y[oob].tolist(), strict=True))
                for val in max_over:
                    overshoot_records.append(
                        {"entity": "Player", "team": team_label, "overshoot": float(val)}
                    )
                exact_clamped_y = int(((y[oob] == -0.05) | (y[oob] == 1.05)).sum())
                exact_clamped_x = int(((x[oob] == -0.05) | (x[oob] == 1.05)).sum())
                max_dx_over = float(dx_over.max())
                max_dy_over = float(dy_over.max())
            else:
                exact_clamped_y = exact_clamped_x = 0
                max_dx_over = max_dy_over = 0.0
            entity_rows.append(
                {
                    "team": team_label,
                    "entity": pid,
                    "oob_frames": int(oob.sum()),
                    "x_lt0": int(x_lt0.sum()),
                    "x_gt1": int(x_gt1.sum()),
                    "y_lt0": int(y_lt0.sum()),
                    "y_gt1": int(y_gt1.sum()),
                    "min_x": float(np.nanmin(x)),
                    "max_x": float(np.nanmax(x)),
                    "min_y": float(np.nanmin(y)),
                    "max_y": float(np.nanmax(y)),
                    "max_x_overshoot_norm": max_dx_over,
                    "max_y_overshoot_norm": max_dy_over,
                    "exact_pm005_x": exact_clamped_x,
                    "exact_pm005_y": exact_clamped_y,
                }
            )

    # Ball (identical across home and away — verified separately)
    bx = home["Ball_x"].to_numpy(dtype=np.float64)
    by = home["Ball_y"].to_numpy(dtype=np.float64)
    b_obs = np.isfinite(bx) & np.isfinite(by)
    bx_lt0 = b_obs & (bx < 0.0)
    bx_gt1 = b_obs & (bx > 1.0)
    by_lt0 = b_obs & (by < 0.0)
    by_gt1 = b_obs & (by > 1.0)
    b_oob = bx_lt0 | bx_gt1 | by_lt0 | by_gt1
    b_dx_over = np.maximum(np.maximum(-bx[b_oob], bx[b_oob] - 1.0), 0.0)
    b_dy_over = np.maximum(np.maximum(-by[b_oob], by[b_oob] - 1.0), 0.0)
    b_max_over = np.maximum(b_dx_over, b_dy_over)
    for val in b_max_over:
        overshoot_records.append({"entity": "Ball", "team": "Ball", "overshoot": float(val)})

    frames = home["Frame"].to_numpy()
    times = home["Time [s]"].to_numpy()
    periods = home["Period"].to_numpy()
    ball_oob_intervals = find_true_intervals(b_oob, frames, times, periods)

    # Event alignment for Ball OOB frames: find nearest event within +/- 50 frames (2 s)
    ev_starts = events["Start Frame"].to_numpy()
    ev_ends = events["End Frame"].to_numpy()
    ev_types = events["Type"].astype(str).to_numpy()
    ev_subtypes = events["Subtype"].astype("object").fillna("(none)").astype(str).to_numpy()

    ball_oob_event_counts: dict[str, int] = {}
    for iv in ball_oob_intervals:
        nearby = np.flatnonzero(
            ((ev_starts >= iv.start_frame - 50) & (ev_starts <= iv.end_frame + 50))
            | ((ev_ends >= iv.start_frame - 50) & (ev_ends <= iv.end_frame + 50))
        )
        if nearby.size == 0:
            key = "(no event within ±2s)"
        else:
            # Prefer exact priority types for labeling
            labels = [(ev_types[i], ev_subtypes[i]) for i in nearby]
            chosen = next(
                (f"{t}: {s}" for t, s in labels if t in ("BALL OUT", "SHOT", "SET PIECE")),
                f"{labels[0][0]}: {labels[0][1]}",
            )
            key = chosen
        ball_oob_event_counts[key] = ball_oob_event_counts.get(key, 0) + 1

    # Player OOB exact events at frame (Start Frame)
    any_player_oob = any_home_oob | any_away_oob
    any_entity_oob = any_player_oob | b_oob
    frame_to_idx = pd.Series(np.arange(len(home)), index=frames)
    ev_start_idx = events["Start Frame"].map(frame_to_idx)
    ev_player_oob = []
    for i in ev_start_idx:
        ev_player_oob.append(bool(any_player_oob[int(i)]) if pd.notna(i) else False)
    ev_copy = events.copy()
    ev_copy["any_player_oob_at_start"] = ev_player_oob
    ev_copy["ball_oob_at_start"] = [
        bool(b_oob[int(i)]) if pd.notna(i) else False for i in ev_start_idx
    ]
    ev_copy["event_start_oob"] = (
        (ev_copy["Start X"] < 0)
        | (ev_copy["Start X"] > 1)
        | (ev_copy["Start Y"] < 0)
        | (ev_copy["Start Y"] > 1)
    )
    ev_copy["event_end_oob"] = (
        (ev_copy["End X"] < 0)
        | (ev_copy["End X"] > 1)
        | (ev_copy["End Y"] < 0)
        | (ev_copy["End Y"] > 1)
    )

    entity_df = pd.DataFrame(entity_rows)
    overshoot_df = pd.DataFrame(overshoot_records)

    # Overshoot magnitude bins
    bins = [0.0, 0.005, 0.01, 0.02, 0.05, 0.0500001, float("inf")]
    labels = ["(0, 0.005]", "(0.005, 0.01]", "(0.01, 0.02]", "(0.02, 0.05)", "==0.05", ">0.05"]
    overshoot_summary = {}
    for entity_name in ("Player", "Ball"):
        vals = overshoot_df.loc[overshoot_df["entity"] == entity_name, "overshoot"].to_numpy()
        d = {}
        for lo, hi, lbl in zip(bins[:-1], bins[1:], labels, strict=True):
            if lbl == "==0.05":
                cnt = int(np.isclose(vals, 0.05, atol=1e-12).sum())
            elif lbl == "(0.02, 0.05)":
                cnt = int(((vals > lo) & (vals < hi - 1e-12)).sum())
            else:
                cnt = int(((vals > lo) & (vals <= hi)).sum())
            d[lbl] = cnt
        overshoot_summary[entity_name] = d

    # Also check exact boundary hits for players across raw coordinates
    home_oob_arr = np.array(home_oob_coords) if home_oob_coords else np.empty((0, 2))
    away_oob_arr = np.array(away_oob_coords) if away_oob_coords else np.empty((0, 2))
    ball_oob_arr = np.column_stack([bx[b_oob], by[b_oob]]) if b_oob.any() else np.empty((0, 2))

    # Count player-frame instances where y hits -0.05 or +1.05 exactly
    player_exact_y_neg005 = int(
        sum(
            (df[f"{m['player_id']}_y"] == -0.05).sum()
            for df, h, t in [(home, home_headers, "Home"), (away, away_headers, "Away")]
            for m in extract_players_metadata(h, t)
        )
    )
    player_exact_y_pos105 = int(
        sum(
            (df[f"{m['player_id']}_y"] == 1.05).sum()
            for df, h, t in [(home, home_headers, "Home"), (away, away_headers, "Away")]
            for m in extract_players_metadata(h, t)
        )
    )

    return {
        "entity_df": entity_df,
        "home_players_affected": int((entity_df.query("team == 'Home'")["oob_frames"] > 0).sum()),
        "away_players_affected": int((entity_df.query("team == 'Away'")["oob_frames"] > 0).sum()),
        "total_player_frame_oob": int(entity_df["oob_frames"].sum()),
        "any_home_oob_frames": int(any_home_oob.sum()),
        "any_away_oob_frames": int(any_away_oob.sum()),
        "any_player_oob_frames": int(any_player_oob.sum()),
        "any_entity_oob_frames": int(any_entity_oob.sum()),
        "ball_oob_frames": int(b_oob.sum()),
        "ball_oob_pct_of_observed": float(b_oob.sum() / b_obs.sum() * 100.0),
        "ball_x_lt0": int(bx_lt0.sum()),
        "ball_x_gt1": int(bx_gt1.sum()),
        "ball_y_lt0": int(by_lt0.sum()),
        "ball_y_gt1": int(by_gt1.sum()),
        "ball_min_x": float(np.nanmin(bx)),
        "ball_max_x": float(np.nanmax(bx)),
        "ball_min_y": float(np.nanmin(by)),
        "ball_max_y": float(np.nanmax(by)),
        "ball_max_x_overshoot_norm": float(b_dx_over.max()) if b_oob.any() else 0.0,
        "ball_max_y_overshoot_norm": float(b_dy_over.max()) if b_oob.any() else 0.0,
        "ball_oob_intervals_count": len(ball_oob_intervals),
        "ball_oob_event_counts": dict(
            sorted(ball_oob_event_counts.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "ball_oob_max_interval_s": (
            max(iv.duration_s for iv in ball_oob_intervals) if ball_oob_intervals else 0.0
        ),
        "ball_oob_median_interval_s": (
            float(np.median([iv.duration_s for iv in ball_oob_intervals]))
            if ball_oob_intervals
            else 0.0
        ),
        "overshoot_summary": overshoot_summary,
        "overshoot_df": overshoot_df,
        "player_exact_y_neg005": player_exact_y_neg005,
        "player_exact_y_pos105": player_exact_y_pos105,
        "home_oob_coords": home_oob_arr,
        "away_oob_coords": away_oob_arr,
        "ball_oob_coords": ball_oob_arr,
        "events_start_oob_count": int(ev_copy["event_start_oob"].sum()),
        "events_end_oob_count": int(ev_copy["event_end_oob"].sum()),
        "events_start_oob_by_type": (
            ev_copy[ev_copy["event_start_oob"]]["Type"].value_counts().to_dict()
        ),
        "events_end_oob_by_type": (
            ev_copy[ev_copy["event_end_oob"]]["Type"].value_counts().to_dict()
        ),
        "events_with_player_oob_at_start": (
            ev_copy[ev_copy["any_player_oob_at_start"]]["Type"].value_counts().to_dict()
        ),
        "events_with_ball_oob_at_start": (
            ev_copy[ev_copy["ball_oob_at_start"]]["Type"].value_counts().to_dict()
        ),
        "ev_start_x_range": (float(events["Start X"].min()), float(events["Start X"].max())),
        "ev_start_y_range": (float(events["Start Y"].min()), float(events["Start Y"].max())),
        "ev_end_x_range": (float(events["End X"].min()), float(events["End X"].max())),
        "ev_end_y_range": (float(events["End Y"].min()), float(events["End Y"].max())),
    }


def analyze_temporal_and_event_consistency(
    home: pd.DataFrame,
    home_headers: list[list[str]],
    away: pd.DataFrame,
    away_headers: list[list[str]],
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Check frame/time indexing, home-away sync, orientation, and event-tracking consistency."""
    keys_equal = home.iloc[:, :3].equals(away.iloc[:, :3])
    bx_h, by_h = home["Ball_x"].to_numpy(), home["Ball_y"].to_numpy()
    bx_a, by_a = away["Ball_x"].to_numpy(), away["Ball_y"].to_numpy()
    ball_nan_mask_equal = bool(
        np.array_equal(np.isnan(bx_h), np.isnan(bx_a))
        and np.array_equal(np.isnan(by_h), np.isnan(by_a))
    )
    both_ball_obs = np.isfinite(bx_h) & np.isfinite(bx_a) & np.isfinite(by_h) & np.isfinite(by_a)
    ball_max_abs_diff = float(
        max(
            np.max(np.abs(bx_h[both_ball_obs] - bx_a[both_ball_obs])),
            np.max(np.abs(by_h[both_ball_obs] - by_a[both_ball_obs])),
        )
    )
    ball_exact_equal = home[["Ball_x", "Ball_y"]].equals(away[["Ball_x", "Ball_y"]])

    frames = home["Frame"].to_numpy()
    times = home["Time [s]"].to_numpy()
    periods = home["Period"].to_numpy()

    expected_times = frames * EXPECTED_DT_S
    max_time_formula_err = float(np.max(np.abs(times - expected_times)))
    frame_diffs = np.diff(frames)
    time_diffs = np.diff(times)

    # Period summaries
    period_rows = []
    for p in sorted(np.unique(periods)):
        m = periods == p
        p_frames = frames[m]
        p_times = times[m]
        period_rows.append(
            {
                "period": int(p),
                "n_frames": int(m.sum()),
                "start_frame": int(p_frames[0]),
                "end_frame": int(p_frames[-1]),
                "start_time_s": float(p_times[0]),
                "end_time_s": float(p_times[-1]),
                "duration_s": float(p_times[-1] - p_times[0] + EXPECTED_DT_S),
                "duration_min": float((p_times[-1] - p_times[0] + EXPECTED_DT_S) / 60.0),
                "missing_frame_ids": int(p_frames[-1] - p_frames[0] + 1 - len(np.unique(p_frames))),
            }
        )

    # Transition check
    trans_idx = np.flatnonzero(np.diff(periods) != 0)
    transitions = []
    for ti in trans_idx:
        transitions.append(
            {
                "from_period": int(periods[ti]),
                "to_period": int(periods[ti + 1]),
                "last_frame_prev": int(frames[ti]),
                "first_frame_next": int(frames[ti + 1]),
                "frame_step": int(frames[ti + 1] - frames[ti]),
                "last_time_prev_s": float(times[ti]),
                "first_time_next_s": float(times[ti + 1]),
                "time_step_s": float(times[ti + 1] - times[ti]),
            }
        )

    # Observed goalkeeper x-means per period (to infer attacking direction)
    gk_orientation = {}
    for df, team_label, gk_col in [
        (home, "Home", "Player11_x"),
        (away, "Away", "Player25_x"),
    ]:
        for p in sorted(np.unique(periods)):
            m = periods == p
            gk_orientation[f"{team_label}_P{p}_{gk_col}_mean_x"] = float(df.loc[m, gk_col].mean())

    # Event consistency checks
    frame_to_period = pd.Series(periods, index=frames)
    frame_to_time = pd.Series(times, index=frames)
    frame_to_idx = pd.Series(np.arange(len(home)), index=frames)

    zero_start_events = events[events["Start Frame"] == 0]
    zero_end_events = events[events["End Frame"] == 0]
    end_lt_start = events[(events["End Frame"] > 0) & (events["End Frame"] < events["Start Frame"])]
    end_eq_start = events[events["End Frame"] == events["Start Frame"]]
    start_period_mismatch = events[events["Start Frame"].map(frame_to_period) != events["Period"]]
    end_nonzero = events[events["End Frame"] > 0]
    end_period_mismatch = end_nonzero[
        end_nonzero["End Frame"].map(frame_to_period) != end_nonzero["Period"]
    ]
    start_time_err = (events["Start Frame"].map(frame_to_time) - events["Start Time [s]"]).abs()
    end_time_err = (end_nonzero["End Frame"].map(frame_to_time) - end_nonzero["End Time [s]"]).abs()

    # Compare event player IDs vs tracking player IDs
    tracking_players = {m["player_id"] for m in extract_players_metadata(home_headers, "Home")} | {
        m["player_id"] for m in extract_players_metadata(away_headers, "Away")
    }
    ev_from = set(events["From"].dropna().astype(str).unique())
    ev_to = set(events["To"].dropna().astype(str).unique())
    ev_players = ev_from | ev_to
    unknown_ev_players = sorted(ev_players - tracking_players)
    tracking_not_in_ev = sorted(tracking_players - ev_players)

    # Check if event From / To players have tracking coords at event Start / End Frame
    missing_from_at_start = 0
    missing_to_at_end = 0
    for _, row in events.iterrows():
        s_idx = frame_to_idx.get(row["Start Frame"])
        p_from = row["From"]
        team_df = home if row["Team"] == "Home" else away
        if s_idx is not None and pd.notna(p_from):
            col = f"{p_from}_x"
            if col not in team_df.columns or pd.isna(team_df[col].iat[int(s_idx)]):
                missing_from_at_start += 1
        e_frame = row["End Frame"]
        p_to = row["To"]
        if e_frame > 0 and pd.notna(p_to):
            e_idx = frame_to_idx.get(e_frame)
            if e_idx is not None:
                col = f"{p_to}_x"
                if col not in team_df.columns or pd.isna(team_df[col].iat[int(e_idx)]):
                    missing_to_at_end += 1

    # Compare Event Start X/Y vs Tracking Ball_x/Ball_y at Start Frame
    ev_start_has_xy = events["Start X"].notna() & events["Start Y"].notna()
    s_idxs = events.loc[ev_start_has_xy, "Start Frame"].map(frame_to_idx).to_numpy(dtype=np.int64)
    ev_sx = events.loc[ev_start_has_xy, "Start X"].to_numpy()
    ev_sy = events.loc[ev_start_has_xy, "Start Y"].to_numpy()
    tr_bx = bx_h[s_idxs]
    tr_by = by_h[s_idxs]
    both_start = np.isfinite(tr_bx) & np.isfinite(tr_by)
    start_diff_norm = np.hypot(
        ev_sx[both_start] - tr_bx[both_start], ev_sy[both_start] - tr_by[both_start]
    )
    start_diff_m = np.hypot(
        (ev_sx[both_start] - tr_bx[both_start]) * PITCH_LENGTH_M,
        (ev_sy[both_start] - tr_by[both_start]) * PITCH_WIDTH_M,
    )

    # Check End X/Y vs Tracking Ball_x/Ball_y at End Frame
    ev_end_has_xy = events["End X"].notna() & events["End Y"].notna() & (events["End Frame"] > 0)
    e_idxs = events.loc[ev_end_has_xy, "End Frame"].map(frame_to_idx).to_numpy(dtype=np.int64)
    ev_ex = events.loc[ev_end_has_xy, "End X"].to_numpy()
    ev_ey = events.loc[ev_end_has_xy, "End Y"].to_numpy()
    tr_ebx = bx_h[e_idxs]
    tr_eby = by_h[e_idxs]
    both_end = np.isfinite(tr_ebx) & np.isfinite(tr_eby)
    end_diff_norm = np.hypot(ev_ex[both_end] - tr_ebx[both_end], ev_ey[both_end] - tr_eby[both_end])
    end_diff_m = np.hypot(
        (ev_ex[both_end] - tr_ebx[both_end]) * PITCH_LENGTH_M,
        (ev_ey[both_end] - tr_eby[both_end]) * PITCH_WIDTH_M,
    )

    # Substitution-like events check
    sub_events = events[
        events["Type"].str.contains("SUB", case=False, na=False)
        | events["Subtype"].str.contains("SUB", case=False, na=False)
    ]

    # Duplicate event keys
    dup_event_keys = int(events.duplicated(subset=["Period", "Start Frame", "Type", "From"]).sum())

    # Kickoff events
    kickoffs = events[events["Subtype"].eq("KICK OFF")][
        [
            "Team",
            "Period",
            "Start Frame",
            "Start Time [s]",
            "End Frame",
            "End Time [s]",
            "From",
            "Start X",
            "Start Y",
        ]
    ].to_dict("records")

    return {
        "keys_equal": bool(keys_equal),
        "ball_nan_mask_equal": ball_nan_mask_equal,
        "ball_exact_equal": bool(ball_exact_equal),
        "ball_max_abs_diff": ball_max_abs_diff,
        "frame_min": int(frames.min()),
        "frame_max": int(frames.max()),
        "frame_diff_counts": pd.Series(frame_diffs).value_counts().to_dict(),
        "time_diff_counts": pd.Series(np.round(time_diffs, 9)).value_counts().to_dict(),
        "max_time_formula_err_s": max_time_formula_err,
        "duplicate_frame_ids_home": int(home["Frame"].duplicated().sum()),
        "duplicate_frame_ids_away": int(away["Frame"].duplicated().sum()),
        "period_rows": period_rows,
        "transitions": transitions,
        "gk_orientation": gk_orientation,
        "zero_start_events": len(zero_start_events),
        "zero_end_events": zero_end_events.to_dict("records"),
        "end_lt_start_count": len(end_lt_start),
        "end_eq_start_count": len(end_eq_start),
        "start_period_mismatch_count": len(start_period_mismatch),
        "end_period_mismatch_count": len(end_period_mismatch),
        "max_start_time_err_s": float(start_time_err.max()),
        "max_end_time_err_s": float(end_time_err.max()),
        "unknown_ev_players": unknown_ev_players,
        "tracking_not_in_ev": tracking_not_in_ev,
        "missing_from_at_start": missing_from_at_start,
        "missing_to_at_end": missing_to_at_end,
        "ev_start_vs_ball_compared": int(both_start.sum()),
        "ev_start_vs_ball_median_norm": float(np.median(start_diff_norm)),
        "ev_start_vs_ball_p95_norm": float(np.percentile(start_diff_norm, 95)),
        "ev_start_vs_ball_max_norm": float(start_diff_norm.max()),
        "ev_start_vs_ball_median_m": float(np.median(start_diff_m)),
        "ev_start_vs_ball_max_m": float(start_diff_m.max()),
        "ev_start_vs_ball_exact_zero": int(np.isclose(start_diff_norm, 0.0, atol=1e-9).sum()),
        "ev_end_vs_ball_compared": int(both_end.sum()),
        "ev_end_vs_ball_median_norm": float(np.median(end_diff_norm)),
        "ev_end_vs_ball_p95_norm": float(np.percentile(end_diff_norm, 95)),
        "ev_end_vs_ball_max_norm": float(end_diff_norm.max()),
        "ev_end_vs_ball_median_m": float(np.median(end_diff_m)),
        "ev_end_vs_ball_max_m": float(end_diff_m.max()),
        "ev_end_vs_ball_exact_zero": int(np.isclose(end_diff_norm, 0.0, atol=1e-9).sum()),
        "explicit_substitution_events": len(sub_events),
        "dup_event_keys": dup_event_keys,
        "kickoffs": kickoffs,
        "event_types": events["Type"].value_counts().to_dict(),
    }


def measure_memory_and_load_times(
    home: pd.DataFrame,
    home_headers: list[list[str]],
    away: pd.DataFrame,
    away_headers: list[list[str]],
    events: pd.DataFrame,
    home_path: Path,
    away_path: Path,
    events_path: Path,
) -> dict[str, Any]:
    """Measure actual RAM usage for candidate representations and estimate multi-match scaling."""
    t_frames = len(home)
    home_players = [m["player_id"] for m in extract_players_metadata(home_headers, "Home")]
    away_players = [m["player_id"] for m in extract_players_metadata(away_headers, "Away")]
    n_players_total = len(home_players) + len(away_players)

    disk_bytes = {
        "home_csv": home_path.stat().st_size,
        "away_csv": away_path.stat().st_size,
        "events_csv": events_path.stat().st_size,
        "total_raw_csv": home_path.stat().st_size
        + away_path.stat().st_size
        + events_path.stat().st_size,
    }

    home_mem = int(home.memory_usage(deep=True).sum())
    away_mem = int(away.memory_usage(deep=True).sum())
    events_mem = int(events.memory_usage(deep=True).sum())

    # Combined wide-format (deduplicated Period/Frame/Time/Ball + 28 players)
    away_player_cols = [c for c in away.columns[3:] if not c.startswith("Ball_")]
    combined_wide = pd.concat([home, away[away_player_cols]], axis=1)
    combined_wide_mem = int(combined_wide.memory_usage(deep=True).sum())
    del combined_wide

    # Dense NumPy representation: [T, N, 2] float64 and float32 + masks
    # Exact measurement by allocating the real arrays for Game 1
    coords_f64 = np.empty((t_frames, n_players_total, 2), dtype=np.float64)
    coords_f32 = np.empty((t_frames, n_players_total, 2), dtype=np.float32)
    obs_mask = np.empty((t_frames, n_players_total), dtype=bool)
    status_u8 = np.empty((t_frames, n_players_total), dtype=np.uint8)
    part_u8 = np.empty((t_frames, n_players_total), dtype=np.uint8)
    ball_f64 = np.empty((t_frames, 2), dtype=np.float64)
    ball_f32 = np.empty((t_frames, 2), dtype=np.float32)
    ball_obs_mask = np.empty((t_frames,), dtype=bool)
    timestamps_f64 = np.empty((t_frames,), dtype=np.float64)
    frame_ids_i32 = np.empty((t_frames,), dtype=np.int32)
    periods_u8 = np.empty((t_frames,), dtype=np.uint8)

    dense_f64_mem = (
        coords_f64.nbytes
        + obs_mask.nbytes
        + status_u8.nbytes
        + part_u8.nbytes
        + ball_f64.nbytes
        + ball_obs_mask.nbytes
        + timestamps_f64.nbytes
        + frame_ids_i32.nbytes
        + periods_u8.nbytes
    )
    dense_f32_mem = (
        coords_f32.nbytes
        + obs_mask.nbytes
        + status_u8.nbytes
        + part_u8.nbytes
        + ball_f32.nbytes
        + ball_obs_mask.nbytes
        + timestamps_f64.nbytes
        + frame_ids_i32.nbytes
        + periods_u8.nbytes
    )
    del coords_f64, coords_f32, obs_mask, status_u8, part_u8, ball_f64, ball_f32
    del ball_obs_mask, timestamps_f64, frame_ids_i32, periods_u8

    # Count observed player-frame rows directly for exact long-format measurement
    obs_rows = 0
    for df, plist in [(home, home_players), (away, away_players)]:
        for p in plist:
            obs_rows += int((df[f"{p}_x"].notna() & df[f"{p}_y"].notna()).sum())
    total_long_rows = t_frames * n_players_total

    # Measure actual long-format sample (10,000 rows) to avoid huge spike, then scale linearly
    # Wait: 4.06M rows with categoricals is easily measurable directly in <1s!
    sample_n = 10_000
    long_sample_naive = pd.DataFrame(
        {
            "match_id": ["metrica_game_1"] * sample_n,
            "period": np.ones(sample_n, dtype=np.int64),
            "frame_id": np.arange(sample_n, dtype=np.int64),
            "timestamp": np.arange(sample_n, dtype=np.float64) * 0.04,
            "team_id": ["Home"] * sample_n,
            "player_id": ["Player11"] * sample_n,
            "x": np.zeros(sample_n, dtype=np.float64),
            "y": np.zeros(sample_n, dtype=np.float64),
            "observation_status": ["observed"] * sample_n,
            "participation_status": ["unknown"] * sample_n,
        }
    )
    bytes_per_row_naive = float(long_sample_naive.memory_usage(deep=True).sum() / sample_n)

    # Compact categorical/numeric long-format measurement (actual allocation of 10k sample)
    long_sample_cat = pd.DataFrame(
        {
            "match_id": pd.Categorical(["metrica_game_1"] * sample_n),
            "period": np.ones(sample_n, dtype=np.int8),
            "frame_id": np.arange(sample_n, dtype=np.int32),
            "timestamp": np.arange(sample_n, dtype=np.float64) * 0.04,
            "team_id": pd.Categorical(["Home"] * sample_n, categories=["Home", "Away"]),
            "player_id": pd.Categorical(
                ["Player11"] * sample_n, categories=home_players + away_players
            ),
            "x": np.zeros(sample_n, dtype=np.float32),
            "y": np.zeros(sample_n, dtype=np.float32),
            "observation_status": pd.Categorical(
                ["observed"] * sample_n,
                categories=["observed", "missing", "inactive", "estimated", "interpolated"],
            ),
            "participation_status": pd.Categorical(
                ["unknown"] * sample_n,
                categories=["unknown", "confirmed_active", "confirmed_inactive"],
            ),
        }
    )
    bytes_per_row_cat = float(long_sample_cat.memory_usage(deep=True).sum() / sample_n)
    del long_sample_naive, long_sample_cat

    return {
        "n_frames": t_frames,
        "n_players_total": n_players_total,
        "total_long_rows": total_long_rows,
        "observed_player_rows": obs_rows,
        "disk_bytes": disk_bytes,
        "measured_bytes": {
            "home_wide_df": home_mem,
            "away_wide_df": away_mem,
            "home_plus_away_wide_df": home_mem + away_mem,
            "combined_wide_df": combined_wide_mem,
            "events_df": events_mem,
            "dense_numpy_f64_with_masks": dense_f64_mem,
            "dense_numpy_f32_with_masks": dense_f32_mem,
        },
        "estimated_bytes_from_10k_sample": {
            "bytes_per_row_long_naive_str": bytes_per_row_naive,
            "bytes_per_row_long_cat_f32": bytes_per_row_cat,
            "long_all_slots_naive_str": int(bytes_per_row_naive * total_long_rows),
            "long_all_slots_cat_f32": int(bytes_per_row_cat * total_long_rows),
            "long_observed_only_naive_str": int(bytes_per_row_naive * obs_rows),
            "long_observed_only_cat_f32": int(bytes_per_row_cat * obs_rows),
        },
    }


def _to_mib(n_bytes: float) -> float:
    return n_bytes / (1024.0 * 1024.0)


def generate_figures(
    home: pd.DataFrame,
    away: pd.DataFrame,
    home_players_df: pd.DataFrame,
    away_players_df: pd.DataFrame,
    home_intervals: dict[str, list[Interval]],
    away_intervals: dict[str, list[Interval]],
    home_counts: dict[str, Any],
    away_counts: dict[str, Any],
    ball: dict[str, Any],
    oob: dict[str, Any],
    period_boundary_min: float,
    out_dir: Path,
) -> list[Path]:
    """Generate diagnostic figures for Metrica Game 1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
        }
    )
    times_min = home["Time [s]"].to_numpy() / 60.0
    saved: list[Path] = []

    # 1. Player observation timelines
    fig, ax = plt.subplots(figsize=(12, 7.5))
    y_labels = []
    y_positions = []
    y = 0
    for team_label, pdf, iv_map, color in [
        ("Away", away_players_df, away_intervals, "#D55E00"),
        ("Home", home_players_df, home_intervals, "#0072B2"),
    ]:
        ordered = pdf.sort_values(["first_frame", "jersey"])
        for _, row in ordered.iterrows():
            pid = row["player_id"]
            for iv in iv_map[pid]:
                t0 = iv.start_time_s / 60.0
                dur = iv.duration_s / 60.0
                ax.barh(y, dur, left=t0, height=0.68, color=color, edgecolor="none", alpha=0.88)
            y_labels.append(f"{team_label[0]}: {pid} (#{row['jersey']})")
            y_positions.append(y)
            y += 1
        if team_label == "Away":
            ax.axhline(y - 0.5, color="#555555", linewidth=1.0, linestyle=":")

    # Mark 12-player overlap frames
    for counts_info, marker_color in [(home_counts, "#004488"), (away_counts, "#993300")]:
        for iv in counts_info["unusual_intervals"]:
            if iv["kind"] == ">11":
                ax.axvline(
                    iv["start_time_s"] / 60.0,
                    color=marker_color,
                    linewidth=1.1,
                    linestyle="--",
                    alpha=0.65,
                )

    ax.axvline(period_boundary_min, color="black", linewidth=1.3, linestyle="-", alpha=0.75)
    ax.text(
        period_boundary_min + 0.6,
        y - 0.5,
        f"P1 | P2\n({period_boundary_min:.1f} min)",
        fontsize=8.5,
        va="top",
        ha="left",
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel("Match tracking time (minutes)")
    ax.set_title("Metrica Game 1: Observed Player Tracking Intervals (28 Recorded Identities)")
    ax.set_xlim(0, times_min[-1] + 1.0)
    ax.set_ylim(-0.7, y - 0.2)
    legend_handles = [
        mpatches.Patch(color="#0072B2", alpha=0.88, label="Home player observed"),
        mpatches.Patch(color="#D55E00", alpha=0.88, label="Away player observed"),
        plt.Line2D([0], [0], color="#004488", linestyle="--", label="Home 12-player frame"),
        plt.Line2D([0], [0], color="#993300", linestyle="--", label="Away 12-player frame"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "01_player_observation_timelines.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Observed player counts over time + zoom on the 12-player single-frame overlaps
    all_overlaps = [
        ("Home", iv) for iv in home_counts["unusual_intervals"] if iv["kind"] == ">11"
    ] + [("Away", iv) for iv in away_counts["unusual_intervals"] if iv["kind"] == ">11"]
    all_overlaps.sort(key=lambda pair: pair[1]["start_frame"])

    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(
        2, max(len(all_overlaps), 1), height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28
    )
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.plot(
        times_min,
        home_counts["counts"],
        color="#0072B2",
        linewidth=0.9,
        label="Home observed pairs",
    )
    ax_top.plot(
        times_min,
        away_counts["counts"] + 0.04,
        color="#D55E00",
        linewidth=0.9,
        alpha=0.85,
        label="Away observed pairs (+0.04 offset for visibility)",
    )
    ax_top.axvline(period_boundary_min, color="black", linewidth=1.2, linestyle="-", alpha=0.65)
    ax_top.set_ylim(10.6, 12.35)
    ax_top.set_xlim(0, times_min[-1])
    ax_top.set_ylabel("Observed players")
    ax_top.set_xlabel("Match tracking time (minutes)")
    ax_top.set_title(
        "Observed Player Counts per Frame (145,003 frames at 11; 3 single frames at 12 per team)"
    )
    ax_top.legend(loc="upper left", fontsize=8.5, frameon=True)

    frames = home["Frame"].to_numpy()
    for col_idx, (team_lbl, iv) in enumerate(all_overlaps):
        ax_z = fig.add_subplot(gs[1, col_idx])
        c_arr = home_counts["counts"] if team_lbl == "Home" else away_counts["counts"]
        color = "#0072B2" if team_lbl == "Home" else "#D55E00"
        f_center = iv["start_frame"]
        mask = (frames >= f_center - 5) & (frames <= f_center + 5)
        ax_z.step(
            frames[mask],
            c_arr[mask],
            where="mid",
            color=color,
            linewidth=1.6,
            marker="o",
            markersize=4,
        )
        ax_z.set_ylim(10.7, 12.3)
        ax_z.set_yticks([11, 12])
        p_out = ",".join(iv["exiting_player"]).replace("Player", "P")
        p_in = ",".join(iv["entering_player"]).replace("Player", "P")
        ax_z.set_title(f"{team_lbl}: {p_out} → {p_in}\nFrame {f_center}", fontsize=9)
        ax_z.set_xlabel("Frame", fontsize=8.5)
        if col_idx == 0:
            ax_z.set_ylabel("Count", fontsize=8.5)
        ax_z.set_xticks([f_center - 4, f_center, f_center + 4])
        ax_z.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax_z.tick_params(axis="x", labelsize=7.2, rotation=20)
        ax_z.tick_params(axis="y", labelsize=8)

    p2 = out_dir / "02_observed_player_counts.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Ball missingness over time
    missing = ball["missing_mask"].astype(np.float64)
    win = 1500  # 60 s window at 25 Hz
    rolling_miss = (
        pd.Series(missing).rolling(win, center=True, min_periods=1).mean().to_numpy() * 100.0
    )
    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(13, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 0.9]}
    )
    ax_a.fill_between(times_min, 0, rolling_miss, color="#CC79A7", alpha=0.45)
    ax_a.plot(
        times_min,
        rolling_miss,
        color="#882255",
        linewidth=1.0,
        label="60 s rolling missingness (%)",
    )
    ax_a.axhline(
        ball["missing_pct"],
        color="#333333",
        linestyle="--",
        linewidth=1.0,
        label=f"Match mean ({ball['missing_pct']:.2f}%)",
    )
    ax_a.axvline(period_boundary_min, color="black", linewidth=1.2, alpha=0.75)
    ax_a.set_ylim(0, 102)
    ax_a.set_ylabel("Missing ball (%)")
    ax_a.set_title("Metrica Game 1: Ball Observation Missingness Over Match Time")
    ax_a.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Bottom panel: actual missing intervals as vertical bars shaded by broad cause category
    ctx_df = ball["contexts_df"]
    cat_colors = {
        "After BALL OUT": "#0072B2",
        "Preceding SET PIECE": "#009E73",
        "After SHOT (out/goal)": "#D55E00",
        "After FAULT/CARD": "#E69F00",
        "Post-final-event tail (after last event)": "#444444",
    }
    used_labels: set[str] = set()
    for _, row in ctx_df.iterrows():
        cat = row["context_category"]
        if cat in cat_colors:
            c = cat_colors[cat]
            lbl = cat
        else:
            c = "#999999"
            lbl = "Other / open-play / transition"
        t0 = row["start_time_s"] / 60.0
        w = max(row["duration_s"] / 60.0, 0.03)
        ax_b.barh(
            0,
            w,
            left=t0,
            height=0.8,
            color=c,
            edgecolor="none",
            label=lbl if lbl not in used_labels else None,
        )
        used_labels.add(lbl)
    ax_b.axvline(period_boundary_min, color="black", linewidth=1.2, alpha=0.75)
    ax_b.set_yticks([])
    ax_b.set_ylim(-0.5, 0.5)
    ax_b.set_xlim(0, times_min[-1])
    ax_b.set_xlabel("Match tracking time (minutes)")
    ax_b.set_ylabel("Gaps")
    ax_b.set_title(
        "Individual Missing-Ball Intervals Colored by Nearest Preceding Event Category",
        fontsize=10.5,
    )
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, fontsize=8, frameon=True)
    fig.tight_layout()
    p3 = out_dir / "03_ball_missingness_overview.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Missing ball interval duration distributions
    durs = ball["missing_durations_s"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    log_bins = np.logspace(np.log10(0.03), np.log10(durs.max() * 1.15), 26)
    counts_h, _, _ = ax_l.hist(
        durs, bins=log_bins, color="#0072B2", edgecolor="white", linewidth=0.6, alpha=0.88
    )
    assert int(counts_h.sum()) == len(durs), (
        f"Histogram dropped bins: {counts_h.sum()} vs {len(durs)}"
    )
    ax_l.set_xscale("log")
    ax_l.axvline(
        ball["median_duration_s"],
        color="#D55E00",
        linestyle="--",
        linewidth=1.3,
        label=f"Median = {ball['median_duration_s']:.2f} s",
    )
    ax_l.axvline(
        ball["mean_duration_s"],
        color="#009E73",
        linestyle="-.",
        linewidth=1.3,
        label=f"Mean = {ball['mean_duration_s']:.2f} s",
    )
    ax_l.set_xlabel("Missing interval duration (s, log scale)")
    ax_l.set_ylabel("Number of intervals")
    ax_l.set_title(f"Missing-Ball Interval Durations (n = {len(durs)})")
    ax_l.legend(fontsize=8.5, frameon=True)

    # Right panel: share of total missing frames by duration bin
    bin_labels = list(ball["duration_bins"].keys())
    pct_frames = [ball["duration_bins"][k]["pct_of_missing_frames"] for k in bin_labels]
    counts_lbl = [ball["duration_bins"][k]["intervals"] for k in bin_labels]
    bars = ax_r.bar(bin_labels, pct_frames, color="#CC79A7", edgecolor="#555555", linewidth=0.5)
    for b, cnt, pct in zip(bars, counts_lbl, pct_frames, strict=True):
        ax_r.text(
            b.get_x() + b.get_width() / 2,
            pct + 0.8,
            f"{pct:.1f}%\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax_r.set_ylim(0, max(pct_frames) * 1.25)
    ax_r.set_ylabel("Share of total missing frames (%)")
    ax_r.set_xlabel("Duration bin")
    ax_r.set_title("Contribution to Total Missing Ball Frames (56,755 frames)")
    ax_r.tick_params(axis="x", rotation=28)
    fig.tight_layout()
    p4 = out_dir / "04_ball_missing_interval_durations.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Coordinate distributions and out-of-bound violations
    fig, (ax_p, ax_o) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    rect = mpatches.Rectangle(
        (0, 0),
        1,
        1,
        fill=False,
        edgecolor="black",
        linewidth=1.6,
        zorder=4,
        label="Nominal pitch [0,1]×[0,1]",
    )
    ax_p.add_patch(rect)
    ax_p.plot([0.5, 0.5], [0, 1], color="black", linewidth=0.8, alpha=0.5, zorder=2)

    # Downsample player OOB points deterministically if large, just for readability
    rng = np.random.default_rng(0)
    for arr, color, lbl, marker, sz in [
        (
            oob["home_oob_coords"],
            "#0072B2",
            f"Home player OOB (n={len(oob['home_oob_coords']):,})",
            ".",
            6,
        ),
        (
            oob["away_oob_coords"],
            "#D55E00",
            f"Away player OOB (n={len(oob['away_oob_coords']):,})",
            ".",
            6,
        ),
        (
            oob["ball_oob_coords"],
            "#009E73",
            f"Ball OOB (n={len(oob['ball_oob_coords']):,})",
            "x",
            10,
        ),
    ]:
        if len(arr) > 4000:
            sel = rng.choice(len(arr), size=4000, replace=False)
            plot_arr = arr[sel]
        else:
            plot_arr = arr
        ax_p.scatter(
            plot_arr[:, 0],
            plot_arr[:, 1],
            s=sz,
            color=color,
            alpha=0.35,
            marker=marker,
            label=lbl,
            zorder=3,
        )

    ax_p.set_xlim(-0.07, 1.08)
    ax_p.set_ylim(1.08, -0.07)  # top-left origin per Metrica docs
    ax_p.set_xlabel("Normalized x (origin left)")
    ax_p.set_ylabel("Normalized y (origin top, positive down)")
    ax_p.set_title(
        "Locations of Out-of-Bounds Observations\n(player points subsampled to 4,000/team for display)"
    )
    ax_p.legend(loc="center", fontsize=8, frameon=True, framealpha=0.92)
    ax_p.set_aspect("equal", adjustable="box")

    # Right panel: overshoot magnitude histogram highlighting exact +/-0.05 clamping
    p_over = (
        oob["overshoot_df"].loc[oob["overshoot_df"]["entity"] == "Player", "overshoot"].to_numpy()
    )
    b_over = (
        oob["overshoot_df"].loc[oob["overshoot_df"]["entity"] == "Ball", "overshoot"].to_numpy()
    )
    hist_bins = np.linspace(0, 0.062, 32)
    ax_o.hist(
        p_over,
        bins=hist_bins,
        color="#0072B2",
        alpha=0.65,
        label=f"Player-frames (n={len(p_over):,})",
    )
    ax_o.hist(
        b_over,
        bins=hist_bins,
        color="#009E73",
        alpha=0.75,
        label=f"Ball frames (n={len(b_over):,})",
    )
    ax_o.axvline(
        0.05, color="#D55E00", linestyle="--", linewidth=1.3, label="0.05 norm (player clamp?)"
    )
    ax_o.set_xlabel("Max boundary overshoot beyond [0, 1] (normalized units)")
    ax_o.set_ylabel("Count (log scale)")
    ax_o.set_yscale("log")
    ax_o.set_title("Boundary Overshoot Magnitude Distribution")
    ax_o.legend(loc="upper right", fontsize=8.2, frameon=True)
    fig.tight_layout()
    p5 = out_dir / "05_coordinate_distributions_and_oob.png"
    fig.savefig(p5, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    return saved


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def build_report(
    checksums: list[dict[str, Any]],
    raw_formats: dict[str, dict[str, Any]],
    home_players_df: pd.DataFrame,
    away_players_df: pd.DataFrame,
    sub_pairs: list[dict[str, Any]],
    home_counts: dict[str, Any],
    away_counts: dict[str, Any],
    ball: dict[str, Any],
    oob: dict[str, Any],
    sync: dict[str, Any],
    mem: dict[str, Any],
    figures: list[Path],
    load_times: dict[str, float],
) -> str:
    """Format all measured results and clearly separated interpretations as Markdown."""
    lines: list[str] = []
    add = lines.append

    add("# Metrica Sports Sample Game 1 — Detailed Data Quality Audit")
    add("")
    add("- Command: `.venv/bin/python scripts/audit_metrica_detailed.py`")
    add(
        f"- Environment: `{platform.platform()}`, Python `{sys.version.split()[0]}`, "
        f"NumPy `{np.__version__}`, pandas `{pd.__version__}`, matplotlib `{matplotlib.__version__}`"
    )
    add(
        "- Provider docs verified: normalized `[0, 1]` pitch coordinates, origin `(0, 0)` top-left, "
        "`(1, 1)` bottom-right, `(0.5, 0.5)` kickoff center spot, documented physical pitch "
        "`105 × 68 m` ([metrica-sports/sample-data](https://github.com/metrica-sports/sample-data)). "
        "Note: provider docs do not explicitly state whether out-of-bounds tracking coordinates are valid "
        "off-pitch positions or specify a clipping bound."
    )
    add(
        "- Raw data policy: read-only inspection; no modifications, clipping, interpolation, or filtering applied."
    )
    add("")

    # 1. File provenance & structure
    add("## 1. File Integrity, Format, and Raw Structure (Measured)")
    add("")
    add(
        _md_table(
            ["File", "Bytes", "Size Match", "SHA-256 Match", "BOM", "Line Ending", "Read Time (s)"],
            [
                [
                    c["file"],
                    f"{c['actual_bytes']:,}",
                    c["size_match"],
                    c["sha256_match"],
                    raw_formats[c["file"]]["has_utf8_bom"],
                    raw_formats[c["file"]]["line_ending"],
                    f"{load_times[c['file']]:.3f}",
                ]
                for c in checksums
            ],
        )
    )
    add("")
    add("### Header structure")
    add("")
    for fname in (
        "Sample_Game_1_RawTrackingData_Home_Team.csv",
        "Sample_Game_1_RawTrackingData_Away_Team.csv",
    ):
        rf = raw_formats[fname]
        add(
            f"- **`{fname}`**: 3 header rows of lengths {rf['header_lengths']}; first data row length {rf['first_data_row_len']}."
        )
        add(f"  - Row 1 (team): `{rf['headers'][0][:9]} ... {rf['headers'][0][-4:]}`")
        add(f"  - Row 2 (jersey): `{rf['headers'][1][:9]} ... {rf['headers'][1][-4:]}`")
        add(f"  - Row 3 (label): `{rf['headers'][2][:9]} ... {rf['headers'][2][-4:]}`")
    erf = raw_formats["Sample_Game_1_RawEventsData.csv"]
    add(
        f"- **`Sample_Game_1_RawEventsData.csv`**: 1 header row of length {erf['header_lengths'][0]}: `{erf['headers'][0]}`."
    )
    add(
        "- Tracking column pairs: `(x, y)` share the player/ball label in column `i` and empty string `''` in column `i+1`."
    )
    add(
        "- Player IDs in tracking are unique across teams: Home uses `Player1`–`Player14` (starting order puts GK `Player11` first); Away uses `Player15`–`Player28` (starting order puts GK `Player25` first)."
    )
    add(
        "- Event file uses identical `PlayerN` strings for `From` and `To` columns; `Team` is `'Home'` or `'Away'`."
    )
    add("")

    # 2. Temporal, coordinate & event synchronization
    add("## 2. Temporal Indexing, Orientation, and Home/Away/Event Alignment (Measured)")
    add("")
    add(
        f"- Frame ID range: `{sync['frame_min']}` to `{sync['frame_max']}` (1-indexed, contiguous)."
    )
    add(f"- Frame step distribution (Home & Away): `{sync['frame_diff_counts']}`.")
    add(
        f"- Timestamp step distribution (`Time [s]`): `{sync['time_diff_counts']}` (constant 25 Hz, Δt = 0.04 s)."
    )
    add(f"- Max `|Time [s] - Frame × 0.04|`: `{sync['max_time_formula_err_s']:.3e} s`.")
    add(
        f"- Duplicate frame IDs: Home = {sync['duplicate_frame_ids_home']}, Away = {sync['duplicate_frame_ids_away']}."
    )
    add(f"- Home vs Away `(Period, Frame, Time [s])` keys identical: `{sync['keys_equal']}`.")
    add(
        f"- Home vs Away ball NaN mask identical: `{sync['ball_nan_mask_equal']}`; values exact-equal: `{sync['ball_exact_equal']}`; max |diff| on observed frames: `{sync['ball_max_abs_diff']}`."
    )
    add("")
    add("### Match periods")
    add("")
    add(
        _md_table(
            [
                "Period",
                "Frames",
                "Start Frame",
                "End Frame",
                "Start Time [s]",
                "End Time [s]",
                "Duration (min)",
                "Missing Frame IDs",
            ],
            [
                [
                    r["period"],
                    f"{r['n_frames']:,}",
                    r["start_frame"],
                    r["end_frame"],
                    f"{r['start_time_s']:.2f}",
                    f"{r['end_time_s']:.2f}",
                    f"{r['duration_min']:.2f}",
                    r["missing_frame_ids"],
                ]
                for r in sync["period_rows"]
            ],
        )
    )
    add("")
    for tr in sync["transitions"]:
        add(
            f"- Period transition `{tr['from_period']} → {tr['to_period']}`: "
            f"last frame `{tr['last_frame_prev']}` (`{tr['last_time_prev_s']:.2f} s`) → "
            f"first frame `{tr['first_frame_next']}` (`{tr['first_time_next_s']:.2f} s`), "
            f"frame step `{tr['frame_step']}`, time step `{tr['time_step_s']:.2f} s` (halftime clock jump removed)."
        )
    add("")
    add("### Observed goalkeeper x-means by period (for orientation inference)")
    add("")
    for k, v in sync["gk_orientation"].items():
        add(f"- `{k}`: `{v:.4f}`")
    add("")
    add("### Kickoff events")
    add("")
    add(
        _md_table(
            [
                "Period",
                "Team",
                "Start Frame",
                "Start Time [s]",
                "End Frame",
                "From",
                "Start X",
                "Start Y",
            ],
            [
                [
                    k["Period"],
                    k["Team"],
                    k["Start Frame"],
                    k["Start Time [s]"],
                    k["End Frame"],
                    k["From"],
                    k["Start X"],
                    k["Start Y"],
                ]
                for k in sync["kickoffs"]
            ],
        )
    )
    add("")
    add("### Event-to-tracking consistency")
    add("")
    add(f"- Explicit substitution events in events CSV: `{sync['explicit_substitution_events']}`.")
    add(f"- Events with `Start Frame == 0`: `{sync['zero_start_events']}`.")
    add(
        f"- Events with `End Frame == 0`: `{len(sync['zero_end_events'])}`: `{sync['zero_end_events']}`."
    )
    add(
        f"- Events with `End Frame < Start Frame` (excluding `End Frame == 0`): `{sync['end_lt_start_count']}`."
    )
    add(f"- Events with `End Frame == Start Frame`: `{sync['end_eq_start_count']}`.")
    add(
        f"- Period mismatches (Event `Period` vs Tracking `Period`): start = `{sync['start_period_mismatch_count']}`, nonzero end = `{sync['end_period_mismatch_count']}`."
    )
    add(
        f"- Max timestamp mismatch: start = `{sync['max_start_time_err_s']:.3e} s`, nonzero end = `{sync['max_end_time_err_s']:.3e} s`."
    )
    add(f"- Duplicate `(Period, Start Frame, Type, From)` event rows: `{sync['dup_event_keys']}`.")
    add(f"- Event player IDs absent from tracking headers: `{sync['unknown_ev_players']}`.")
    add(f"- Tracking player IDs absent from event `From`/`To`: `{sync['tracking_not_in_ev']}`.")
    add(
        f"- Event `From` player missing tracking coord at `Start Frame`: `{sync['missing_from_at_start']}`."
    )
    add(
        f"- Event `To` player missing tracking coord at `End Frame`: `{sync['missing_to_at_end']}`."
    )
    add(
        f"- Event Start `(X, Y)` vs Tracking `Ball (x, y)` at `Start Frame` "
        f"(n = {sync['ev_start_vs_ball_compared']}): exact zero diff = `{sync['ev_start_vs_ball_exact_zero']}`, "
        f"median dist = `{sync['ev_start_vs_ball_median_norm']:.5f}` norm (`{sync['ev_start_vs_ball_median_m']:.2f} m`*), "
        f"p95 = `{sync['ev_start_vs_ball_p95_norm']:.5f}` norm, max = `{sync['ev_start_vs_ball_max_norm']:.5f}` norm (`{sync['ev_start_vs_ball_max_m']:.2f} m`*). "
    )
    add(
        f"- Event End `(X, Y)` vs Tracking `Ball (x, y)` at `End Frame` "
        f"(n = {sync['ev_end_vs_ball_compared']}): exact zero diff = `{sync['ev_end_vs_ball_exact_zero']}`, "
        f"median dist = `{sync['ev_end_vs_ball_median_norm']:.5f}` norm (`{sync['ev_end_vs_ball_median_m']:.2f} m`*), "
        f"p95 = `{sync['ev_end_vs_ball_p95_norm']:.5f}` norm, max = `{sync['ev_end_vs_ball_max_norm']:.5f}` norm (`{sync['ev_end_vs_ball_max_m']:.2f} m`*). "
        "*Meter values assume documented 105 × 68 m pitch."
    )
    add("")

    # 3. Anomaly 1: Player identities & substitutions
    add("## 3. Anomaly 1 — Player Identities and Substitutions (Measured)")
    add("")
    for team_label, pdf in [("Home", home_players_df), ("Away", away_players_df)]:
        add(f"### {team_label} team players")
        add("")
        add(
            _md_table(
                [
                    "Player",
                    "Jersey",
                    "First Frame (P)",
                    "Last Frame (P)",
                    "Observed Frames",
                    "Observed %",
                    "Missing in Span",
                    "Partial Coord",
                    "Intervals",
                ],
                [
                    [
                        r["player_id"],
                        r["jersey"],
                        f"{r['first_frame']} (P{r['first_period']})",
                        f"{r['last_frame']} (P{r['last_period']})",
                        f"{r['observed_frames']:,}",
                        f"{r['observed_pct']:.2f}%",
                        r["missing_within_span"],
                        r["partial_coord_frames"],
                        r["num_intervals"],
                    ]
                    for _, r in pdf.iterrows()
                ],
            )
        )
        add("")
    add("### Candidate substitution boundaries (inferred from complementary observation spans)")
    add("")
    add(
        _md_table(
            [
                "Team",
                "Out Player",
                "Out Last Frame (Time)",
                "In Player",
                "In First Frame (Time)",
                "Period",
                "Frame Δ (in−out)",
                "Overlap",
                "Gap",
            ],
            [
                [
                    s["team"],
                    f"{s['out_player']} (#{s['out_jersey']})",
                    f"{s['out_last_frame']} ({s['out_last_time_s']:.2f} s)",
                    f"{s['in_player']} (#{s['in_jersey']})",
                    f"{s['in_first_frame']} ({s['in_first_time_s']:.2f} s)",
                    f"P{s['period']}",
                    s["frame_delta_in_minus_out"],
                    s["overlap_frames"],
                    s["gap_frames"],
                ]
                for s in sub_pairs
            ],
        )
    )
    add("")
    add(
        "Every one of the 28 players has **exactly 1** continuous observation interval and **0** missing frames within its observed span. No explicit substitution events exist in the events CSV."
    )
    add("")

    # 4. Anomaly 2: Unusual player counts
    add("## 4. Anomaly 2 — Unusual Player Counts per Frame (Measured)")
    add("")
    for info in (home_counts, away_counts):
        dist_str = ", ".join(
            f"{k}: {v['frames']:,} ({v['pct']:.5f}%)" for k, v in info["distribution"].items()
        )
        add(f"- **{info['team']}** complete player pairs per frame: {dist_str}.")
        add(
            f"  - Frames with `< 11` players: `{info['distribution'].get(10, {}).get('frames', 0)}` (none for any count < 11)."
        )
        add(
            f"  - Frames with `> 11` players: `{sum(v['frames'] for k, v in info['distribution'].items() if k > 11)}` ({len(info['unusual_intervals'])} interval(s))."
        )
    add("")
    add("### All intervals with player count ≠ 11")
    add("")
    unusual_rows = []
    for info in (home_counts, away_counts):
        for iv in info["unusual_intervals"]:
            pos_note = ""
            if iv["overlap_positions"]:
                op = iv["overlap_positions"][0]
                pos_note = (
                    f"out=({op['out_xy'][0]:.4f}, {op['out_xy'][1]:.4f}), "
                    f"in=({op['in_xy'][0]:.4f}, {op['in_xy'][1]:.4f}), "
                    f"exact_eq={op['exact_xy_equal']}, "
                    f"sep={op['dist_norm']:.4f} norm ({op['dist_m_assumed_105x68']:.1f} m*)"
                )
            ev_summary = "; ".join(
                f"f={e['Start Frame']} {e['Type']}/{e['Subtype']}"
                for e in iv["nearby_events_pm10s"][:4]
            )
            unusual_rows.append(
                [
                    info["team"],
                    f"P{iv['period']}",
                    iv["start_frame"],
                    f"{iv['start_time_s']:.2f} s",
                    iv["length_frames"],
                    f"{', '.join(iv['exiting_player'])} → {', '.join(iv['entering_player'])}",
                    iv["ball_missing_all_frames"],
                    pos_note,
                    ev_summary or "(none)",
                ]
            )
    add(
        _md_table(
            [
                "Team",
                "Period",
                "Frame",
                "Time",
                "Len (fr)",
                "Transition",
                "Ball Missing",
                "Overlap Coords & Separation",
                "Nearby Events (±10 s)",
            ],
            unusual_rows,
        )
    )
    add("")

    # 5. Anomaly 3: Missing ball observations
    add("## 5. Anomaly 3 — Missing Ball Observations (Measured)")
    add("")
    add(f"- Total frames: `{ball['total_frames']:,}`.")
    add(f"- Observed ball pairs: `{ball['observed_frames']:,}` ({100 - ball['missing_pct']:.2f}%).")
    add(f"- Missing ball pairs: `{ball['missing_frames']:,}` ({ball['missing_pct']:.2f}%).")
    add(f"- Partial ball coordinates (only x or only y): `{ball['partial_coord_frames']}`.")
    add(
        f"- Consecutive missing intervals: `{ball['num_missing_intervals']}` (observed intervals: `{ball['num_observed_intervals']}`)."
    )
    add(
        f"- Missing interval duration: mean = `{ball['mean_duration_s']:.2f} s`, std = `{ball['std_duration_s']:.2f} s`, median = `{ball['median_duration_s']:.2f} s`, min = `{ball['min_duration_s']:.2f} s` (`{ball['min_frames']}` fr), max = `{ball['max_duration_s']:.2f} s` (`{ball['max_frames']:,}` fr)."
    )
    pct_str = ", ".join(f"{k}: {v:.2f} s" for k, v in ball["percentiles_s"].items())
    add(f"- Missing interval duration percentiles: {pct_str}.")
    add(
        f"- Frames after last event end frame (`{ball['last_event_end_frame']}`): `{ball['tail_total_frames']:,}` total, `{ball['tail_missing_frames']:,}` ball-missing."
    )
    add("")
    add("### Per-period ball missingness")
    add("")
    add(
        _md_table(
            [
                "Period",
                "Total Frames",
                "Missing Frames",
                "Missing %",
                "Intervals Starting",
                "Intervals Spanning",
            ],
            [
                [
                    f"P{p}",
                    f"{d['total_frames']:,}",
                    f"{d['missing_frames']:,}",
                    f"{d['missing_pct']:.2f}%",
                    d["intervals_starting_in_period"],
                    d["intervals_spanning_period"],
                ]
                for p, d in ball["per_period"].items()
            ],
        )
    )
    add("")
    add("### Missing-ball interval duration bins")
    add("")
    add(
        _md_table(
            ["Duration Bin", "Intervals", "Total Missing Frames", "% of Missing Frames"],
            [
                [
                    lbl,
                    d["intervals"],
                    f"{d['total_frames']:,}",
                    f"{d['pct_of_missing_frames']:.2f}%",
                ]
                for lbl, d in ball["duration_bins"].items()
            ],
        )
    )
    add("")
    add("### Missing-ball intervals grouped by nearest event context")
    add("")
    add(
        _md_table(
            [
                "Context Category",
                "Intervals",
                "Total Frames",
                "% of Missing Frames",
                "Median Dur (s)",
                "Max Dur (s)",
            ],
            [
                [
                    r["context_category"],
                    int(r["intervals"]),
                    f"{int(r['total_frames']):,}",
                    f"{r['pct_of_missing_frames']:.2f}%",
                    f"{r['median_duration_s']:.2f}",
                    f"{r['max_duration_s']:.2f}",
                ]
                for _, r in ball["category_summary"].iterrows()
            ],
        )
    )
    add("")
    add("### Ball missingness at event Start/End frames by event Type")
    add("")
    add(
        _md_table(
            ["Event Type", "Total Events", "Ball Missing at Start", "Ball Missing at End"],
            [
                [
                    r["Type"],
                    int(r["total_events"]),
                    int(r["ball_missing_at_start"]),
                    int(r["ball_missing_at_end"]),
                ]
                for _, r in ball["event_ball_missing_by_type"].iterrows()
            ],
        )
    )
    add("")
    if ball["cross_period_intervals"]:
        add("### Period-crossing missing-ball interval(s)")
        add("")
        for cp in ball["cross_period_intervals"]:
            add(
                f"- Frames `{cp['start_frame']}` (P{cp['start_period']}, {cp['start_time_s']:.2f} s) → "
                f"`{cp['end_frame']}` (P{cp['end_period']}, {cp['end_time_s']:.2f} s), "
                f"`{cp['length_frames']:,}` frames (`{cp['duration_s']:.2f} s`), "
                f"preceded by `{cp['prec_type']}/{cp['prec_subtype']}` (f={cp['prec_start_frame']}), "
                f"followed by `{cp['foll_type']}/{cp['foll_subtype']}` (f={cp['foll_start_frame']})."
            )
        add("")

    # 6. Anomaly 4: Out-of-bound coordinates
    add("## 6. Anomaly 4 — Out-of-Bound Coordinates Outside [0, 1] (Measured)")
    add("")
    add(
        f"- Players with ≥1 out-of-bounds frame: Home `{oob['home_players_affected']}/14`, Away `{oob['away_players_affected']}/14` (`{oob['home_players_affected'] + oob['away_players_affected']}/28`)."
    )
    add(f"- Total out-of-bounds player-frame observations: `{oob['total_player_frame_oob']:,}`.")
    add(
        f"- Frames with ≥1 player out of bounds: Home `{oob['any_home_oob_frames']:,}`, Away `{oob['any_away_oob_frames']:,}`, either team `{oob['any_player_oob_frames']:,}` ({oob['any_player_oob_frames'] / mem['n_frames'] * 100:.2f}%)."
    )
    add(
        f"- Frames with ball out of bounds: `{oob['ball_oob_frames']:,}` ({oob['ball_oob_pct_of_observed']:.2f}% of observed ball frames), across `{oob['ball_oob_intervals_count']}` intervals (median `{oob['ball_oob_median_interval_s']:.2f} s`, max `{oob['ball_oob_max_interval_s']:.2f} s`)."
    )
    add(
        f"- Ball directional counts: `x<0`: {oob['ball_x_lt0']}, `x>1`: {oob['ball_x_gt1']}, `y<0`: {oob['ball_y_lt0']}, `y>1`: {oob['ball_y_gt1']}."
    )
    add(
        f"- Ball observed ranges: `x ∈ [{oob['ball_min_x']:.5f}, {oob['ball_max_x']:.5f}]`, `y ∈ [{oob['ball_min_y']:.5f}, {oob['ball_max_y']:.5f}]`; max overshoot `dx={oob['ball_max_x_overshoot_norm']:.5f}` ({oob['ball_max_x_overshoot_norm'] * PITCH_LENGTH_M:.2f} m*), `dy={oob['ball_max_y_overshoot_norm']:.5f}` ({oob['ball_max_y_overshoot_norm'] * PITCH_WIDTH_M:.2f} m*)."
    )
    add(
        f"- Frames with any entity (player or ball) out of bounds: `{oob['any_entity_oob_frames']:,}` ({oob['any_entity_oob_frames'] / mem['n_frames'] * 100:.2f}%)."
    )
    add(
        f"- **Exact `y = -0.05` or `y = 1.05` player-frame occurrences**: `y = -0.05`: `{oob['player_exact_y_neg005']}`, `y = 1.05`: `{oob['player_exact_y_pos105']}` (total `{oob['player_exact_y_neg005'] + oob['player_exact_y_pos105']}`)."
    )
    add(
        f"- Events CSV out-of-bounds: Start `(X,Y)` = `{oob['events_start_oob_count']}` (x ∈ {oob['ev_start_x_range']}, y ∈ {oob['ev_start_y_range']}); End `(X,Y)` = `{oob['events_end_oob_count']}` (x ∈ {oob['ev_end_x_range']}, y ∈ {oob['ev_end_y_range']})."
    )
    add("")
    add("### Overshoot magnitude distribution (max violation per entity-frame)")
    add("")
    bins_order = list(oob["overshoot_summary"]["Player"].keys())
    add(
        _md_table(
            ["Entity"] + bins_order,
            [
                [name] + [oob["overshoot_summary"][name][b] for b in bins_order]
                for name in ("Player", "Ball")
            ],
        )
    )
    add("")
    add("### Top event types associated with Ball OOB intervals (within ±2 s)")
    add("")
    add(
        _md_table(
            ["Event Label", "Ball OOB Intervals"],
            [[k, v] for k, v in list(oob["ball_oob_event_counts"].items())[:12]],
        )
    )
    add("")
    add("### Per-player out-of-bounds summary (top 12 by frame count)")
    add("")
    top_oob = oob["entity_df"].sort_values("oob_frames", ascending=False).head(12)
    add(
        _md_table(
            [
                "Team",
                "Player",
                "OOB Frames",
                "x<0",
                "x>1",
                "y<0",
                "y>1",
                "Max Δx",
                "Max Δy",
                "Exact ±0.05 y",
            ],
            [
                [
                    r["team"],
                    r["entity"],
                    f"{r['oob_frames']:,}",
                    r["x_lt0"],
                    r["x_gt1"],
                    r["y_lt0"],
                    r["y_gt1"],
                    f"{r['max_x_overshoot_norm']:.5f}",
                    f"{r['max_y_overshoot_norm']:.5f}",
                    r["exact_pm005_y"],
                ]
                for _, r in top_oob.iterrows()
            ],
        )
    )
    add("")
    add("### Event CSV out-of-bounds counts by Type")
    add("")
    add(f"- Start `(X,Y)` OOB by Type: `{oob['events_start_oob_by_type']}`.")
    add(f"- End `(X,Y)` OOB by Type: `{oob['events_end_oob_by_type']}`.")
    add(
        f"- Tracking ball OOB at event Start Frame by Type: `{oob['events_with_ball_oob_at_start']}`."
    )
    add("")

    # 7. Computational requirements
    add("## 7. Computational and Memory Requirements")
    add("")
    add("### Measured for Metrica Game 1 (`T = 145,006` frames, `N = 28` player slots)")
    add("")
    mb = mem["measured_bytes"]
    eb = mem["estimated_bytes_from_10k_sample"]
    add(
        _md_table(
            ["Representation", "Memory (MiB)", "Method"],
            [
                [
                    "Raw CSVs on disk (all 3 files)",
                    f"{_to_mib(mem['disk_bytes']['total_raw_csv']):.2f}",
                    "Measured (`stat`)",
                ],
                [
                    "Home wide DataFrame (pandas)",
                    f"{_to_mib(mb['home_wide_df']):.2f}",
                    "Measured (`deep=True`)",
                ],
                [
                    "Away wide DataFrame (pandas)",
                    f"{_to_mib(mb['away_wide_df']):.2f}",
                    "Measured (`deep=True`)",
                ],
                [
                    "Home + Away wide DataFrames (sum)",
                    f"{_to_mib(mb['home_plus_away_wide_df']):.2f}",
                    "Measured (`deep=True`)",
                ],
                [
                    "Combined wide DataFrame (dedup keys/ball)",
                    f"{_to_mib(mb['combined_wide_df']):.2f}",
                    "Measured (`deep=True`)",
                ],
                [
                    "Events DataFrame (1,745 rows)",
                    f"{_to_mib(mb['events_df']):.3f}",
                    "Measured (`deep=True`)",
                ],
                [
                    "Dense NumPy `float64` + masks + metadata",
                    f"{_to_mib(mb['dense_numpy_f64_with_masks']):.2f}",
                    "Measured (`.nbytes`)",
                ],
                [
                    "Dense NumPy `float32` + masks + metadata",
                    f"{_to_mib(mb['dense_numpy_f32_with_masks']):.2f}",
                    "Measured (`.nbytes`)",
                ],
                [
                    "Long-format all slots (`4,060,168` rows, naive str)",
                    f"{_to_mib(eb['long_all_slots_naive_str']):.1f}",
                    "Estimated from 10k-row sample",
                ],
                [
                    "Long-format all slots (`4,060,168` rows, cat + f32)",
                    f"{_to_mib(eb['long_all_slots_cat_f32']):.1f}",
                    "Estimated from 10k-row sample",
                ],
                [
                    "Long-format observed only (`3,190,138` rows, naive str)",
                    f"{_to_mib(eb['long_observed_only_naive_str']):.1f}",
                    "Estimated from 10k-row sample",
                ],
                [
                    "Long-format observed only (`3,190,138` rows, cat + f32)",
                    f"{_to_mib(eb['long_observed_only_cat_f32']):.1f}",
                    "Estimated from 10k-row sample",
                ],
            ],
        )
    )
    add("")
    add(
        "### Estimated RAM scaling to multiple matches (analytical linear extrapolation, *estimates*)"
    )
    add("")
    add(
        _md_table(
            [
                "Matches (Scale)",
                "Dense NumPy f64 (GiB)",
                "Dense NumPy f32 (GiB)",
                "Combined Wide DF (GiB)",
                "Long All-Slots cat+f32 (GiB)",
                "Long Observed naive str (GiB)",
            ],
            [
                [
                    label,
                    f"{_to_mib(mb['dense_numpy_f64_with_masks']) * k / 1024:.2f}",
                    f"{_to_mib(mb['dense_numpy_f32_with_masks']) * k / 1024:.2f}",
                    f"{_to_mib(mb['combined_wide_df']) * k / 1024:.2f}",
                    f"{_to_mib(eb['long_all_slots_cat_f32']) * k / 1024:.2f}",
                    f"{_to_mib(eb['long_observed_only_naive_str']) * k / 1024:.2f}",
                ]
                for label, k in [
                    ("10 matches", 10),
                    ("100 matches", 100),
                    ("380 matches (1 league season)", 380),
                ]
            ],
        )
    )
    add("")
    add(
        "*(Note: scaling assumes constant match duration/slots similar to Metrica Game 1 at 25 Hz; 10 Hz broadcast tracking uses ~0.4× the frames per match, while larger squads increase slot count.)*"
    )
    add("")

    # 8. Diagnostic Figures
    add("## 8. Diagnostic Figures")
    add("")
    for fp in figures:
        rel = f"../figures/data_quality/{fp.name}"
        add(f"- [`{fp.name}`]({rel})")
    add("")

    # 9. Interpretations & Caveats (clearly separated!)
    add("## 9. Interpretations, Hypotheses, and Limitations (Not Directly Measured)")
    add("")
    add(
        "1. **Substitutions and participation:** Because every player has exactly 1 uninterrupted observation span and complementary `(out_last_frame, in_first_frame)` pairs align at 3 timestamps per team, the 6 transition pairs are *strongly consistent with* 3 substitutions per team. However, because the events CSV contains **no explicit substitution events**, true official substitution timestamps and injury/bench intervals remain *unconfirmed metadata* unless verified against external match logs or broadcast video."
    )
    add(
        "2. **12-player overlap frames:** All 6 frames with 12 complete player pairs per team (3 Home, 3 Away) are **single-frame (0.04 s) overlaps** located at the exact boundary of complementary entering/exiting pairs, with **bit-for-bit identical `(x, y)` coordinates** (`exact_eq=True`, `sep = 0.0000`) clustered near the halfway-line bottom touchline (`x ∈ [0.4944, 0.5056]`, `y ∈ [0.9664, 1.0019]`). This strongly indicates a tracking-export handoff artifact (inclusive start/end frames at the substitution zone) rather than an extra player on the pitch or a mid-play tracking glitch. It should be **flagged in metadata** rather than silently dropped or assumed to be a universal rule across providers."
    )
    add(
        "3. **Missing ball observations:** Ball missingness (39.14%) is strongly **structured (missing-not-at-random)** rather than uniform random dropout. Long gaps align with stoppages (`BALL OUT`, `SHOT` out/goal, `SET PIECE`, `FAULT/CARD`, halftime transition, and post-`END HALF` tail). Consequently, synthetic uniform random masking will systematically underestimate difficulty compared with real stoppage/visibility missingness."
    )
    add(
        "4. **Out-of-bounds coordinates:** Many player and ball coordinates outside `[0, 1]` are physically plausible off-pitch positions (players standing behind touchlines for throw-ins/corners or running past goal lines after shots/chases). Crucially, player `y` coordinates exhibit **exact saturation at `-0.05` and `1.05`** (±3.4 m if 68 m pitch width), which strongly indicates provider-side clipping/bounding in the y-axis for players; the ball exceeds `[0, 1]` up to `1.05996` in x without hitting a clean `±0.05` clamp. Coordinates must **not** be clipped to `[0, 1]` in the canonical representation."
    )
    add(
        "5. **Event-tracking synchronization and `End Frame == 0`:** Frame/time keys are strictly aligned at 25 Hz across Home, Away, and Events. The single `End Frame == 0` record is Row 0 (`KICK OFF`, `Start Frame = 1`, `End Time = 0.0`), consistent with a sentinel value meaning 'no end frame / instantaneous event' rather than a corrupt timestamp. Median Event-vs-Tracking ball discrepancy is small (~0.40 m*), but rare large outliers (up to `0.79161` norm / ~83 m* on `RECOVERY` / `GOAL KICK` events) indicate human event-tagging position or frame-timing discrepancies relative to optical ball tracking and must not be assumed to match identically."
    )
    add(
        "6. **Attacking direction:** Home GK `Player11` averages low `x` in Period 1 and high `x` in Period 2, while Away GK `Player25` shows the opposite. This *indicates* Home attacks left-to-right (`+x`) in Period 1 and right-to-left (`-x`) in Period 2, though attacking direction is **inferred** rather than explicitly stored in raw CSV headers."
    )
    add(
        "7. **Single-match scope:** All findings apply only to Metrica Sample Game 1. Do not generalize anomaly rates (39.14% ball missingness, 0% outfield player missingness within spans, exact 1-frame sub overlaps) to Metrica Games 2/3, SkillCorner, or broadcast CV tracking."
    )
    add("")

    return "\n".join(lines) + "\n"


def run_audit(write_outputs: bool = True) -> dict[str, Any]:
    """Execute the full Game 1 detailed audit and optionally write report and figures."""
    checksums = verify_manifest_checksums(DATA)
    raw_formats = {
        "Sample_Game_1_RawEventsData.csv": inspect_raw_csv_format(
            DATA / "Sample_Game_1_RawEventsData.csv", 1
        ),
        "Sample_Game_1_RawTrackingData_Home_Team.csv": inspect_raw_csv_format(
            DATA / "Sample_Game_1_RawTrackingData_Home_Team.csv", 3
        ),
        "Sample_Game_1_RawTrackingData_Away_Team.csv": inspect_raw_csv_format(
            DATA / "Sample_Game_1_RawTrackingData_Away_Team.csv", 3
        ),
    }

    load_times: dict[str, float] = {}
    t0 = time.perf_counter()
    home, home_headers = read_tracking(DATA / "Sample_Game_1_RawTrackingData_Home_Team.csv")
    load_times["Sample_Game_1_RawTrackingData_Home_Team.csv"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    away, away_headers = read_tracking(DATA / "Sample_Game_1_RawTrackingData_Away_Team.csv")
    load_times["Sample_Game_1_RawTrackingData_Away_Team.csv"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    events = pd.read_csv(DATA / "Sample_Game_1_RawEventsData.csv")
    load_times["Sample_Game_1_RawEventsData.csv"] = time.perf_counter() - t0

    home_players_df, home_intervals = analyze_players(home, home_headers, "Home")
    away_players_df, away_intervals = analyze_players(away, away_headers, "Away")
    sub_pairs = analyze_substitution_boundaries(
        home_players_df, "Home"
    ) + analyze_substitution_boundaries(away_players_df, "Away")
    home_counts = analyze_player_counts(home, home_headers, "Home", events)
    away_counts = analyze_player_counts(away, away_headers, "Away", events)
    ball = analyze_ball_missingness(home, events)
    oob = analyze_out_of_bounds(home, home_headers, away, away_headers, events)
    sync = analyze_temporal_and_event_consistency(home, home_headers, away, away_headers, events)
    mem = measure_memory_and_load_times(
        home,
        home_headers,
        away,
        away_headers,
        events,
        DATA / "Sample_Game_1_RawTrackingData_Home_Team.csv",
        DATA / "Sample_Game_1_RawTrackingData_Away_Team.csv",
        DATA / "Sample_Game_1_RawEventsData.csv",
    )

    figures: list[Path] = []
    if write_outputs:
        p1_end_min = float(home.loc[home["Period"] == 1, "Time [s]"].max() / 60.0)
        figures = generate_figures(
            home,
            away,
            home_players_df,
            away_players_df,
            home_intervals,
            away_intervals,
            home_counts,
            away_counts,
            ball,
            oob,
            p1_end_min,
            FIGURES_DIR,
        )
        report_md = build_report(
            checksums,
            raw_formats,
            home_players_df,
            away_players_df,
            sub_pairs,
            home_counts,
            away_counts,
            ball,
            oob,
            sync,
            mem,
            figures,
            load_times,
        )
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(report_md, encoding="utf-8")

    return {
        "checksums": checksums,
        "home_players_df": home_players_df,
        "away_players_df": away_players_df,
        "sub_pairs": sub_pairs,
        "home_counts": home_counts,
        "away_counts": away_counts,
        "ball": ball,
        "oob": oob,
        "sync": sync,
        "mem": mem,
        "figures": figures,
        "load_times": load_times,
    }


def main() -> None:
    # Sanity check that all expected raw files exist
    for name in FILES:
        if not (DATA / name).exists():
            raise FileNotFoundError(f"Missing raw file: {DATA / name}")
    result = run_audit(write_outputs=True)
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")
    for fp in result["figures"]:
        print(f"Figure: {fp.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
