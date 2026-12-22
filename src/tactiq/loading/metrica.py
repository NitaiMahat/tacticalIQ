"""Reusable Metrica Sports CSV tracking and event loader (Games 1 & 2 format)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tactiq.coordinates import DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M
from tactiq.tracking import (
    AttackingDirectionInfo,
    CoordinateSpec,
    FrameFlag,
    InferredSubstitutionSpan,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    classify_coord_pairs,
)

DEFAULT_BALL_TOLERANCE = 1e-6


def _parse_metrica_tracking_csv(
    path: Path,
) -> tuple[list[list[str]], pd.DataFrame, list[dict[str, str]]]:
    """Read a Metrica 3-row header tracking CSV without altering raw coordinates."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        headers = [next(reader) for _ in range(3)]
    if any(len(h) < 5 for h in headers):
        raise ValueError(f"Expected 3-row Metrica tracking header in {path.name}")

    team_row, jersey_row, label_row = headers
    if len(label_row) != len(team_row) or len(label_row) != len(jersey_row):
        raise ValueError(f"Inconsistent header row lengths in {path.name}")
    if (len(label_row) - 3) % 2 != 0:
        raise ValueError(f"Expected even number of coordinate columns in {path.name}")

    col_names = list(label_row[:3])
    player_defs: list[dict[str, str]] = []
    for col_idx in range(3, len(label_row), 2):
        label = label_row[col_idx].strip()
        if not label:
            raise ValueError(f"Missing entity label at column {col_idx} in {path.name}")
        col_names.extend([f"{label}_x", f"{label}_y"])
        if label.lower() != "ball":
            player_defs.append(
                {
                    "team_label": team_row[col_idx].strip(),
                    "jersey": jersey_row[col_idx].strip(),
                    "provider_label": label,
                    "x_col": f"{label}_x",
                    "y_col": f"{label}_y",
                }
            )

    df = pd.read_csv(path, skiprows=3, names=col_names)
    return headers, df, player_defs


def _find_game_files(
    match_dir: Path,
    home_csv: Path | None,
    away_csv: Path | None,
    events_csv: Path | None,
) -> tuple[Path, Path, Path | None]:
    if home_csv is None:
        matches = sorted(match_dir.glob("*RawTrackingData_Home_Team*.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 home tracking CSV in {match_dir}, found {len(matches)}"
            )
        home_csv = matches[0]
    if away_csv is None:
        matches = sorted(match_dir.glob("*RawTrackingData_Away_Team*.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 away tracking CSV in {match_dir}, found {len(matches)}"
            )
        away_csv = matches[0]
    if events_csv is None:
        matches = sorted(match_dir.glob("*RawEventsData*.csv"))
        events_csv = matches[0] if len(matches) == 1 else None
    return home_csv, away_csv, events_csv


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_source_checksums(
    match_dir: Path, files: list[Path], verify: bool
) -> tuple[tuple[str, str], ...]:
    manifest_path = match_dir / "manifest.json"
    if manifest_path.exists():
        manifest = {
            row["file"]: row for row in json.loads(manifest_path.read_text(encoding="utf-8"))
        }
        records = []
        for path in files:
            actual = _sha256_file(path)
            entry = manifest.get(path.name)
            if verify and entry is not None and actual != entry["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch for {path.name}: expected {entry['sha256']}, got {actual}"
                )
            records.append((path.name, actual))
        return tuple(records)
    if verify:
        raise FileNotFoundError(f"verify_checksums=True but no manifest.json found in {match_dir}")
    return tuple((p.name, _sha256_file(p)) for p in files)


def _validate_and_merge_ball(
    home_df: pd.DataFrame,
    away_df: pd.DataFrame,
    ball_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare Home and Away ball arrays before deduplicating.

    Rules:
    - If both files observe a coordinate and |home - away| > ball_tolerance, raise ValueError.
    - If one file observes a coordinate and the other is NaN, raise ValueError (conflicting
      missingness pattern) rather than silently discarding either side.
    - Never silently average conflicting observed values.
    """
    h_ball = home_df[["Ball_x", "Ball_y"]].to_numpy(dtype=np.float64)
    a_ball = away_df[["Ball_x", "Ball_y"]].to_numpy(dtype=np.float64)
    if h_ball.shape != a_ball.shape:
        raise ValueError(f"Ball array shape mismatch: home {h_ball.shape} vs away {a_ball.shape}")

    h_fin = np.isfinite(h_ball)
    a_fin = np.isfinite(a_ball)
    if not np.array_equal(h_fin, a_fin):
        n_diff = int(np.sum(h_fin != a_fin))
        first_row, first_col = np.argwhere(h_fin != a_fin)[0]
        frame_val = int(home_df.iloc[int(first_row), 1])
        axis = "x" if first_col == 0 else "y"
        raise ValueError(
            f"Ball observation mask mismatch between Home and Away files on {n_diff} value(s); "
            f"first conflict at frame_id={frame_val} ({axis}-axis)."
        )

    both_fin = h_fin & a_fin
    if both_fin.any():
        abs_diff = np.abs(h_ball[both_fin] - a_ball[both_fin])
        max_diff = float(abs_diff.max())
        if max_diff > ball_tolerance:
            bad = np.argwhere(both_fin & (np.abs(h_ball - a_ball) > ball_tolerance))
            first_row, first_col = int(bad[0, 0]), int(bad[0, 1])
            frame_val = int(home_df.iloc[first_row, 1])
            axis = "x" if first_col == 0 else "y"
            raise ValueError(
                f"Conflicting Home vs Away ball coordinates exceeding tolerance "
                f"{ball_tolerance:g} (max_diff={max_diff:.6g}, {len(bad)} conflict value(s)); "
                f"first at frame_id={frame_val} {axis}: "
                f"home={h_ball[first_row, first_col]}, away={a_ball[first_row, first_col]}."
            )

    ball_status = classify_coord_pairs(h_ball)
    return h_ball, ball_status


def _normalize_events(
    events_path: Path,
    match_id: str,
    team_label_to_id: dict[str, str],
) -> pd.DataFrame:
    """Load Metrica CSV events preserving original fields and normalizing frame sentinels."""
    raw = pd.read_csv(events_path)
    out = pd.DataFrame(
        {
            "event_idx": np.arange(len(raw), dtype=np.int32),
            "match_id": match_id,
            "period": raw["Period"].astype("int64"),
            "team_id": raw["Team"].map(lambda t: team_label_to_id.get(str(t), str(t).lower())),
            "team_raw": raw["Team"],
            "type": raw["Type"],
            "subtype": raw["Subtype"],
            "start_frame_id": raw["Start Frame"].astype("Int64"),
            "start_time_s": raw["Start Time [s]"].astype("float64"),
            "end_frame_raw": raw["End Frame"].astype("int64"),
            "end_frame_id": raw["End Frame"].astype("Int64"),
            "end_time_s": raw["End Time [s]"].astype("float64"),
            "is_zero_end_frame_sentinel": False,
            "from_player_id": raw["From"],
            "to_player_id": raw["To"],
            "start_x": raw["Start X"].astype("float64"),
            "start_y": raw["Start Y"].astype("float64"),
            "end_x": raw["End X"].astype("float64"),
            "end_y": raw["End Y"].astype("float64"),
        }
    )
    # Only normalize the verified Metrica sentinel case: End Frame == 0 with End Time == 0.0
    # and a positive Start Frame (instantaneous/no-end-frame event such as initial kickoff).
    sentinel_mask = (
        (raw["End Frame"] == 0) & (raw["End Time [s]"] == 0.0) & (raw["Start Frame"] > 0)
    )
    if sentinel_mask.any():
        out.loc[sentinel_mask, "end_frame_id"] = pd.NA
        out.loc[sentinel_mask, "is_zero_end_frame_sentinel"] = True
    return out


def _infer_gk_and_attacking_direction(
    player_xy: np.ndarray,
    player_obs_status: np.ndarray,
    periods: np.ndarray,
    players: list[PlayerMetadata],
    team_id: str,
) -> tuple[int | None, tuple[tuple[int, AttackingDirectionInfo], ...]]:
    """Infer likely goalkeeper slot and attacking direction per period from mean |x - 0.5|."""
    team_slots = [p.slot_index for p in players if p.team_id == team_id]
    if not team_slots:
        return None, ()

    # Pick the player with highest average distance from midfield center x=0.5 (conservative heuristic)
    best_slot = None
    best_dist = -1.0
    for slot in team_slots:
        obs = player_obs_status[:, slot] == ObservationStatus.OBSERVED
        if int(obs.sum()) == 0:
            continue
        mean_x = float(np.nanmean(player_xy[obs, slot, 0]))
        dist = abs(mean_x - 0.5)
        # Prefer full-match candidates by checking per-period mean distance from 0.5
        period_dists = []
        for p in np.unique(periods):
            m = obs & (periods == p)
            if int(m.sum()) > 0:
                period_dists.append(abs(float(np.nanmean(player_xy[m, slot, 0])) - 0.5))
        score = float(np.mean(period_dists)) if period_dists else dist
        if score > best_dist and int(obs.sum()) >= 0.5 * len(periods):
            best_dist = score
            best_slot = slot

    if best_slot is None:
        return None, ()

    directions: list[tuple[int, AttackingDirectionInfo]] = []
    for p in sorted(int(val) for val in np.unique(periods)):
        m = (periods == p) & (player_obs_status[:, best_slot] == ObservationStatus.OBSERVED)
        if not m.any():
            directions.append((p, AttackingDirectionInfo(direction="unknown", source="unknown")))
            continue
        gk_mean_x = float(np.nanmean(player_xy[m, best_slot, 0]))
        if gk_mean_x < 0.35:
            directions.append((p, AttackingDirectionInfo(direction="+x", source="inferred_gk")))
        elif gk_mean_x > 0.65:
            directions.append((p, AttackingDirectionInfo(direction="-x", source="inferred_gk")))
        else:
            directions.append((p, AttackingDirectionInfo(direction="unknown", source="unknown")))
    return best_slot, tuple(directions)


def _detect_inferred_substitutions(
    player_xy: np.ndarray,
    player_obs_status: np.ndarray,
    frame_ids: np.ndarray,
    players: list[PlayerMetadata],
    team_id: str,
) -> list[InferredSubstitutionSpan]:
    """Identify unconfirmed candidate substitution boundaries from complementary spans."""
    n_frames = len(frame_ids)
    team_players = [p for p in players if p.team_id == team_id]
    exiting: list[tuple[PlayerMetadata, int]] = []
    entering: list[tuple[PlayerMetadata, int]] = []
    for p in team_players:
        obs_idx = np.flatnonzero(player_obs_status[:, p.slot_index] == ObservationStatus.OBSERVED)
        if obs_idx.size == 0 or obs_idx.size == n_frames:
            continue
        first_i, last_i = int(obs_idx[0]), int(obs_idx[-1])
        if first_i == 0 and last_i < n_frames - 1:
            exiting.append((p, last_i))
        elif first_i > 0 and last_i == n_frames - 1:
            entering.append((p, first_i))

    spans: list[InferredSubstitutionSpan] = []
    used_in: set[str] = set()
    for out_p, out_last_i in sorted(exiting, key=lambda item: item[1]):
        candidates = [item for item in entering if item[0].player_id not in used_in]
        if not candidates:
            continue
        in_p, in_first_i = min(candidates, key=lambda item: abs(item[1] - out_last_i))
        used_in.add(in_p.player_id)
        delta = in_first_i - out_last_i
        overlap = max(0, 1 - delta)
        gap = max(0, delta - 1)
        exact_eq = False
        if overlap > 0:
            exact_eq = bool(
                np.all(
                    np.equal(
                        player_xy[in_first_i : out_last_i + 1, out_p.slot_index, :],
                        player_xy[in_first_i : out_last_i + 1, in_p.slot_index, :],
                    )
                )
            )
        spans.append(
            InferredSubstitutionSpan(
                team_id=team_id,
                out_player_id=out_p.player_id,
                in_player_id=in_p.player_id,
                boundary_frame_id=int(frame_ids[in_first_i]),
                overlap_frames=overlap,
                gap_frames=gap,
                exact_coord_overlap=exact_eq,
                method="complementary_observation_span",
                confirmed=False,
            )
        )
    return spans


def _compute_frame_flags(
    player_xy: np.ndarray,
    player_obs_status: np.ndarray,
    ball_xy: np.ndarray,
    ball_obs_status: np.ndarray,
    periods: np.ndarray,
    team_slots: dict[str, list[int]],
    nominal_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
) -> np.ndarray:
    """Compute non-destructive FrameFlag bitmask across all frames."""
    n_frames = player_xy.shape[0]
    flags = np.zeros(n_frames, dtype=np.uint16)
    if n_frames == 0:
        return flags

    obs_mask = player_obs_status == ObservationStatus.OBSERVED
    for slots in team_slots.values():
        counts = obs_mask[:, slots].sum(axis=1)
        flags[counts > 11] |= np.uint16(FrameFlag.TEAM_COUNT_GT_11)
        flags[counts < 11] |= np.uint16(FrameFlag.TEAM_COUNT_LT_11)

    if n_frames > 1:
        trans = np.flatnonzero(np.diff(periods) != 0)
        flags[trans] |= np.uint16(FrameFlag.PERIOD_BOUNDARY)
        flags[trans + 1] |= np.uint16(FrameFlag.PERIOD_BOUNDARY)

    (x_lo, x_hi), (y_lo, y_hi) = nominal_bounds
    p_fin = np.isfinite(player_xy)
    p_oob = (p_fin[..., 0] & ((player_xy[..., 0] < x_lo) | (player_xy[..., 0] > x_hi))) | (
        p_fin[..., 1] & ((player_xy[..., 1] < y_lo) | (player_xy[..., 1] > y_hi))
    )
    flags[p_oob.any(axis=1)] |= np.uint16(FrameFlag.OOB_PLAYER)

    b_fin = np.isfinite(ball_xy)
    b_oob = (b_fin[:, 0] & ((ball_xy[:, 0] < x_lo) | (ball_xy[:, 0] > x_hi))) | (
        b_fin[:, 1] & ((ball_xy[:, 1] < y_lo) | (ball_xy[:, 1] > y_hi))
    )
    flags[b_oob] |= np.uint16(FrameFlag.OOB_BALL)

    flags[(player_obs_status == ObservationStatus.PARTIAL_PAIR).any(axis=1)] |= np.uint16(
        FrameFlag.PARTIAL_PLAYER_PAIR
    )
    flags[ball_obs_status == ObservationStatus.PARTIAL_PAIR] |= np.uint16(
        FrameFlag.PARTIAL_BALL_PAIR
    )
    flags[ball_obs_status == ObservationStatus.MISSING] |= np.uint16(FrameFlag.BALL_MISSING)
    return flags


def load_metrica_match(
    match_dir: Path | str | None = None,
    *,
    home_csv: Path | str | None = None,
    away_csv: Path | str | None = None,
    events_csv: Path | str | None = None,
    match_id: str | None = None,
    dtype: np.dtype | type = np.float32,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
    ball_tolerance: float = DEFAULT_BALL_TOLERANCE,
    verify_checksums: bool = False,
) -> TrackingData:
    """Load a Metrica Sports CSV-format match (Game 1 / Game 2) into TrackingData.

    Preserves raw normalized coordinates without clipping or interpolation,
    separates ObservationStatus from ParticipationStatus (UNKNOWN by default
    because Metrica CSVs contain no authoritative lineup/substitution log),
    validates Home/Away alignment and ball agreement, and flags anomalies in
    `frame_flags`.
    """
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, got {out_dtype}")

    if match_dir is None:
        if home_csv is None or away_csv is None:
            raise ValueError("Provide match_dir or explicit home_csv and away_csv paths")
        resolved_dir = Path(home_csv).parent
    else:
        resolved_dir = Path(match_dir)

    home_path, away_path, events_path = _find_game_files(
        resolved_dir,
        Path(home_csv) if home_csv is not None else None,
        Path(away_csv) if away_csv is not None else None,
        Path(events_csv) if events_csv is not None else None,
    )
    resolved_match_id = match_id or f"metrica_{resolved_dir.name}"
    files_for_checksum = [home_path, away_path] + ([events_path] if events_path else [])
    checksums = _load_source_checksums(resolved_dir, files_for_checksum, verify=verify_checksums)

    _, home_df, home_player_defs = _parse_metrica_tracking_csv(home_path)
    _, away_df, away_player_defs = _parse_metrica_tracking_csv(away_path)

    # Validate temporal key alignment (no silent sorting or merging)
    if len(home_df) != len(away_df):
        raise ValueError(f"Row count mismatch: home={len(home_df)} vs away={len(away_df)}")
    h_keys = home_df.iloc[:, :3]
    a_keys = away_df.iloc[:, :3]
    if not np.array_equal(h_keys.iloc[:, 0].to_numpy(), a_keys.iloc[:, 0].to_numpy()):
        raise ValueError("Period column mismatch between Home and Away tracking CSVs")
    if not np.array_equal(h_keys.iloc[:, 1].to_numpy(), a_keys.iloc[:, 1].to_numpy()):
        raise ValueError("Frame column mismatch between Home and Away tracking CSVs")
    if not np.allclose(
        h_keys.iloc[:, 2].to_numpy(dtype=np.float64),
        a_keys.iloc[:, 2].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("Time [s] column mismatch between Home and Away tracking CSVs")

    periods = h_keys.iloc[:, 0].to_numpy(dtype=np.uint8)
    frame_ids = h_keys.iloc[:, 1].to_numpy(dtype=np.int32)
    timestamps_s = h_keys.iloc[:, 2].to_numpy(dtype=np.float64)

    # Derive sampling rate from actual timestamps (do not hardcode 25 Hz)
    dt_s: float | None = None
    hz: float | None = None
    if len(timestamps_s) > 1:
        diffs = np.diff(timestamps_s)
        dt_s = float(np.median(diffs))
        if dt_s > 0:
            hz = 1.0 / dt_s

    # Validate and deduplicate ball
    ball_f64, ball_obs_status = _validate_and_merge_ball(
        home_df, away_df, ball_tolerance=ball_tolerance
    )
    ball_xy = ball_f64.astype(out_dtype, copy=True)

    # Build stable player slot metadata and coordinate array
    n_frames = len(frame_ids)
    all_player_defs: list[tuple[str, dict[str, str], pd.DataFrame]] = [
        ("home", pdef, home_df) for pdef in home_player_defs
    ] + [("away", pdef, away_df) for pdef in away_player_defs]
    n_players = len(all_player_defs)

    player_xy_f64 = np.full((n_frames, n_players, 2), np.nan, dtype=np.float64)
    players: list[PlayerMetadata] = []
    team_slots: dict[str, list[int]] = {"home": [], "away": []}

    for slot, (team_id, pdef, src_df) in enumerate(all_player_defs):
        x_vals = pd.to_numeric(src_df[pdef["x_col"]], errors="raise").to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(src_df[pdef["y_col"]], errors="raise").to_numpy(dtype=np.float64)
        player_xy_f64[:, slot, 0] = x_vals
        player_xy_f64[:, slot, 1] = y_vals
        raw_jersey = pdef["jersey"]
        jersey: int | str | None = int(raw_jersey) if raw_jersey.isdigit() else (raw_jersey or None)
        players.append(
            PlayerMetadata(
                slot_index=slot,
                player_id=pdef["provider_label"],
                team_id=team_id,
                jersey_number=jersey,
                provider_label=pdef["provider_label"],
                role_hint=None,
                role_source="unknown",
            )
        )
        team_slots[team_id].append(slot)

    player_obs_status = classify_coord_pairs(player_xy_f64)
    # Metrica CSVs have no authoritative lineup/substitution log -> UNKNOWN everywhere
    player_part_status = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)
    player_xy = player_xy_f64.astype(out_dtype, copy=True)

    # Infer GK slot (role hint only) and attacking direction explicitly marked as inferred
    home_gk_slot, home_dirs = _infer_gk_and_attacking_direction(
        player_xy_f64, player_obs_status, periods, players, "home"
    )
    away_gk_slot, away_dirs = _infer_gk_and_attacking_direction(
        player_xy_f64, player_obs_status, periods, players, "away"
    )
    for gk_slot in (home_gk_slot, away_gk_slot):
        if gk_slot is not None:
            p = players[gk_slot]
            players[gk_slot] = PlayerMetadata(
                slot_index=p.slot_index,
                player_id=p.player_id,
                team_id=p.team_id,
                jersey_number=p.jersey_number,
                provider_label=p.provider_label,
                role_hint="goalkeeper",
                role_source="inferred_gk",
            )

    inferred_subs = tuple(
        _detect_inferred_substitutions(player_xy_f64, player_obs_status, frame_ids, players, "home")
        + _detect_inferred_substitutions(
            player_xy_f64, player_obs_status, frame_ids, players, "away"
        )
    )

    frame_flags = _compute_frame_flags(
        player_xy_f64,
        player_obs_status,
        ball_f64,
        ball_obs_status,
        periods,
        team_slots,
    )

    home_raw_label = home_player_defs[0]["team_label"] if home_player_defs else "Home"
    away_raw_label = away_player_defs[0]["team_label"] if away_player_defs else "Away"
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label=home_raw_label,
            name=None,
            attacking_direction_by_period=home_dirs,
        ),
        TeamMetadata(
            team_id="away",
            raw_label=away_raw_label,
            name=None,
            attacking_direction_by_period=away_dirs,
        ),
    )

    events_df = None
    if events_path is not None:
        events_df = _normalize_events(
            events_path,
            match_id=resolved_match_id,
            team_label_to_id={
                home_raw_label: "home",
                away_raw_label: "away",
                "Home": "home",
                "Away": "away",
            },
        )

    coord_spec = CoordinateSpec(
        unit="normalized",
        origin="top_left",
        x_direction="right",
        y_direction="down",
        pitch_length_m=float(pitch_length_m),
        pitch_width_m=float(pitch_width_m),
        pitch_dimensions_source=(
            "provider_documented"
            if (pitch_length_m == DEFAULT_PITCH_LENGTH_M and pitch_width_m == DEFAULT_PITCH_WIDTH_M)
            else "assumed"
        ),
        nominal_bounds=((0.0, 1.0), (0.0, 1.0)),
        is_clipped=False,
        is_direction_normalized=False,
    )

    notes = (
        "Raw normalized coordinates preserved without clipping or interpolation.",
        "ParticipationStatus is UNKNOWN for all slots (no authoritative lineup/substitution log).",
        "Ball tolerance check verified Home vs Away ball equality before deduplicating.",
    )
    meta = MatchMetadata(
        match_id=resolved_match_id,
        provider="metrica",
        source_checksums=checksums,
        sampling_rate_hz=hz,
        nominal_dt_s=dt_s,
        schema_version="1.0.0",
        ingestion_version="0.1.0",
        source_format="metrica_csv_v1",
        notes=notes,
    )

    return TrackingData(
        player_xy=player_xy,
        player_obs_status=player_obs_status,
        player_part_status=player_part_status,
        ball_xy=ball_xy,
        ball_obs_status=ball_obs_status,
        frame_ids=frame_ids,
        timestamps_s=timestamps_s,
        periods=periods,
        frame_flags=frame_flags,
        coordinate_spec=coord_spec,
        metadata=meta,
        teams=teams,
        players=tuple(players),
        events=events_df,
        inferred_substitutions=inferred_subs,
    )
