"""SkillCorner Open Data loader returning read-only TrackingData + SkillCornerExtras."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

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

LoadMode = Literal["detected_only"]
_POLY_CORNER_KEYS: tuple[tuple[str, str], ...] = (
    ("x_top_left", "y_top_left"),
    ("x_bottom_left", "y_bottom_left"),
    ("x_bottom_right", "y_bottom_right"),
    ("x_top_right", "y_top_right"),
)


@dataclass(frozen=True)
class SkillCornerExtras:
    """Read-only SkillCorner-specific sidecar arrays kept separate from TrackingData.

    Preserves provider-extrapolated coordinates (never mixed into observed
    `TrackingData` arrays), broadcast camera-view polygons, and ball height `z`.
    """

    extrapolated_player_xy: np.ndarray  # [T, N, 2] float32/float64, NaN unless extrapolated
    player_estimate_source: np.ndarray  # [T, N] uint8 (EstimateSource)
    extrapolated_ball_xy: np.ndarray  # [T, 2] float32/float64, NaN unless extrapolated
    ball_estimate_source: np.ndarray  # [T] uint8 (EstimateSource)
    ball_z: np.ndarray  # [T] float32/float64, NaN when absent
    camera_polygon: np.ndarray  # [T, 4, 2] float32/float64 [TL, BL, BR, TR]
    camera_present: np.ndarray  # [T] bool
    phases_of_play: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        for name in (
            "extrapolated_player_xy",
            "player_estimate_source",
            "extrapolated_ball_xy",
            "ball_estimate_source",
            "ball_z",
            "camera_polygon",
            "camera_present",
        ):
            object.__setattr__(self, name, _freeze_array(getattr(self, name)))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest(match_dir: Path) -> tuple[tuple[str, str], ...]:
    manifest_path = match_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {match_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums: list[tuple[str, str]] = []
    for rec in manifest:
        fname = str(rec["file"])
        expected = str(rec["sha256"])
        fp = match_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing manifest file: {fp}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fp}: expected {expected}, got {actual}")
        checksums.append((fname, actual))
    return tuple(checksums)


def _infer_match_id_prefix(match_dir: Path) -> str:
    matches = sorted(match_dir.glob("*_match.json"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one *_match.json in {match_dir}, found {len(matches)}"
        )
    return matches[0].name.removesuffix("_match.json")


def _compute_sc_frame_flags(
    player_obs: np.ndarray,
    ball_obs: np.ndarray,
    player_xy: np.ndarray,
    ball_xy: np.ndarray,
    periods: np.ndarray,
    home_slots: np.ndarray,
    away_slots: np.ndarray,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    n_frames = len(periods)
    flags = np.zeros(n_frames, dtype=np.uint16)
    p_complete = player_obs == ObservationStatus.OBSERVED
    p_partial = player_obs == ObservationStatus.PARTIAL_PAIR
    h_cnt = p_complete[:, home_slots].sum(axis=1)
    a_cnt = p_complete[:, away_slots].sum(axis=1)
    flags[(h_cnt > 11) | (a_cnt > 11)] |= np.uint16(FrameFlag.TEAM_COUNT_GT_11)
    flags[(h_cnt < 11) | (a_cnt < 11)] |= np.uint16(FrameFlag.TEAM_COUNT_LT_11)
    if n_frames > 0:
        pb = np.zeros(n_frames, dtype=bool)
        pb[0] = True
        pb[-1] = True
        if n_frames > 1:
            change = periods[1:] != periods[:-1]
            pb[1:] |= change
            pb[:-1] |= change
        flags[pb] |= np.uint16(FrameFlag.PERIOD_BOUNDARY)

    with np.errstate(invalid="ignore"):
        p_oob = np.any(
            (np.abs(player_xy[..., 0]) > half_l) | (np.abs(player_xy[..., 1]) > half_w),
            axis=1,
        )
        b_oob = (np.abs(ball_xy[:, 0]) > half_l) | (np.abs(ball_xy[:, 1]) > half_w)
    flags[p_oob] |= np.uint16(FrameFlag.OOB_PLAYER)
    flags[b_oob] |= np.uint16(FrameFlag.OOB_BALL)
    flags[np.any(p_partial, axis=1)] |= np.uint16(FrameFlag.PARTIAL_PLAYER_PAIR)
    flags[ball_obs == ObservationStatus.PARTIAL_PAIR] |= np.uint16(FrameFlag.PARTIAL_BALL_PAIR)
    flags[ball_obs == ObservationStatus.MISSING] |= np.uint16(FrameFlag.BALL_MISSING)
    return flags


def _side_to_direction(side: str) -> Literal["+x", "-x", "unknown"]:
    if side == "left_to_right":
        return "+x"
    if side == "right_to_left":
        return "-x"
    return "unknown"


def _opposite_dir(direction: Literal["+x", "-x", "unknown"]) -> Literal["+x", "-x", "unknown"]:
    if direction == "+x":
        return "-x"
    if direction == "-x":
        return "+x"
    return "unknown"


def load_skillcorner_match(
    match_dir: str | Path,
    *,
    mode: LoadMode = "detected_only",
    match_id: str | None = None,
    dtype: np.dtype | type[np.floating] = np.float32,
    verify_checksums: bool = True,
    keep_only_in_period: bool = True,
    sampling_rate_hz: float = 10.0,
    include_companion_events: bool = True,
) -> tuple[TrackingData, SkillCornerExtras]:
    """Load one SkillCorner Open Data match into read-only `(TrackingData, SkillCornerExtras)`.

    In `mode="detected_only"` (default, per DEC-008):
      - `is_detected == True` maps to `ObservationStatus.OBSERVED` in `TrackingData`.
      - `is_detected == False` maps to `NaN` + `ObservationStatus.MISSING` in `TrackingData`;
        provider-extrapolated positions are preserved separately in `SkillCornerExtras`
        tagged with `EstimateSource.EXTRAPOLATED`.
    """
    if mode != "detected_only":
        raise ValueError(
            f"Unsupported mode={mode!r}. Only 'detected_only' is permitted to prevent "
            "mixing provider-extrapolated positions into observed TrackingData."
        )
    coord_dtype = np.dtype(dtype)
    if coord_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"dtype must be float32 or float64, got {coord_dtype}")

    mdir = Path(match_dir)
    checksums: tuple[tuple[str, str], ...] = ()
    if verify_checksums:
        checksums = _verify_manifest(mdir)

    prefix = _infer_match_id_prefix(mdir)
    meta = json.loads((mdir / f"{prefix}_match.json").read_text(encoding="utf-8"))
    pitch_l = float(meta["pitch_length"])
    pitch_w = float(meta["pitch_width"])
    half_l, half_w = pitch_l / 2.0, pitch_w / 2.0

    home_raw = meta["home_team"]
    away_raw = meta["away_team"]
    home_raw_id = int(home_raw["id"])
    away_raw_id = int(away_raw["id"])
    home_sides = meta.get("home_team_side") or []

    home_dirs = tuple(
        (p_idx + 1, AttackingDirectionInfo(_side_to_direction(str(s)), source="provider"))
        for p_idx, s in enumerate(home_sides)
    )
    away_dirs = tuple(
        (
            p_idx + 1,
            AttackingDirectionInfo(_opposite_dir(_side_to_direction(str(s))), source="provider"),
        )
        for p_idx, s in enumerate(home_sides)
    )
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label=str(home_raw_id),
            name=home_raw.get("name"),
            attacking_direction_by_period=home_dirs,
        ),
        TeamMetadata(
            team_id="away",
            raw_label=str(away_raw_id),
            name=away_raw.get("name"),
            attacking_direction_by_period=away_dirs,
        ),
    )

    # Sort players deterministically by (home first, jersey number, raw id)
    raw_players = sorted(
        meta["players"],
        key=lambda p: (
            0 if int(p["team_id"]) == home_raw_id else 1,
            int(p["number"]) if p.get("number") is not None else 999,
            int(p["id"]),
        ),
    )
    players: list[PlayerMetadata] = []
    pid_to_slot: dict[int, int] = {}
    pt_spans: dict[int, list[tuple[int, int, int]]] = {}  # slot -> [(period, start, end)]
    for slot, p in enumerate(raw_players):
        raw_pid = int(p["id"])
        raw_tid = int(p["team_id"])
        if raw_tid == home_raw_id:
            tid = "home"
        elif raw_tid == away_raw_id:
            tid = "away"
        else:
            raise ValueError(f"Player {raw_pid} references unknown team_id={raw_tid}")
        acronym = (p.get("player_role") or {}).get("acronym")
        role_hint = "goalkeeper" if acronym == "GK" else None
        role_src: Literal["provider", "unknown"] = "provider" if acronym else "unknown"
        players.append(
            PlayerMetadata(
                slot_index=slot,
                player_id=str(raw_pid),
                team_id=tid,
                jersey_number=p.get("number"),
                provider_label=str(p.get("short_name") or raw_pid),
                role_hint=role_hint,
                role_source=role_src,
            )
        )
        pid_to_slot[raw_pid] = slot
        by_p = (p.get("playing_time") or {}).get("by_period") or []
        spans: list[tuple[int, int, int]] = []
        for bp in by_p:
            sf, ef = bp.get("start_frame"), bp.get("end_frame")
            if sf is not None and ef is not None:
                pnum = 1 if bp.get("name") == "period_1" else 2
                spans.append((pnum, int(sf), int(ef)))
        if spans:
            pt_spans[slot] = spans

    # Pass 1: count retained lines (or collect parsed objects cleanly — 58k rows is tiny)
    jsonl_path = mdir / f"{prefix}_tracking_extrapolated.jsonl"
    retained: list[dict[str, object]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            period = obj.get("period")
            if keep_only_in_period and period not in (1, 2):
                continue
            retained.append(obj)

    n_frames = len(retained)
    n_players = len(players)
    dt_s = 1.0 / sampling_rate_hz

    player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=coord_dtype)
    ext_player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=coord_dtype)
    player_est_src = np.full((n_frames, n_players), EstimateSource.NONE, dtype=np.uint8)
    player_part = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)

    ball_xy = np.full((n_frames, 2), np.nan, dtype=coord_dtype)
    ext_ball_xy = np.full((n_frames, 2), np.nan, dtype=coord_dtype)
    ball_est_src = np.full(n_frames, EstimateSource.NONE, dtype=np.uint8)
    ball_z = np.full(n_frames, np.nan, dtype=coord_dtype)

    cam_poly = np.full((n_frames, 4, 2), np.nan, dtype=coord_dtype)
    cam_present = np.zeros(n_frames, dtype=bool)

    frame_ids = np.empty(n_frames, dtype=np.int32)
    periods = np.zeros(n_frames, dtype=np.uint8)

    for i, obj in enumerate(retained):
        fid = int(obj["frame"])  # type: ignore[arg-type]
        frame_ids[i] = fid
        p_raw = obj.get("period")
        periods[i] = int(p_raw) if p_raw is not None else 0  # type: ignore[arg-type]

        # Camera polygon [TL, BL, BR, TR]
        cp = obj.get("image_corners_projection") or {}
        if isinstance(cp, dict):
            verts = []
            ok = True
            for xk, yk in _POLY_CORNER_KEYS:
                xv, yv = cp.get(xk), cp.get(yk)
                if xv is None or yv is None:
                    ok = False
                    break
                verts.append((float(xv), float(yv)))
            if ok:
                cam_poly[i] = verts
                cam_present[i] = True

        # Ball data
        bd = obj.get("ball_data") or {}
        if isinstance(bd, dict):
            bx, by, bz = bd.get("x"), bd.get("y"), bd.get("z")
            bdet = bd.get("is_detected")
            if bz is not None:
                ball_z[i] = float(bz)
            if bx is not None and by is not None:
                if bdet is True:
                    ball_xy[i, 0] = float(bx)
                    ball_xy[i, 1] = float(by)
                elif bdet is False:
                    ext_ball_xy[i, 0] = float(bx)
                    ext_ball_xy[i, 1] = float(by)
                    ball_est_src[i] = EstimateSource.EXTRAPOLATED

        # Player data
        pdata = obj.get("player_data") or []
        for pe in pdata:  # type: ignore[union-attr]
            slot = pid_to_slot.get(int(pe["player_id"]))
            if slot is None:
                raise ValueError(f"Unknown player_id={pe['player_id']!r} at frame {fid}")
            x, y = pe.get("x"), pe.get("y")
            if x is None or y is None:
                continue
            is_det = pe.get("is_detected")
            if is_det is True:
                player_xy[i, slot, 0] = float(x)
                player_xy[i, slot, 1] = float(y)
            elif is_det is False:
                ext_player_xy[i, slot, 0] = float(x)
                ext_player_xy[i, slot, 1] = float(y)
                player_est_src[i, slot] = EstimateSource.EXTRAPOLATED
            else:
                raise ValueError(f"Unexpected is_detected={is_det!r} at frame {fid}")

    # Authoritative ParticipationStatus strictly from match.json playing_time
    for slot, spans in pt_spans.items():
        # Default to CONFIRMED_INACTIVE for players with explicit playing_time metadata
        player_part[:, slot] = ParticipationStatus.CONFIRMED_INACTIVE
        for pnum, sf, ef in spans:
            active_mask = (periods == pnum) & (frame_ids >= sf) & (frame_ids <= ef)
            player_part[active_mask, slot] = ParticipationStatus.CONFIRMED_ACTIVE

    # Strictly increasing match-axis timestamps from frame_id / sampling_rate_hz
    timestamps_s = frame_ids.astype(np.float64) * dt_s
    player_obs = classify_coord_pairs(player_xy)
    ball_obs = classify_coord_pairs(ball_xy)

    home_slots = np.asarray([p.slot_index for p in players if p.team_id == "home"], dtype=np.intp)
    away_slots = np.asarray([p.slot_index for p in players if p.team_id == "away"], dtype=np.intp)
    frame_flags = _compute_sc_frame_flags(
        player_obs, ball_obs, player_xy, ball_xy, periods, home_slots, away_slots, half_l, half_w
    )

    events_df: pd.DataFrame | None = None
    phases_df: pd.DataFrame | None = None
    if include_companion_events:
        de_path = mdir / f"{prefix}_dynamic_events.csv"
        pp_path = mdir / f"{prefix}_phases_of_play.csv"
        if de_path.exists():
            events_df = pd.read_csv(de_path, low_memory=False)
        if pp_path.exists():
            phases_df = pd.read_csv(pp_path, low_memory=False)

    coord_spec = CoordinateSpec(
        unit="meters",
        origin="center",
        x_direction="right",
        y_direction="up",
        pitch_length_m=pitch_l,
        pitch_width_m=pitch_w,
        pitch_dimensions_source="provider_documented",
        nominal_bounds=((-half_l, half_l), (-half_w, half_w)),
        is_clipped=False,
        is_direction_normalized=False,
    )
    metadata = MatchMetadata(
        match_id=match_id or f"skillcorner_{prefix}",
        provider="skillcorner",
        source_checksums=checksums,
        sampling_rate_hz=sampling_rate_hz,
        nominal_dt_s=dt_s,
        source_format="skillcorner_opendata_jsonl_v1",
        notes=(
            (
                "mode=detected_only: is_detected=False masked to NaN/MISSING in TrackingData; "
                "extrapolated positions preserved in SkillCornerExtras "
                "(EstimateSource.EXTRAPOLATED)."
            ),
            (
                "timestamps_s derived as frame_id / sampling_rate_hz for strict monotonicity "
                "across period boundaries."
            ),
            (
                "events and phases_of_play are provider-derived Game Intelligence outputs, "
                "not raw ground truth."
            ),
        ),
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
        frame_flags=frame_flags,
        coordinate_spec=coord_spec,
        metadata=metadata,
        teams=teams,
        players=tuple(players),
        events=events_df,
    )
    extras = SkillCornerExtras(
        extrapolated_player_xy=ext_player_xy,
        player_estimate_source=player_est_src,
        extrapolated_ball_xy=ext_ball_xy,
        ball_estimate_source=ball_est_src,
        ball_z=ball_z,
        camera_polygon=cam_poly,
        camera_present=cam_present,
        phases_of_play=phases_df,
    )
    return tracking, extras
