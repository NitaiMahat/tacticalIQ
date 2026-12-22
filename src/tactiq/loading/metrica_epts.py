"""Custom FIFA EPTS loader for Metrica Sports Sample Game 3 (no kloppy dependency)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tactiq.coordinates import DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M
from tactiq.loading.metrica import (
    _compute_frame_flags,
    _infer_gk_and_attacking_direction,
    _load_source_checksums,
)
from tactiq.tracking import (
    CoordinateSpec,
    MatchMetadata,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    classify_coord_pairs,
)


@dataclass(frozen=True)
class _DataFormatBlock:
    start_frame: int
    end_frame: int
    player_ids: tuple[str, ...]  # positional slot order in tracking.txt


def _tag(el: ET.Element) -> str:
    """Strip optional XML namespace prefix."""
    return el.tag.split("}", 1)[-1] if "}" in el.tag else el.tag


def _find_child_text(parent: ET.Element, child_name: str) -> str | None:
    for el in parent:
        if _tag(el) == child_name and el.text is not None:
            text = el.text.strip()
            return text if text else None
    return None


def _parse_epts_metadata(
    xml_path: Path,
) -> tuple[
    float,
    float,
    float,
    list[tuple[int, int, int]],
    list[dict[str, str | None]],
    list[dict[str, str | None]],
    list[_DataFormatBlock],
    str,
    list[str],
]:
    """Parse EPTS metadata.xml into frame rate, pitch dims, periods, teams, players, blocks."""
    root = ET.parse(xml_path).getroot()

    # Global config: FrameRate & half boundaries
    frame_rate = 25.0
    global_params: dict[str, str | None] = {}
    for el in root.iter():
        t = _tag(el)
        if t == "FrameRate" and el.text and el.text.strip():
            frame_rate = float(el.text.strip())
        elif t == "ProviderGlobalParameters":
            for param in el:
                if _tag(param) == "ProviderParameter":
                    name = _find_child_text(param, "Name")
                    val = _find_child_text(param, "Value")
                    if name is not None:
                        global_params[name] = val

    period_ranges: list[tuple[int, int, int]] = []
    for period_num, prefix in [
        (1, "first_half"),
        (2, "second_half"),
        (3, "first_extra_half"),
        (4, "second_extra_half"),
    ]:
        s_raw = global_params.get(f"{prefix}_start")
        e_raw = global_params.get(f"{prefix}_end")
        if s_raw and e_raw:
            period_ranges.append((period_num, int(s_raw), int(e_raw)))

    # Field size & coordinate unit
    pitch_length = DEFAULT_PITCH_LENGTH_M
    pitch_width = DEFAULT_PITCH_WIDTH_M
    coord_unit = "normalized"
    for el in root.iter():
        if _tag(el) == "FieldSize":
            w_txt = _find_child_text(el, "Width")
            h_txt = _find_child_text(el, "Height")
            if w_txt is not None:
                pitch_length = float(w_txt)
            if h_txt is not None:
                pitch_width = float(h_txt)
        elif _tag(el) == "Channel":
            u_txt = _find_child_text(el, "Unit")
            if u_txt is not None:
                coord_unit = u_txt.lower()

    # Teams (preserve XML order: first -> "home", second -> "away")
    raw_teams: list[dict[str, str | None]] = []
    xml_dir_notes: list[str] = []
    for el in root.iter():
        if _tag(el) == "Team":
            tid = el.attrib.get("id", "")
            tname = _find_child_text(el, "Name")
            attack_h1 = None
            for sub in el.iter():
                if _tag(sub) == "ProviderParameter":
                    pname = _find_child_text(sub, "Name")
                    if pname == "attack_direction_first_half":
                        attack_h1 = _find_child_text(sub, "Value")
            raw_teams.append({"xml_id": tid, "name": tname, "attack_h1": attack_h1})
            if attack_h1:
                xml_dir_notes.append(
                    f"XML team {tid} ({tname}) attack_direction_first_half={attack_h1}"
                )

    # Players (all players declared in XML, preserving declaration order)
    raw_players: list[dict[str, str | None]] = []
    for el in root.iter():
        if _tag(el) == "Player":
            raw_players.append(
                {
                    "xml_id": el.attrib.get("id", ""),
                    "team_xml_id": el.attrib.get("teamId", ""),
                    "name": _find_child_text(el, "Name"),
                    "shirt": _find_child_text(el, "ShirtNumber"),
                }
            )

    # Map PlayerChannel id -> playerId
    channel_to_player: dict[str, str] = {
        el.attrib["id"]: el.attrib["playerId"]
        for el in root.iter()
        if _tag(el) == "PlayerChannel" and "id" in el.attrib and "playerId" in el.attrib
    }

    # Parse dynamic DataFormatSpecification blocks (substitutions alter positional mapping)
    format_blocks: list[_DataFormatBlock] = []
    for spec in (el for el in root.iter() if _tag(el) == "DataFormatSpecification"):
        s_frame = int(spec.attrib["startFrame"])
        e_frame = int(spec.attrib["endFrame"])
        split_regs = [c for c in spec if _tag(c) == "SplitRegister"]
        if not split_regs:
            raise ValueError(
                f"Missing SplitRegister in DataFormatSpecification {s_frame}..{e_frame}"
            )
        inner_splits = [c for c in split_regs[0] if _tag(c) == "SplitRegister"]
        pids: list[str] = []
        for sr in inner_splits:
            refs = [r.attrib["playerChannelId"] for r in sr if _tag(r) == "PlayerChannelRef"]
            if not refs:
                raise ValueError(f"Empty PlayerChannelRef group in spec {s_frame}..{e_frame}")
            pid = channel_to_player.get(refs[0])
            if pid is None:
                raise ValueError(
                    f"Unknown playerChannelId={refs[0]!r} in spec {s_frame}..{e_frame}"
                )
            pids.append(pid)
        format_blocks.append(_DataFormatBlock(s_frame, e_frame, tuple(pids)))

    format_blocks.sort(key=lambda b: b.start_frame)
    return (
        frame_rate,
        pitch_length,
        pitch_width,
        period_ranges,
        raw_teams,
        raw_players,
        format_blocks,
        coord_unit,
        xml_dir_notes,
    )


def _format_json_subtypes(subtypes: object) -> tuple[str | float, str | None]:
    """Normalize JSON `subtypes` (None | dict | list[dict]) to `(label, raw_json)`."""
    if subtypes is None:
        return float("nan"), None
    raw_json = json.dumps(subtypes)
    if isinstance(subtypes, dict):
        return str(subtypes.get("name", "")), raw_json
    if isinstance(subtypes, list):
        names = [str(s.get("name", "")) for s in subtypes if isinstance(s, dict) and s.get("name")]
        return ("-".join(names) if names else float("nan")), raw_json
    return str(subtypes), raw_json


def _parse_epts_events_json(
    json_path: Path,
    match_id: str,
    team_xml_to_id: dict[str, str],
) -> pd.DataFrame:
    """Parse nested Metrica EPTS events JSON preserving raw fields and frame alignment."""
    doc = json.loads(json_path.read_text(encoding="utf-8-sig"))
    items = doc["data"] if isinstance(doc, dict) and "data" in doc else doc
    rows: list[dict[str, object]] = []
    for pos, ev in enumerate(items):
        team_obj = ev.get("team") or {}
        team_xml = team_obj.get("id")
        team_name = team_obj.get("name")
        type_obj = ev.get("type") or {}
        ev_type = type_obj.get("name") if isinstance(type_obj, dict) else type_obj
        type_id = type_obj.get("id") if isinstance(type_obj, dict) else None
        subtype_label, subtypes_raw = _format_json_subtypes(ev.get("subtypes"))

        start = ev.get("start") or {}
        end = ev.get("end") or {}
        sf = start.get("frame")
        ef = end.get("frame")
        from_obj = ev.get("from") or {}
        to_obj = ev.get("to") or {}

        ef_raw = int(ef) if ef is not None else -1
        is_sentinel = (ef == 0) and (end.get("time") == 0.0) and (sf is not None and int(sf) > 0)

        rows.append(
            {
                "event_idx": int(ev.get("index", pos)),
                "match_id": match_id,
                "period": int(ev["period"]) if ev.get("period") is not None else -1,
                "team_id": team_xml_to_id.get(str(team_xml), str(team_xml).lower()),
                "team_raw": team_xml,
                "team_name": team_name,
                "type": ev_type,
                "type_id": type_id,
                "subtype": subtype_label,
                "subtypes_raw": subtypes_raw,
                "start_frame_id": int(sf) if sf is not None else pd.NA,
                "start_time_s": float(start["time"])
                if start.get("time") is not None
                else float("nan"),
                "end_frame_raw": ef_raw,
                "end_frame_id": pd.NA if (ef is None or is_sentinel) else int(ef),
                "end_time_s": float(end["time"]) if end.get("time") is not None else float("nan"),
                "is_zero_end_frame_sentinel": is_sentinel,
                "from_player_id": from_obj.get("id"),
                "from_player_name": from_obj.get("name"),
                "to_player_id": to_obj.get("id"),
                "to_player_name": to_obj.get("name"),
                "start_x": float(start["x"]) if start.get("x") is not None else float("nan"),
                "start_y": float(start["y"]) if start.get("y") is not None else float("nan"),
                "end_x": float(end["x"]) if end.get("x") is not None else float("nan"),
                "end_y": float(end["y"]) if end.get("y") is not None else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["start_frame_id"] = df["start_frame_id"].astype("Int64")
        df["end_frame_id"] = df["end_frame_id"].astype("Int64")
        df["event_idx"] = df["event_idx"].astype(np.int32)
        df["period"] = df["period"].astype(np.int64)
        df["end_frame_raw"] = df["end_frame_raw"].astype(np.int64)
    return df


def _find_epts_files(
    match_dir: Path,
    metadata_xml: Path | None,
    tracking_txt: Path | None,
    events_json: Path | None,
) -> tuple[Path, Path, Path | None]:
    if metadata_xml is None:
        matches = sorted(match_dir.glob("*metadata*.xml"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 metadata XML in {match_dir}, found {len(matches)}"
            )
        metadata_xml = matches[0]
    if tracking_txt is None:
        matches = sorted(match_dir.glob("*tracking*.txt"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 tracking txt in {match_dir}, found {len(matches)}"
            )
        tracking_txt = matches[0]
    if events_json is None:
        matches = sorted(match_dir.glob("*events*.json"))
        events_json = matches[0] if len(matches) == 1 else None
    return metadata_xml, tracking_txt, events_json


def _parse_pair(token: str) -> tuple[float, float]:
    xs, ys = token.split(",", 1)
    return float(xs), float(ys)


def load_metrica_epts_match(
    match_dir: Path | str | None = None,
    *,
    metadata_xml: Path | str | None = None,
    tracking_txt: Path | str | None = None,
    events_json: Path | str | None = None,
    match_id: str | None = None,
    dtype: np.dtype | type = np.float32,
    verify_checksums: bool = False,
) -> TrackingData:
    """Load a Metrica Sports FIFA EPTS match (Sample Game 3 format) into TrackingData.

    Preserves raw normalized coordinates without clipping or interpolation,
    handles dynamic `DataFormatSpecification` player-slot mappings across
    substitutions, parses nested JSON events (including `CARRY`), marks GK hints
    and attacking directions explicitly as `inferred_gk`, and leaves
    `ParticipationStatus` as `UNKNOWN`.
    """
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, got {out_dtype}")

    if match_dir is None:
        if metadata_xml is None or tracking_txt is None:
            raise ValueError("Provide match_dir or explicit metadata_xml and tracking_txt paths")
        resolved_dir = Path(metadata_xml).parent
    else:
        resolved_dir = Path(match_dir)

    xml_path, txt_path, json_path = _find_epts_files(
        resolved_dir,
        Path(metadata_xml) if metadata_xml is not None else None,
        Path(tracking_txt) if tracking_txt is not None else None,
        Path(events_json) if events_json is not None else None,
    )
    resolved_match_id = match_id or f"metrica_{resolved_dir.name}"
    files_for_checksum = [xml_path, txt_path] + ([json_path] if json_path else [])
    checksums = _load_source_checksums(resolved_dir, files_for_checksum, verify=verify_checksums)

    (
        frame_rate,
        pitch_length_m,
        pitch_width_m,
        period_ranges,
        raw_teams,
        raw_players,
        format_blocks,
        coord_unit,
        xml_dir_notes,
    ) = _parse_epts_metadata(xml_path)

    if coord_unit != "normalized":
        raise ValueError(f"Expected normalized EPTS coordinates, got unit={coord_unit!r}")
    if len(raw_teams) < 2:
        raise ValueError(f"Expected at least 2 teams in metadata XML, found {len(raw_teams)}")
    if not format_blocks:
        raise ValueError("No DataFormatSpecification blocks found in metadata XML")

    # Map XML team IDs -> canonical team_id ("home" / "away" for first two teams)
    canonical_names = ["home", "away"]
    team_xml_to_id: dict[str, str] = {}
    for i, t in enumerate(raw_teams):
        cid = canonical_names[i] if i < len(canonical_names) else str(t["xml_id"]).lower()
        team_xml_to_id[str(t["xml_id"])] = cid

    # Stable player slots for all players declared in XML (preserving declaration order)
    players: list[PlayerMetadata] = []
    pid_to_slot: dict[str, int] = {}
    team_slots: dict[str, list[int]] = {cid: [] for cid in team_xml_to_id.values()}
    for slot, p in enumerate(raw_players):
        xml_pid = str(p["xml_id"])
        tid = team_xml_to_id[str(p["team_xml_id"])]
        shirt_txt = p["shirt"]
        jersey: int | str | None = (
            int(shirt_txt) if (shirt_txt is not None and shirt_txt.isdigit()) else shirt_txt
        )
        players.append(
            PlayerMetadata(
                slot_index=slot,
                player_id=xml_pid,
                team_id=tid,
                jersey_number=jersey,
                provider_label=str(p["name"] or xml_pid),
                role_hint=None,
                role_source="unknown",
            )
        )
        pid_to_slot[xml_pid] = slot
        team_slots[tid].append(slot)

    # Pre-resolve DataFormatSpecification block slot arrays
    block_slots = [
        (b.start_frame, b.end_frame, [pid_to_slot[pid] for pid in b.player_ids])
        for b in format_blocks
    ]

    # Count non-empty lines first to allocate exact dense arrays once
    with txt_path.open("r", encoding="utf-8-sig") as f:
        n_frames = sum(1 for ln in f if ln.strip())

    n_players = len(players)
    frame_ids = np.empty(n_frames, dtype=np.int32)
    player_xy_f64 = np.full((n_frames, n_players, 2), np.nan, dtype=np.float64)
    ball_xy_f64 = np.full((n_frames, 2), np.nan, dtype=np.float64)

    block_idx = 0
    b_start, b_end, b_slot_list = block_slots[0]
    row_i = 0
    with txt_path.open("r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(":")
            if len(parts) != 3:
                raise ValueError(
                    f"Malformed EPTS line {row_i + 1}: expected 3 colon-separated fields"
                )
            fid = int(parts[0])
            frame_ids[row_i] = fid

            # Advance DataFormatSpecification block when crossing startFrame/endFrame
            while fid > b_end and block_idx + 1 < len(block_slots):
                block_idx += 1
                b_start, b_end, b_slot_list = block_slots[block_idx]
            if not (b_start <= fid <= b_end):
                raise ValueError(f"Frame {fid} outside all DataFormatSpecification ranges")

            p_tokens = parts[1].split(";")
            if len(p_tokens) != len(b_slot_list):
                raise ValueError(
                    f"Frame {fid}: expected {len(b_slot_list)} player pairs from XML spec, "
                    f"got {len(p_tokens)}"
                )
            for slot, tok in zip(b_slot_list, p_tokens, strict=True):
                px, py = _parse_pair(tok)
                player_xy_f64[row_i, slot, 0] = px
                player_xy_f64[row_i, slot, 1] = py

            ball_tok = parts[2]
            if ball_tok:
                bx, by = _parse_pair(ball_tok)
                ball_xy_f64[row_i, 0] = bx
                ball_xy_f64[row_i, 1] = by
            row_i += 1

    # Timestamps derived from frame_id / FrameRate (verified against events.json to <1e-12 s)
    dt_s = 1.0 / frame_rate if frame_rate > 0 else 0.04
    timestamps_s = frame_ids.astype(np.float64) * dt_s

    # Assign match periods from XML ProviderGlobalParameters
    periods = np.zeros(n_frames, dtype=np.uint8)
    for p_num, p_start, p_end in period_ranges:
        periods[(frame_ids >= p_start) & (frame_ids <= p_end)] = np.uint8(p_num)

    player_obs_status = classify_coord_pairs(player_xy_f64)
    ball_obs_status = classify_coord_pairs(ball_xy_f64)
    player_part_status = np.full((n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8)

    # Infer GK hints & attacking directions explicitly marked as inferred_gk
    teams_list: list[TeamMetadata] = []
    for t in raw_teams:
        xml_tid = str(t["xml_id"])
        cid = team_xml_to_id[xml_tid]
        gk_slot, dirs = _infer_gk_and_attacking_direction(
            player_xy_f64, player_obs_status, periods, players, cid
        )
        if gk_slot is not None:
            pm = players[gk_slot]
            players[gk_slot] = PlayerMetadata(
                slot_index=pm.slot_index,
                player_id=pm.player_id,
                team_id=pm.team_id,
                jersey_number=pm.jersey_number,
                provider_label=pm.provider_label,
                role_hint="goalkeeper",
                role_source="inferred_gk",
            )
        teams_list.append(
            TeamMetadata(
                team_id=cid,
                raw_label=xml_tid,
                name=t["name"],
                attacking_direction_by_period=dirs,
            )
        )

    frame_flags = _compute_frame_flags(
        player_xy_f64,
        player_obs_status,
        ball_xy_f64,
        ball_obs_status,
        periods,
        team_slots,
    )

    events_df = None
    if json_path is not None:
        events_df = _parse_epts_events_json(
            json_path, match_id=resolved_match_id, team_xml_to_id=team_xml_to_id
        )

    coord_spec = CoordinateSpec(
        unit="normalized",
        origin="top_left",
        x_direction="right",
        y_direction="down",
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        pitch_dimensions_source="provider_documented",
        nominal_bounds=((0.0, 1.0), (0.0, 1.0)),
        is_clipped=False,
        is_direction_normalized=False,
    )

    notes = (
        "Raw normalized EPTS coordinates preserved without clipping or interpolation.",
        f"Team mapping: {team_xml_to_id}.",
        f"Parsed {len(format_blocks)} dynamic DataFormatSpecification player-slot blocks.",
        "ParticipationStatus is UNKNOWN for all slots (no authoritative lineup/sub status array).",
        "GK hints and attacking directions are tagged source='inferred_gk'.",
        *xml_dir_notes,
    )
    meta = MatchMetadata(
        match_id=resolved_match_id,
        provider="metrica",
        source_checksums=checksums,
        sampling_rate_hz=frame_rate,
        nominal_dt_s=dt_s,
        schema_version="1.0.0",
        ingestion_version="0.1.0",
        source_format="metrica_epts_v1",
        notes=notes,
    )

    return TrackingData(
        player_xy=player_xy_f64.astype(out_dtype, copy=True),
        player_obs_status=player_obs_status,
        player_part_status=player_part_status,
        ball_xy=ball_xy_f64.astype(out_dtype, copy=True),
        ball_obs_status=ball_obs_status,
        frame_ids=frame_ids,
        timestamps_s=timestamps_s,
        periods=periods,
        frame_flags=frame_flags,
        coordinate_spec=coord_spec,
        metadata=meta,
        teams=tuple(teams_list),
        players=tuple(players),
        events=events_df,
    )
