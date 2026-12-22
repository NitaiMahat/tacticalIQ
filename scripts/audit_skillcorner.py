"""Read-only audit of downloaded SkillCorner Open Data matches (Phase 8)."""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data/raw/skillcorner"
OUT_JSON = ROOT / "reports/data_audit/skillcorner_audit.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_ts_seconds(ts: str | None) -> float | None:
    if not ts:
        return None
    parts = ts.split(":")
    if len(parts) != 3:
        return None
    return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Return lengths of contiguous True runs in a 1D boolean array."""
    if len(mask) == 0 or not mask.any():
        return np.empty(0, dtype=np.int64)
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return ends - starts


def _audit_match(mdir: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    checksums_ok = True
    for rec in manifest:
        fp = mdir / rec["file"]
        if not fp.exists() or _sha256_file(fp) != rec["sha256"]:
            checksums_ok = False
            break

    mid = mdir.name.replace("match_", "")
    meta = json.loads((mdir / f"{mid}_match.json").read_text(encoding="utf-8"))
    pitch_l = float(meta["pitch_length"])
    pitch_w = float(meta["pitch_width"])
    home_id = int(meta["home_team"]["id"])
    home_side = meta.get("home_team_side", [])

    # Build player lookup
    players_meta: dict[int, dict[str, object]] = {}
    gk_ids: set[int] = set()
    pt_spans: dict[int, list[tuple[int, int, int]]] = {}  # pid -> [(period, s, e)]
    players_missing_pt = 0
    for p in meta["players"]:
        pid = int(p["id"])
        tid = int(p["team_id"])
        role = (p.get("player_role") or {}).get("acronym")
        if role == "GK":
            gk_ids.add(pid)
        players_meta[pid] = {
            "team_id": tid,
            "is_home": tid == home_id,
            "is_gk": role == "GK",
            "role": role,
        }
        pt = p.get("playing_time") or {}
        by_p = pt.get("by_period") or []
        spans = []
        for bp in by_p:
            s_f = bp.get("start_frame")
            e_f = bp.get("end_frame")
            if s_f is not None and e_f is not None:
                pnum = 1 if bp.get("name") == "period_1" else 2
                spans.append((pnum, int(s_f), int(e_f)))
        if spans:
            pt_spans[pid] = spans
        else:
            players_missing_pt += 1

    # Single streaming pass over tracking_extrapolated.jsonl
    n_lines = 0
    n_in_period = 0
    n_empty_in_period = 0
    n_populated = 0
    n_cam_poly_present = 0
    period_counts: Counter[int | None] = Counter()
    period_frame_bounds: dict[int, list[int]] = {}
    frame_ids: list[int] = []
    in_period_ts: list[tuple[int, int, float]] = []

    unknown_pids: set[int] = set()
    det_flag_counter_player: Counter[object] = Counter()
    det_flag_counter_ball: Counter[object] = Counter()
    det_true_none_xy = 0
    det_false_none_xy = 0
    outside_pt_obs = 0

    # Ball tracking
    ball_none_xy_in_period = 0
    ball_det_true_in_period = 0
    ball_det_false_in_period = 0
    ball_z_present_in_period = 0
    ball_missing_mask: list[bool] = []
    ball_extrap_mask: list[bool] = []
    ball_x_min, ball_x_max = float("inf"), float("-inf")
    ball_y_min, ball_y_max = float("inf"), float("-inf")
    ball_oob = 0

    # Player counts per populated in-period frame
    h_tot_counts: list[int] = []
    a_tot_counts: list[int] = []
    h_det_counts: list[int] = []
    a_det_counts: list[int] = []
    h_out_det_counts: list[int] = []
    a_out_det_counts: list[int] = []

    # Coordinate bounds & spatial distribution of detected vs extrapolated (outfield only & all)
    px_min, px_max = float("inf"), float("-inf")
    py_min, py_max = float("inf"), float("-inf")
    p_oob_det = 0
    p_oob_ext = 0
    spatial = {
        "detected": Counter(),
        "extrapolated": Counter(),
    }
    abs_x_sums = {"detected": 0.0, "extrapolated": 0.0}
    abs_y_sums = {"detected": 0.0, "extrapolated": 0.0}
    n_by_cat = {"detected": 0, "extrapolated": 0}

    # GK x sums by (team, period) for coordinate orientation verification
    gk_x_sums: dict[tuple[str, int], list[float]] = defaultdict(list)

    # Track per-player (period, frame) -> is_detected for gap-length stats inside playing_time
    player_det_timeline: dict[tuple[int, int], list[tuple[int, bool]]] = defaultdict(list)

    # Period-1/2 frame lists to check continuity
    in_period_frames: list[int] = []

    # Camera polygon edge x/y check (verify +y points toward top touchline)
    cam_y_top_gt_bot = 0
    cam_y_top_le_bot = 0

    jsonl_path = mdir / f"{mid}_tracking_extrapolated.jsonl"
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            obj = json.loads(line)
            fid = int(obj["frame"])
            frame_ids.append(fid)
            period = obj.get("period")
            period_counts[period] += 1
            pdata = obj.get("player_data") or []
            if pdata:
                n_populated += 1

            if period not in (1, 2):
                continue

            n_in_period += 1
            in_period_frames.append(fid)
            ts_s = _parse_ts_seconds(obj.get("timestamp"))
            if ts_s is not None:
                in_period_ts.append((period, fid, ts_s))

            if period not in period_frame_bounds:
                period_frame_bounds[period] = [fid, fid]
            else:
                period_frame_bounds[period][0] = min(period_frame_bounds[period][0], fid)
                period_frame_bounds[period][1] = max(period_frame_bounds[period][1], fid)

            cam_poly = obj.get("image_corners_projection") or {}
            if cam_poly.get("x_top_left") is not None:
                n_cam_poly_present += 1
                if (
                    cam_poly.get("y_top_left") is not None
                    and cam_poly.get("y_bottom_left") is not None
                ):
                    if float(cam_poly["y_top_left"]) > float(cam_poly["y_bottom_left"]):
                        cam_y_top_gt_bot += 1
                    else:
                        cam_y_top_le_bot += 1

            # Ball stats
            b = obj.get("ball_data") or {}
            bx, by, bz = b.get("x"), b.get("y"), b.get("z")
            bdet = b.get("is_detected")
            det_flag_counter_ball[bdet] += 1
            b_missing = bx is None or by is None
            ball_missing_mask.append(b_missing)
            if b_missing:
                ball_none_xy_in_period += 1
                ball_extrap_mask.append(False)
            else:
                bx_f, by_f = float(bx), float(by)
                ball_x_min = min(ball_x_min, bx_f)
                ball_x_max = max(ball_x_max, bx_f)
                ball_y_min = min(ball_y_min, by_f)
                ball_y_max = max(ball_y_max, by_f)
                if abs(bx_f) > pitch_l / 2.0 or abs(by_f) > pitch_w / 2.0:
                    ball_oob += 1
                if bdet is True:
                    ball_det_true_in_period += 1
                    ball_extrap_mask.append(False)
                elif bdet is False:
                    ball_det_false_in_period += 1
                    ball_extrap_mask.append(True)
                else:
                    ball_extrap_mask.append(False)
            if bz is not None:
                ball_z_present_in_period += 1

            if not pdata:
                n_empty_in_period += 1
                continue

            ht = at = hd = ad = ho = ao = 0
            for pe in pdata:
                pid = int(pe["player_id"])
                if pid not in players_meta:
                    unknown_pids.add(pid)
                    continue
                pm = players_meta[pid]
                is_det = pe.get("is_detected")
                det_flag_counter_player[is_det] += 1
                x, y = pe.get("x"), pe.get("y")
                if x is None or y is None:
                    if is_det is True:
                        det_true_none_xy += 1
                    else:
                        det_false_none_xy += 1
                    continue

                xf, yf = float(x), float(y)
                px_min = min(px_min, xf)
                px_max = max(px_max, xf)
                py_min = max(min(py_min, yf), -1e9)
                py_max = max(py_max, yf)
                oob = abs(xf) > pitch_l / 2.0 or abs(yf) > pitch_w / 2.0

                cat = "detected" if is_det is True else "extrapolated"
                n_by_cat[cat] += 1
                abs_x_sums[cat] += abs(xf)
                abs_y_sums[cat] += abs(yf)
                if oob:
                    if is_det is True:
                        p_oob_det += 1
                    else:
                        p_oob_ext += 1
                if abs(yf) > 18.0:
                    spatial[cat]["abs_y_gt_18"] += 1
                if abs(yf) > 22.0:
                    spatial[cat]["abs_y_gt_22"] += 1
                if abs(yf) > 26.0:
                    spatial[cat]["abs_y_gt_26"] += 1
                if abs(xf) > 35.0:
                    spatial[cat]["abs_x_gt_35"] += 1
                if abs(xf) > 40.0:
                    spatial[cat]["abs_x_gt_40"] += 1
                if abs(xf) <= 35.0 and abs(yf) <= 18.0:
                    spatial[cat]["central_x35_y18"] += 1

                if pm["is_home"]:
                    ht += 1
                    if is_det is True:
                        hd += 1
                        if not pm["is_gk"]:
                            ho += 1
                else:
                    at += 1
                    if is_det is True:
                        ad += 1
                        if not pm["is_gk"]:
                            ao += 1

                if pm["is_gk"] and is_det is True:
                    gk_x_sums[("home" if pm["is_home"] else "away", period)].append(xf)

                # Check playing_time containment
                spans = pt_spans.get(pid)
                in_pt = False
                if spans:
                    for pnum, s_f, e_f in spans:
                        if pnum == period and s_f <= fid <= e_f:
                            in_pt = True
                            break
                    if not in_pt:
                        outside_pt_obs += 1
                    else:
                        player_det_timeline[(pid, period)].append((fid, bool(is_det)))

            h_tot_counts.append(ht)
            a_tot_counts.append(at)
            h_det_counts.append(hd)
            a_det_counts.append(ad)
            h_out_det_counts.append(ho)
            a_out_det_counts.append(ao)

    # Frame/timestamp continuity
    f_arr = np.asarray(frame_ids, dtype=np.int64)
    n_dup_frames = int(len(f_arr) - len(np.unique(f_arr)))
    dts_by_period: Counter[float] = Counter()
    for p in (1, 2):
        pts = [(f, ts) for (pp, f, ts) in in_period_ts if pp == p]
        for (f0, t0_s), (f1, t1_s) in itertools.pairwise(pts):
            if f1 - f0 == 1:
                dts_by_period[round(t1_s - t0_s, 4)] += 1
    dom_dt = dts_by_period.most_common(1)[0][0] if dts_by_period else 0.1
    fps = round(1.0 / dom_dt, 2) if dom_dt > 0 else 0.0

    # Ball gap lengths
    b_miss_runs = _run_lengths(np.asarray(ball_missing_mask, dtype=bool))
    b_ext_runs = _run_lengths(np.asarray(ball_extrap_mask, dtype=bool))

    # Player off-screen (is_detected == False) gap lengths strictly inside playing_time
    p_gap_runs: list[int] = []
    for seq in player_det_timeline.values():
        seq.sort(key=lambda item: item[0])
        fids_p = np.asarray([item[0] for item in seq], dtype=np.int64)
        not_det = np.asarray([not item[1] for item in seq], dtype=bool)
        # Break run if frame step != 1
        breaks = np.flatnonzero(np.diff(fids_p) != 1)
        start = 0
        for br in breaks:
            seg = not_det[start : br + 1]
            p_gap_runs.extend(_run_lengths(seg).tolist())
            start = br + 1
        p_gap_runs.extend(_run_lengths(not_det[start:]).tolist())
    p_gaps = np.asarray(p_gap_runs, dtype=np.int64)

    def _dist_summary(arr: list[int]) -> dict[str, float | int]:
        a = np.asarray(arr, dtype=np.int64)
        return {
            "min": int(a.min()),
            "p10": float(np.percentile(a, 10)),
            "median": float(np.median(a)),
            "mean": float(np.mean(a)),
            "max": int(a.max()),
            "frac_lt_10_pct": float(np.mean(a < 10) * 100.0),
            "frac_lt_11_pct": float(np.mean(a < 11) * 100.0),
        }

    def _gap_summary(arr: np.ndarray) -> dict[str, float | int]:
        if len(arr) == 0:
            return {"n_gaps": 0}
        secs = arr * dom_dt
        return {
            "n_gaps": len(arr),
            "mean_s": float(np.mean(secs)),
            "median_s": float(np.median(secs)),
            "p95_s": float(np.percentile(secs, 95)),
            "max_s": float(np.max(secs)),
            "total_frames": int(arr.sum()),
            "frac_gaps_ge_1s_pct": float(np.mean(secs >= 1.0) * 100.0),
            "frac_gaps_ge_5s_pct": float(np.mean(secs >= 5.0) * 100.0),
        }

    def _spatial_pct(cat: str) -> dict[str, float]:
        denom = n_by_cat[cat]
        if denom == 0:
            return {}
        return {
            "count": denom,
            "mean_abs_x_m": abs_x_sums[cat] / denom,
            "mean_abs_y_m": abs_y_sums[cat] / denom,
            "abs_y_gt_18_pct": spatial[cat]["abs_y_gt_18"] / denom * 100.0,
            "abs_y_gt_22_pct": spatial[cat]["abs_y_gt_22"] / denom * 100.0,
            "abs_y_gt_26_pct": spatial[cat]["abs_y_gt_26"] / denom * 100.0,
            "abs_x_gt_35_pct": spatial[cat]["abs_x_gt_35"] / denom * 100.0,
            "abs_x_gt_40_pct": spatial[cat]["abs_x_gt_40"] / denom * 100.0,
            "central_x35_y18_pct": spatial[cat]["central_x35_y18"] / denom * 100.0,
        }

    # GK orientation summary
    gk_orient = {
        f"{team}_p{period}": {
            "n_det": len(xs),
            "mean_x_m": float(np.mean(xs)) if xs else None,
        }
        for (team, period), xs in sorted(gk_x_sums.items())
    }

    # Compare dynamic_events / phases_of_play row counts
    de_rows = sum(1 for _ in (mdir / f"{mid}_dynamic_events.csv").open("r", encoding="utf-8")) - 1
    pp_rows = sum(1 for _ in (mdir / f"{mid}_phases_of_play.csv").open("r", encoding="utf-8")) - 1

    # Extrapolation rate given spatial bucket (P(is_detected=False | region))
    region_ext_rate = {}
    for key in (
        "abs_y_gt_18",
        "abs_y_gt_22",
        "abs_y_gt_26",
        "abs_x_gt_35",
        "abs_x_gt_40",
        "central_x35_y18",
    ):
        d_c = spatial["detected"][key]
        e_c = spatial["extrapolated"][key]
        tot = d_c + e_c
        region_ext_rate[key] = (e_c / tot * 100.0) if tot > 0 else None

    total_pf = n_by_cat["detected"] + n_by_cat["extrapolated"]
    runtime_s = time.perf_counter() - t0
    return {
        "match_id": int(mid),
        "fixture": f"{meta['home_team']['short_name']} vs {meta['away_team']['short_name']}",
        "date_time": meta["date_time"],
        "checksums_verified": checksums_ok,
        "pitch_length_m": pitch_l,
        "pitch_width_m": pitch_w,
        "home_team_side": home_side,
        "sampling_rate_hz": fps,
        "dominant_dt_s": dom_dt,
        "dt_counts": {str(k): v for k, v in dts_by_period.most_common(5)},
        "n_jsonl_lines": n_lines,
        "n_in_period_frames": n_in_period,
        "n_empty_in_period_frames": n_empty_in_period,
        "n_populated_frames": n_populated,
        "n_duplicate_frame_ids": n_dup_frames,
        "period_counts": {str(k): v for k, v in period_counts.items()},
        "period_frame_bounds": {str(k): v for k, v in sorted(period_frame_bounds.items())},
        "n_cam_poly_present_in_period": n_cam_poly_present,
        "cam_poly_pct_in_period": n_cam_poly_present / n_in_period * 100.0,
        "cam_y_top_gt_bottom_frames": cam_y_top_gt_bot,
        "cam_y_top_le_bottom_frames": cam_y_top_le_bot,
        "declared_players": len(players_meta),
        "declared_gk_count": len(gk_ids),
        "players_missing_playing_time": players_missing_pt,
        "unknown_player_ids_in_tracking": len(unknown_pids),
        "outside_playing_time_obs": outside_pt_obs,
        "det_flag_values_player": {str(k): v for k, v in det_flag_counter_player.items()},
        "det_flag_values_ball": {str(k): v for k, v in det_flag_counter_ball.items()},
        "det_true_none_xy": det_true_none_xy,
        "det_false_none_xy": det_false_none_xy,
        "player_extrapolated_rate_pct": n_by_cat["extrapolated"] / total_pf * 100.0,
        "player_xy_bounds_m": {
            "x_min": px_min,
            "x_max": px_max,
            "y_min": py_min,
            "y_max": py_max,
            "oob_detected_player_frames": p_oob_det,
            "oob_extrapolated_player_frames": p_oob_ext,
        },
        "ball_stats_in_period": {
            "missing_xy_frames": ball_none_xy_in_period,
            "missing_xy_pct": ball_none_xy_in_period / n_in_period * 100.0,
            "detected_true_frames": ball_det_true_in_period,
            "detected_true_pct": ball_det_true_in_period / n_in_period * 100.0,
            "extrapolated_false_frames": ball_det_false_in_period,
            "extrapolated_false_pct": ball_det_false_in_period / n_in_period * 100.0,
            "z_present_pct": ball_z_present_in_period / n_in_period * 100.0,
            "x_min": ball_x_min,
            "x_max": ball_x_max,
            "y_min": ball_y_min,
            "y_max": ball_y_max,
            "oob_frames": ball_oob,
            "missing_gaps": _gap_summary(b_miss_runs),
            "extrapolated_gaps": _gap_summary(b_ext_runs),
        },
        "counts_per_frame": {
            "home_total_present": _dist_summary(h_tot_counts),
            "away_total_present": _dist_summary(a_tot_counts),
            "home_detected_all": _dist_summary(h_det_counts),
            "away_detected_all": _dist_summary(a_det_counts),
            "home_detected_outfield": _dist_summary(h_out_det_counts),
            "away_detected_outfield": _dist_summary(a_out_det_counts),
        },
        "spatial_distribution": {
            "detected": _spatial_pct("detected"),
            "extrapolated": _spatial_pct("extrapolated"),
            "extrapolation_rate_given_region_pct": region_ext_rate,
        },
        "player_extrapolated_gaps_in_pt": _gap_summary(p_gaps),
        "gk_mean_x_orientation_check": gk_orient,
        "companion_csv_rows": {
            "dynamic_events": de_rows,
            "phases_of_play": pp_rows,
        },
        "audit_runtime_s": round(runtime_s, 2),
    }


def main() -> None:
    match_dirs = sorted(p for p in SC_ROOT.glob("match_*") if p.is_dir())
    if not match_dirs:
        raise SystemExit(f"No downloaded matches under {SC_ROOT}")

    results = []
    for mdir in match_dirs:
        print(f"Auditing {mdir.name}...")
        res = _audit_match(mdir)
        results.append(res)
        cs = res["counts_per_frame"]
        bs = res["ball_stats_in_period"]
        sp = res["spatial_distribution"]["extrapolation_rate_given_region_pct"]
        print(
            f"  {res['fixture']} | sha_ok={res['checksums_verified']} | "
            f"{res['pitch_length_m']}x{res['pitch_width_m']}m @ {res['sampling_rate_hz']}Hz | "
            f"lines={res['n_jsonl_lines']} in_period={res['n_in_period_frames']} "
            f"empty_in_p={res['n_empty_in_period_frames']} ({res['audit_runtime_s']:.1f}s)"
        )
        print(
            f"  player extrap={res['player_extrapolated_rate_pct']:.2f}% | "
            f"H out det <10: {cs['home_detected_outfield']['frac_lt_10_pct']:.1f}% | "
            f"A out det <10: {cs['away_detected_outfield']['frac_lt_10_pct']:.1f}% | "
            f"ball miss={bs['missing_xy_pct']:.2f}% extrap={bs['extrapolated_false_pct']:.2f}%"
        )
        print(
            f"  P(extrap | region): central={sp['central_x35_y18']:.1f}% | "
            f"|y|>18={sp['abs_y_gt_18']:.1f}% | |y|>22={sp['abs_y_gt_22']:.1f}% | "
            f"|y|>26={sp['abs_y_gt_26']:.1f}% | |x|>35={sp['abs_x_gt_35']:.1f}% | "
            f"|x|>40={sp['abs_x_gt_40']:.1f}%"
        )
        print(
            f"  GK check (home_side={res['home_team_side']}): {res['gk_mean_x_orientation_check']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "repo": "SkillCorner/opendata",
                "pinned_commit": "4340d274572876239c154c90bc507a9b3250a656",
                "license": "MIT",
                "matches": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
