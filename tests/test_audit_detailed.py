"""Offline unit tests for detailed tracking audit diagnostics."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from scripts.audit_metrica_detailed import (
    analyze_ball_missingness,
    analyze_out_of_bounds,
    analyze_player_counts,
    analyze_players,
    analyze_substitution_boundaries,
    find_true_intervals,
    verify_manifest_checksums,
)


def _make_headers(team: str, jerseys: list[str], players: list[str]) -> list[list[str]]:
    row1 = ["", "", ""]
    row2 = ["", "", ""]
    row3 = ["Period", "Frame", "Time [s]"]
    for jersey, pid in zip(jerseys, players, strict=True):
        row1.extend([team, ""])
        row2.extend([jersey, ""])
        row3.extend([pid, ""])
    row1.extend(["", ""])
    row2.extend(["", ""])
    row3.extend(["Ball", ""])
    return [row1, row2, row3]


def test_find_true_intervals_handles_edges_and_empty():
    frames = np.array([1, 2, 3, 4, 5])
    times = frames * 0.04
    periods = np.array([1, 1, 1, 2, 2])

    ivs = find_true_intervals(np.array([True, True, False, True, True]), frames, times, periods)
    assert len(ivs) == 2
    assert (ivs[0].start_frame, ivs[0].end_frame, ivs[0].length_frames) == (1, 2, 2)
    assert (ivs[1].start_frame, ivs[1].end_frame, ivs[1].length_frames) == (4, 5, 2)
    assert find_true_intervals(np.zeros(5, dtype=bool), frames, times, periods) == []


def test_player_intervals_substitution_and_exact_overlap():
    players = [f"Player{i}" for i in range(1, 13)]
    jerseys = [str(i) for i in range(1, 13)]
    headers = _make_headers("Home", jerseys, players)
    rows = []
    # 4 frames: P1 exits after frame 2, P12 enters at frame 2 -> 1-frame exact overlap
    for f in (1, 2, 3, 4):
        rec = {"Period": 1, "Frame": f, "Time [s]": f * 0.04}
        for i in range(1, 11):
            rec[f"Player{i}_x"] = 0.5
            rec[f"Player{i}_y"] = 0.5
        rec["Player11_x"] = 0.1
        rec["Player11_y"] = 0.5
        if f <= 2:
            rec["Player1_x"], rec["Player1_y"] = 0.495, 0.98
        else:
            rec["Player1_x"], rec["Player1_y"] = np.nan, np.nan
        if f >= 2:
            rec["Player12_x"], rec["Player12_y"] = 0.495, 0.98
        else:
            rec["Player12_x"], rec["Player12_y"] = np.nan, np.nan
        rec["Ball_x"], rec["Ball_y"] = (0.5, 0.5) if f != 2 else (np.nan, np.nan)
        rows.append(rec)

    df = pd.DataFrame(rows)
    events = pd.DataFrame(
        [
            {
                "Team": "Home",
                "Type": "BALL OUT",
                "Subtype": np.nan,
                "Period": 1,
                "Start Frame": 1,
                "Start Time [s]": 0.04,
                "End Frame": 1,
                "End Time [s]": 0.04,
                "From": "Player1",
                "To": np.nan,
                "Start X": 0.5,
                "Start Y": 0.5,
                "End X": 0.5,
                "End Y": 0.5,
            }
        ]
    )

    pdf, ivs = analyze_players(df, headers, "Home")
    assert len(pdf) == 12
    assert len(ivs["Player1"]) == 1
    assert pdf.loc[pdf["player_id"] == "Player1", "missing_within_span"].iat[0] == 0

    pairs = analyze_substitution_boundaries(pdf, "Home")
    assert len(pairs) == 1
    assert pairs[0]["out_player"] == "Player1"
    assert pairs[0]["in_player"] == "Player12"
    assert pairs[0]["overlap_frames"] == 1
    assert pairs[0]["gap_frames"] == 0

    counts = analyze_player_counts(df, headers, "Home", events)
    assert counts["distribution"][11]["frames"] == 3
    assert counts["distribution"][12]["frames"] == 1
    assert len(counts["unusual_intervals"]) == 1
    overlap = counts["unusual_intervals"][0]["overlap_positions"][0]
    assert overlap["exact_xy_equal"] is True
    assert overlap["dist_norm"] == 0.0


def test_ball_missingness_separates_post_event_tail():
    df = pd.DataFrame(
        {
            "Period": [1, 1, 1, 1, 1, 1],
            "Frame": [1, 2, 3, 4, 5, 6],
            "Time [s]": [0.04, 0.08, 0.12, 0.16, 0.20, 0.24],
            "Ball_x": [0.5, np.nan, np.nan, 0.5, np.nan, np.nan],
            "Ball_y": [0.5, np.nan, np.nan, 0.5, np.nan, np.nan],
        }
    )
    events = pd.DataFrame(
        [
            {
                "Team": "Home",
                "Type": "BALL OUT",
                "Subtype": np.nan,
                "Period": 1,
                "Start Frame": 1,
                "Start Time [s]": 0.04,
                "End Frame": 1,
                "End Time [s]": 0.04,
            },
            {
                "Team": "Away",
                "Type": "PASS",
                "Subtype": np.nan,
                "Period": 1,
                "Start Frame": 4,
                "Start Time [s]": 0.16,
                "End Frame": 4,
                "End Time [s]": 0.16,
            },
        ]
    )
    res = analyze_ball_missingness(df, events)
    assert res["missing_frames"] == 4
    assert res["num_missing_intervals"] == 2
    assert res["tail_missing_frames"] == 2
    cats = set(res["contexts_df"]["context_category"].tolist())
    assert "After BALL OUT" in cats
    assert "Post-final-event tail (after last event)" in cats


def test_out_of_bounds_detects_exact_clamp_and_ball_overshoot():
    h_headers = _make_headers("Home", ["1"], ["Player1"])
    a_headers = _make_headers("Away", ["15"], ["Player15"])
    home = pd.DataFrame(
        {
            "Period": [1, 1, 1],
            "Frame": [1, 2, 3],
            "Time [s]": [0.04, 0.08, 0.12],
            "Player1_x": [0.5, 0.5, -0.02],
            "Player1_y": [1.05, 0.5, -0.05],
            "Ball_x": [0.5, 1.06, 0.5],
            "Ball_y": [0.5, 0.5, 0.5],
        }
    )
    away = pd.DataFrame(
        {
            "Period": [1, 1, 1],
            "Frame": [1, 2, 3],
            "Time [s]": [0.04, 0.08, 0.12],
            "Player15_x": [0.5, 0.5, 0.5],
            "Player15_y": [0.5, 0.5, 0.5],
            "Ball_x": [0.5, 1.06, 0.5],
            "Ball_y": [0.5, 0.5, 0.5],
        }
    )
    events = pd.DataFrame(
        [
            {
                "Team": "Home",
                "Type": "BALL OUT",
                "Subtype": np.nan,
                "Period": 1,
                "Start Frame": 2,
                "Start Time [s]": 0.08,
                "End Frame": 2,
                "End Time [s]": 0.08,
                "Start X": 0.99,
                "Start Y": 0.5,
                "End X": 1.06,
                "End Y": 0.5,
            }
        ]
    )
    res = analyze_out_of_bounds(home, h_headers, away, a_headers, events)
    assert res["home_players_affected"] == 1
    assert res["away_players_affected"] == 0
    assert res["player_exact_y_neg005"] == 1
    assert res["player_exact_y_pos105"] == 1
    assert res["overshoot_summary"]["Player"]["==0.05"] == 2
    assert res["overshoot_summary"]["Ball"][">0.05"] == 1
    assert res["events_end_oob_count"] == 1


def test_verify_manifest_checksums(tmp_path):
    raw_file = tmp_path / "sample.csv"
    payload = b"Period,Frame,Time [s]\n1,1,0.04\n"
    raw_file.write_bytes(payload)
    manifest = [
        {
            "file": "sample.csv",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    checks = verify_manifest_checksums(tmp_path)
    assert len(checks) == 1
    assert checks[0]["sha256_match"] is True
    assert checks[0]["size_match"] is True
