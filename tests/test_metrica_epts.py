"""Unit and integration tests for the custom Metrica FIFA EPTS Game 3 loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tactiq import FrameFlag, ObservationStatus, ParticipationStatus
from tactiq.loading import load_metrica_epts_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]
GAME_3_DIR = ROOT / "data/raw/metrica/game_3"


def _write_epts_fixture(directory: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="utf-8"?>
<main xmlns:tns="FIFADataTransferFormatEPTSNamespace/FIFADataTransferFormatEPTS">
  <Metadata>
    <GlobalConfig>
      <FrameRate>25</FrameRate>
      <ProviderGlobalParameters>
        <ProviderParameter><Name>first_half_start</Name><Value>1</Value></ProviderParameter>
        <ProviderParameter><Name>first_half_end</Name><Value>2</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_start</Name><Value>3</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_end</Name><Value>4</Value></ProviderParameter>
      </ProviderGlobalParameters>
    </GlobalConfig>
    <Sessions>
      <Session>
        <MatchParameters>
          <FieldSize><Width>105</Width><Height>68</Height></FieldSize>
        </MatchParameters>
      </Session>
    </Sessions>
    <Teams>
      <Team id="FIFATMA">
        <Name>Team A</Name>
        <ProviderTeamsParameters>
          <ProviderParameter><Name>attack_direction_first_half</Name><Value>right_to_left</Value></ProviderParameter>
        </ProviderTeamsParameters>
      </Team>
      <Team id="FIFATMB">
        <Name>Team B</Name>
        <ProviderTeamsParameters>
          <ProviderParameter><Name>attack_direction_first_half</Name><Value>left_to_right</Value></ProviderParameter>
        </ProviderTeamsParameters>
      </Team>
    </Teams>
    <Players>
      <Player id="P1" teamId="FIFATMA"><Name>Player 1</Name><ShirtNumber>1</ShirtNumber></Player>
      <Player id="P2" teamId="FIFATMA"><Name>Player 2</Name><ShirtNumber>2</ShirtNumber></Player>
      <Player id="P3" teamId="FIFATMA"><Name>Player 3</Name><ShirtNumber>3</ShirtNumber></Player>
      <Player id="P4" teamId="FIFATMB"><Name>Player 4</Name><ShirtNumber>4</ShirtNumber></Player>
    </Players>
    <PlayerChannels>
      <PlayerChannel id="p1_x" playerId="P1" channelId="x" />
      <PlayerChannel id="p1_y" playerId="P1" channelId="y" />
      <PlayerChannel id="p2_x" playerId="P2" channelId="x" />
      <PlayerChannel id="p2_y" playerId="P2" channelId="y" />
      <PlayerChannel id="p3_x" playerId="P3" channelId="x" />
      <PlayerChannel id="p3_y" playerId="P3" channelId="y" />
      <PlayerChannel id="p4_x" playerId="P4" channelId="x" />
      <PlayerChannel id="p4_y" playerId="P4" channelId="y" />
    </PlayerChannels>
    <Sensors>
      <Sensor>
        <Channels>
          <Channel id="x"><Name>position_x</Name><Unit>normalized</Unit></Channel>
          <Channel id="y"><Name>position_y</Name><Unit>normalized</Unit></Channel>
        </Channels>
      </Sensor>
    </Sensors>
  </Metadata>
  <DataFormatSpecifications>
    <DataFormatSpecification startFrame="1" endFrame="2" separator=":">
      <StringRegister name="frameCount" />
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p1_x" /><PlayerChannelRef playerChannelId="p1_y" /></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p2_x" /><PlayerChannelRef playerChannelId="p2_y" /></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p4_x" /><PlayerChannelRef playerChannelId="p4_y" /></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x" /><BallChannelRef channelId="y" /></SplitRegister>
    </DataFormatSpecification>
    <DataFormatSpecification startFrame="3" endFrame="4" separator=":">
      <StringRegister name="frameCount" />
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p1_x" /><PlayerChannelRef playerChannelId="p1_y" /></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p3_x" /><PlayerChannelRef playerChannelId="p3_y" /></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p4_x" /><PlayerChannelRef playerChannelId="p4_y" /></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x" /><BallChannelRef channelId="y" /></SplitRegister>
    </DataFormatSpecification>
  </DataFormatSpecifications>
</main>
"""
    # Frame 1 (P1): P1(GK right), P2, P4; ball missing
    # Frame 2 (P1): P1, P2(OOB y=1.05), P4(partial NaN y); ball present
    # Frame 3 (P2): P1(GK left), P3(subbed in for P2), P4; ball present
    # Frame 4 (P2): P1, P3, P4; ball missing
    txt = (
        "1:0.90,0.50;0.50,0.40;0.10,0.50:NaN,NaN\n"
        "2:0.91,0.50;0.52,1.05;0.11,NaN:0.50,0.50\n"
        "3:0.10,0.50;0.48,0.60;0.90,0.50:0.49,0.52\n"
        "4:0.11,0.50;0.47,0.61;0.89,0.50:NaN,NaN"
    )
    events = {
        "metadata": [],
        "data": [
            {
                "index": 1,
                "team": {"id": "FIFATMA", "name": "Team A"},
                "type": {"id": 5, "name": "SET PIECE"},
                "subtypes": {"id": 35, "name": "KICK OFF"},
                "start": {"frame": 2, "time": 0.08, "x": None, "y": None},
                "end": {"frame": 2, "time": 0.08, "x": None, "y": None},
                "period": 1,
                "from": {"id": "P2", "name": "Player 2"},
                "to": None,
            },
            {
                "index": 2,
                "team": {"id": "FIFATMA", "name": "Team A"},
                "type": {"id": 10, "name": "CARRY"},
                "subtypes": None,
                "start": {"frame": 2, "time": 0.08, "x": 0.50, "y": 0.50},
                "end": {"frame": 2, "time": 0.08, "x": 0.51, "y": 0.50},
                "period": 1,
                "from": {"id": "P2", "name": "Player 2"},
                "to": None,
            },
            {
                "index": 3,
                "team": {"id": "FIFATMB", "name": "Team B"},
                "type": {"id": 2, "name": "SHOT"},
                "subtypes": [{"id": 28, "name": "ON TARGET"}, {"id": 26, "name": "SAVED"}],
                "start": {"frame": 3, "time": 0.12, "x": 0.49, "y": 0.52},
                "end": {"frame": 3, "time": 0.12, "x": 0.10, "y": 0.50},
                "period": 2,
                "from": {"id": "P4", "name": "Player 4"},
                "to": None,
            },
        ],
    }
    (directory / "Sample_metadata.xml").write_text(xml_text, encoding="utf-8")
    (directory / "Sample_tracking.txt").write_text(txt + "\n", encoding="utf-8")
    (directory / "Sample_events.json").write_text(json.dumps(events), encoding="utf-8")


def test_epts_fixture_dynamic_blocks_nan_periods_and_json_events(tmp_path):
    _write_epts_fixture(tmp_path)
    match = load_metrica_epts_match(tmp_path, match_id="epts_fixture")

    assert match.player_xy.shape == (4, 4, 2)
    assert match.player_xy.dtype == np.float32
    assert match.timestamps_s.dtype == np.float64
    assert match.periods.tolist() == [1, 1, 2, 2]
    np.testing.assert_allclose(match.timestamps_s, [0.04, 0.08, 0.12, 0.16])

    # Dynamic substitution slot swap: P2 observed P1 only, P3 observed P2 only
    s_p2 = match.player_slot_index("P2")
    s_p3 = match.player_slot_index("P3")
    s_p4 = match.player_slot_index("P4")
    assert match.player_obs_status[:, s_p2].tolist() == [
        ObservationStatus.OBSERVED,
        ObservationStatus.OBSERVED,
        ObservationStatus.MISSING,
        ObservationStatus.MISSING,
    ]
    assert match.player_obs_status[:, s_p3].tolist() == [
        ObservationStatus.MISSING,
        ObservationStatus.MISSING,
        ObservationStatus.OBSERVED,
        ObservationStatus.OBSERVED,
    ]
    assert match.player_obs_status[1, s_p4] == ObservationStatus.PARTIAL_PAIR
    assert match.ball_obs_status.tolist() == [
        ObservationStatus.MISSING,
        ObservationStatus.OBSERVED,
        ObservationStatus.OBSERVED,
        ObservationStatus.MISSING,
    ]
    assert match.frame_flags[1] & FrameFlag.OOB_PLAYER
    assert match.frame_flags[1] & FrameFlag.PARTIAL_PLAYER_PAIR
    assert np.all(match.player_part_status == ParticipationStatus.UNKNOWN)

    # Read-only arrays
    with pytest.raises(ValueError, match="read-only"):
        match.player_xy[0, 0, 0] = 0.0

    # Events JSON parsing (dict, None, list[dict] subtypes + CARRY)
    assert match.events is not None
    assert len(match.events) == 3
    assert match.events["type"].tolist() == ["SET PIECE", "CARRY", "SHOT"]
    assert match.events.loc[0, "subtype"] == "KICK OFF"
    assert pd_isna(match.events.loc[1, "subtype"])
    assert match.events.loc[2, "subtype"] == "ON TARGET-SAVED"
    assert match.events["start_frame_id"].tolist() == [2, 2, 3]

    # Inferred attacking direction explicitly tagged inferred_gk
    assert match.teams[0].attacking_direction(1).direction == "-x"
    assert match.teams[0].attacking_direction(1).source == "inferred_gk"
    assert match.teams[1].attacking_direction(1).direction == "+x"
    assert match.teams[1].attacking_direction(1).source == "inferred_gk"


def pd_isna(val: object) -> bool:
    return val is None or (isinstance(val, float) and np.isnan(val))


@pytest.mark.skipif(not GAME_3_DIR.exists(), reason="Metrica Game 3 not present")
def test_integration_metrica_game_3_pipeline():
    match = load_metrica_epts_match(GAME_3_DIR, match_id="metrica_game_3", verify_checksums=True)
    assert match.player_xy.shape == (143761, 35, 2)
    assert match.player_xy.dtype == np.float32
    assert match.timestamps_s.dtype == np.float64
    assert match.ball_xy.shape == (143761, 2)
    assert match.coordinate_spec.unit == "normalized"
    assert match.coordinate_spec.origin == "top_left"
    assert match.coordinate_spec.pitch_length_m == 105.0
    assert match.coordinate_spec.pitch_width_m == 68.0

    ball_miss_pct = float((match.ball_obs_status == ObservationStatus.MISSING).mean() * 100.0)
    assert abs(ball_miss_pct - 32.22) < 0.05

    # Inferred GK direction agrees with XML attack_direction_first_half
    assert match.teams[0].attacking_direction(1).direction == "-x"
    assert match.teams[0].attacking_direction(1).source == "inferred_gk"
    assert match.teams[1].attacking_direction(1).direction == "+x"
    assert match.teams[1].attacking_direction(1).source == "inferred_gk"

    # Full pass through Phase 2 & 2.5 modules
    h_shape = compute_team_shape(match, "home")
    a_shape = compute_team_shape(match, "away")
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)

    assert h_shape.centroid.shape == (143761, 2)
    assert a_shape.centroid.shape == (143761, 2)
    assert h_shape.metadata.overlap_deduped_frames == 0
    assert a_shape.metadata.overlap_deduped_frames == 0
    assert kin.players.speed.shape == (143761, 35)
    assert ps.metadata.is_estimated is True
    assert sum(ps.metadata.counts_dict().values()) == 143761
    assert match.events is not None and len(match.events) == 3620
    assert int((match.events["type"] == "CARRY").sum()) == 1395
