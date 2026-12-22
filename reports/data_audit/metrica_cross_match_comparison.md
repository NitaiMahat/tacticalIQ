# Metrica Sports Cross-Match Comparative Audit (Games 1, 2, and 3)

- Command: `.venv/bin/python scripts/compare_metrica_games.py`
- Source repo commit: `e706dd506b360d69d9d123d5b8026e7c0236bcd8` (2021-04-15)
- Licensing note (verified from official README): No formal LICENSE file in repo root. README states: *'Please be responsible with the use of this data. If you use it for anything public, please aknowledge the source.'* Commercial/redistribution terms remain unspecified.

## 1. CSV-Format Matches Comparison (Games 1 vs 2, via `load_metrica_match`)

| Metric | Game 1 | Game 2 |
| --- | --- | --- |
| Format | 3 CSVs (Home tracking, Away tracking, Events) | 3 CSVs (Home tracking, Away tracking, Events) |
| Raw files size (MiB) | 62.66 | 58.81 |
| Resident f32 + events (MiB) | 42.80 | 39.07 |
| Frames | 145,006 | 141,156 |
| Duration (min) | 96.67 | 94.10 |
| Sampling rate (Hz) | 25.00 | 25.00 |
| Periods | [1, 2] | [1, 2] |
| Frame ID range | 1–145006 | 1–141156 |
| Coordinates | normalized, top_left, 105×68 m (documented) | normalized, top_left, 105×68 m (documented) |
| Player slots (total) | 28 | 26 |
| Team sizes | {'home': 14, 'away': 14} | {'home': 14, 'away': 12} |
| Within-span player NaN gaps | 0 | 0 |
| Partial coord pairs (players / ball) | 0 / 0 | 0 / 0 |
| Inferred candidate substitutions | 6 | 4 |
| Ball missing frames (%) | 56,755 (39.14%) | 57,884 (41.01%) |
| Frames with OOB player | 24,422 | 17,728 |
| Frames with OOB ball | 2,423 | 550 |
| Exact player `y = ±0.05` hits | 734 | 1023 |
| Player x range | [-0.02973, 1.04722] | [-0.03339, 1.05000] |
| Player y range | [-0.05000, 1.05000] | [-0.05000, 1.05000] |
| Ball x range | [-0.04548, 1.05996] | [-0.03568, 1.02586] |
| Ball y range | [-0.03991, 1.03782] | [-0.03891, 1.03102] |
| Events count | 1,745 | 1,935 |
| Zero `End Frame` sentinels | 1 | 0 |
| Explicit substitution events | 0 | 0 |

### Observed player counts per frame (Games 1 vs 2)

- **Game 1**: `{'home': {11: 145003, 12: 3}, 'away': {11: 145003, 12: 3}}`
  - Inferred sub boundaries: `['home:Player1->Player12@f46706(ov=1,gap=0,eq=True)', 'home:Player6->Player13@f110849(ov=1,gap=0,eq=True)', 'home:Player10->Player14@f121392(ov=1,gap=0,eq=True)', 'away:Player24->Player26@f106599(ov=1,gap=0,eq=True)', 'away:Player22->Player27@f106869(ov=1,gap=0,eq=True)', 'away:Player19->Player28@f119381(ov=1,gap=0,eq=True)']`
- **Game 2**: `{'home': {11: 141153, 12: 3}, 'away': {11: 141155, 12: 1}}`
  - Inferred sub boundaries: `['home:Player4->Player12@f95703(ov=1,gap=0,eq=True)', 'home:Player8->Player13@f106111(ov=1,gap=0,eq=True)', 'home:Player10->Player14@f125738(ov=1,gap=0,eq=True)', 'away:Player22->Player 26@f87985(ov=1,gap=0,eq=True)']`

## 2. Sample Game 3 Structural Summary (FIFA EPTS + JSON)

| Property | Value |
| --- | --- |
| Format | FIFA EPTS (metadata.xml + tracking.txt) + JSON events |
| Raw files size (MiB) | 52.68 |
| XML FrameRate | 25 |
| XML Field Size (Width × Height) | 105 × 68 (Unit: normalized) |
| XML Half Boundaries | H1: 1–69661, H2: 69662–143761 |
| XML Teams | [{'id': 'FIFATMA', 'name': 'Team A'}, {'id': 'FIFATMB', 'name': 'Team B'}] |
| XML Player count | 35 |
| XML Split definitions | [] |
| Tracking lines (`tracking.txt`) | 143,761 |
| Frame ID range | 1–143761 |
| Lines with `NaN`/empty ball field | 46,325 (32.22%) |
| First line preview | `1:0.84722,0.52855;0.65268,0.24792;0.66525,0.46562;0.68103,0.59083;0.62405,0.80669;0.50533,0.15735;0.60798,0.45155;0.50212,0.45314;0.62012,0.60667;0.51839,0.7714...` |
| JSON top-level keys | ['data', 'metadata'] |
| JSON events count | 3,620 |
| JSON event types | {'SET PIECE': 90, 'PASS': 1121, 'CARRY': 1395, 'BALL OUT': 64, 'BALL LOST': 288, 'RECOVERY': 294, 'CHALLENGE': 335, 'FAULT RECEIVED': 12, 'SHOT': 20, 'CARD': 1} |

### Architectural Implications for Game 3 (EPTS Adapter Deferred)

- **Game 2 naming quirk:** Away substitute label in the raw header contains an internal space (`'Player 26'`), preserved verbatim by `load_metrica_match` rather than silently normalized.
- **Cross-match recurring patterns (Games 1 & 2):** Both CSV games exhibit single-frame (`ov=1, gap=0`), bit-for-bit identical-coordinate (`eq=True`) transitions at inferred substitution boundaries, and exact `y = ±0.05` player boundary hits (Game 1: `734`, Game 2: `1,023`; Game 2 also reaches `x = 1.05000`). Both are documented as *suspected* export/clamping behaviors because the official Metrica README does not document them.
- Game 3 bundles both teams into a **single colon/semicolon-delimited tracking file** (`frame:player1_x,y;player2_x,y;...:ball_x,y`) with player/team mapping, frame rate, period splits, and field dimensions stored externally in `Sample_Game_3_metadata.xml`.
- Events use a **nested JSON schema** (`Sample_Game_3_events.json`) rather than the flat CSV event table of Games 1 and 2.
- Because `TrackingData` is provider-independent (`player_xy [T, N, 2]`, arbitrary `N`, `TeamMetadata`, `PlayerMetadata`, `CoordinateSpec`, and separate `events_df`), accommodating Game 3 later only requires adding a separate `src/tactiq/loading/metrica_epts.py` adapter (or wrapping `kloppy`) with **no changes to `TrackingData` or downstream coordinates/visualization**.

