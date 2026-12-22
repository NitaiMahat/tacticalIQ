# Metrica Sports Sample Game 1 — Detailed Data Quality Audit

- Command: `.venv/bin/python scripts/audit_metrica_detailed.py`
- Environment: `macOS-26.7.3-arm64-arm-64bit`, Python `3.12.16`, NumPy `2.5.5`, pandas `3.1.2`, matplotlib `3.11.2`
- Provider docs verified: normalized `[0, 1]` pitch coordinates, origin `(0, 0)` top-left, `(1, 1)` bottom-right, `(0.5, 0.5)` kickoff center spot, documented physical pitch `105 × 68 m` ([metrica-sports/sample-data](https://github.com/metrica-sports/sample-data)). Note: provider docs do not explicitly state whether out-of-bounds tracking coordinates are valid off-pitch positions or specify a clipping bound.
- Raw data policy: read-only inspection; no modifications, clipping, interpolation, or filtering applied.

## 1. File Integrity, Format, and Raw Structure (Measured)

| File | Bytes | Size Match | SHA-256 Match | BOM | Line Ending | Read Time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Sample_Game_1_RawEventsData.csv | 139,446 | True | True | False | LF | 0.001 |
| Sample_Game_1_RawTrackingData_Away_Team.csv | 32,782,073 | True | True | False | LF | 0.023 |
| Sample_Game_1_RawTrackingData_Home_Team.csv | 32,782,961 | True | True | False | LF | 0.034 |

### Header structure

- **`Sample_Game_1_RawTrackingData_Home_Team.csv`**: 3 header rows of lengths [33, 33, 33]; first data row length 33.
  - Row 1 (team): `['', '', '', 'Home', '', 'Home', '', 'Home', ''] ... ['Home', '', '', '']`
  - Row 2 (jersey): `['', '', '', '11', '', '1', '', '2', ''] ... ['14', '', '', '']`
  - Row 3 (label): `['Period', 'Frame', 'Time [s]', 'Player11', '', 'Player1', '', 'Player2', ''] ... ['Player14', '', 'Ball', '']`
- **`Sample_Game_1_RawTrackingData_Away_Team.csv`**: 3 header rows of lengths [33, 33, 33]; first data row length 33.
  - Row 1 (team): `['', '', '', 'Away', '', 'Away', '', 'Away', ''] ... ['Away', '', 'Away', '']`
  - Row 2 (jersey): `['', '', '', '25', '', '15', '', '16', ''] ... ['28', '', '', '']`
  - Row 3 (label): `['Period', 'Frame', 'Time [s]', 'Player25', '', 'Player15', '', 'Player16', ''] ... ['Player28', '', 'Ball', '']`
- **`Sample_Game_1_RawEventsData.csv`**: 1 header row of length 14: `['Team', 'Type', 'Subtype', 'Period', 'Start Frame', 'Start Time [s]', 'End Frame', 'End Time [s]', 'From', 'To', 'Start X', 'Start Y', 'End X', 'End Y']`.
- Tracking column pairs: `(x, y)` share the player/ball label in column `i` and empty string `''` in column `i+1`.
- Player IDs in tracking are unique across teams: Home uses `Player1`–`Player14` (starting order puts GK `Player11` first); Away uses `Player15`–`Player28` (starting order puts GK `Player25` first).
- Event file uses identical `PlayerN` strings for `From` and `To` columns; `Team` is `'Home'` or `'Away'`.

## 2. Temporal Indexing, Orientation, and Home/Away/Event Alignment (Measured)

- Frame ID range: `1` to `145006` (1-indexed, contiguous).
- Frame step distribution (Home & Away): `{1: 145005}`.
- Timestamp step distribution (`Time [s]`): `{0.04: 145005}` (constant 25 Hz, Δt = 0.04 s).
- Max `|Time [s] - Frame × 0.04|`: `9.095e-13 s`.
- Duplicate frame IDs: Home = 0, Away = 0.
- Home vs Away `(Period, Frame, Time [s])` keys identical: `True`.
- Home vs Away ball NaN mask identical: `True`; values exact-equal: `True`; max |diff| on observed frames: `0.0`.

### Match periods

| Period | Frames | Start Frame | End Frame | Start Time [s] | End Time [s] | Duration (min) | Missing Frame IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 71,268 | 1 | 71268 | 0.04 | 2850.72 | 47.51 | 0 |
| 2 | 73,738 | 71269 | 145006 | 2850.76 | 5800.24 | 49.16 | 0 |

- Period transition `1 → 2`: last frame `71268` (`2850.72 s`) → first frame `71269` (`2850.76 s`), frame step `1`, time step `0.04 s` (halftime clock jump removed).

### Observed goalkeeper x-means by period (for orientation inference)

- `Home_P1_Player11_x_mean_x`: `0.1245`
- `Home_P2_Player11_x_mean_x`: `0.9053`
- `Away_P1_Player25_x_mean_x`: `0.8936`
- `Away_P2_Player25_x_mean_x`: `0.1168`

### Kickoff events

| Period | Team | Start Frame | Start Time [s] | End Frame | From | Start X | Start Y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Away | 1 | 0.04 | 0 | Player19 | nan | nan |
| 1 | Away | 3675 | 147.0 | 3675 | Player19 | nan | nan |
| 2 | Home | 72135 | 2885.4 | 72135 | Player9 | nan | nan |
| 2 | Home | 88792 | 3551.68 | 88792 | Player10 | nan | nan |
| 2 | Away | 91705 | 3668.2 | 91705 | Player19 | nan | nan |
| 2 | Away | 100653 | 4026.12 | 100653 | Player19 | nan | nan |

### Event-to-tracking consistency

- Explicit substitution events in events CSV: `0`.
- Events with `Start Frame == 0`: `0`.
- Events with `End Frame == 0`: `1`: `[{'Team': 'Away', 'Type': 'SET PIECE', 'Subtype': 'KICK OFF', 'Period': 1, 'Start Frame': 1, 'Start Time [s]': 0.04, 'End Frame': 0, 'End Time [s]': 0.0, 'From': 'Player19', 'To': nan, 'Start X': nan, 'Start Y': nan, 'End X': nan, 'End Y': nan}]`.
- Events with `End Frame < Start Frame` (excluding `End Frame == 0`): `0`.
- Events with `End Frame == Start Frame`: `649`.
- Period mismatches (Event `Period` vs Tracking `Period`): start = `0`, nonzero end = `0`.
- Max timestamp mismatch: start = `0.000e+00 s`, nonzero end = `0.000e+00 s`.
- Duplicate `(Period, Start Frame, Type, From)` event rows: `0`.
- Event player IDs absent from tracking headers: `[]`.
- Tracking player IDs absent from event `From`/`To`: `[]`.
- Event `From` player missing tracking coord at `Start Frame`: `0`.
- Event `To` player missing tracking coord at `End Frame`: `0`.
- Event Start `(X, Y)` vs Tracking `Ball (x, y)` at `Start Frame` (n = 1650): exact zero diff = `0`, median dist = `0.00445` norm (`0.39 m`*), p95 = `0.03440` norm, max = `0.79161` norm (`82.99 m`*). 
- Event End `(X, Y)` vs Tracking `Ball (x, y)` at `End Frame` (n = 1105): exact zero diff = `10`, median dist = `0.00466` norm (`0.40 m`*), p95 = `0.02672` norm, max = `0.35529` norm (`26.56 m`*). *Meter values assume documented 105 × 68 m pitch.

## 3. Anomaly 1 — Player Identities and Substitutions (Measured)

### Home team players

| Player | Jersey | First Frame (P) | Last Frame (P) | Observed Frames | Observed % | Missing in Span | Partial Coord | Intervals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Player11 | 11 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player1 | 1 | 1 (P1) | 46706 (P1) | 46,706 | 32.21% | 0 | 0 | 1 |
| Player2 | 2 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player3 | 3 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player4 | 4 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player5 | 5 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player6 | 6 | 1 (P1) | 110849 (P2) | 110,849 | 76.44% | 0 | 0 | 1 |
| Player7 | 7 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player8 | 8 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player9 | 9 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player10 | 10 | 1 (P1) | 121392 (P2) | 121,392 | 83.72% | 0 | 0 | 1 |
| Player12 | 12 | 46706 (P1) | 145006 (P2) | 98,301 | 67.79% | 0 | 0 | 1 |
| Player13 | 13 | 110849 (P2) | 145006 (P2) | 34,158 | 23.56% | 0 | 0 | 1 |
| Player14 | 14 | 121392 (P2) | 145006 (P2) | 23,615 | 16.29% | 0 | 0 | 1 |

### Away team players

| Player | Jersey | First Frame (P) | Last Frame (P) | Observed Frames | Observed % | Missing in Span | Partial Coord | Intervals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Player25 | 25 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player15 | 15 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player16 | 16 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player17 | 17 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player18 | 18 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player19 | 19 | 1 (P1) | 119381 (P2) | 119,381 | 82.33% | 0 | 0 | 1 |
| Player20 | 20 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player21 | 21 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player22 | 22 | 1 (P1) | 106869 (P2) | 106,869 | 73.70% | 0 | 0 | 1 |
| Player23 | 23 | 1 (P1) | 145006 (P2) | 145,006 | 100.00% | 0 | 0 | 1 |
| Player24 | 24 | 1 (P1) | 106599 (P2) | 106,599 | 73.51% | 0 | 0 | 1 |
| Player26 | 26 | 106599 (P2) | 145006 (P2) | 38,408 | 26.49% | 0 | 0 | 1 |
| Player27 | 27 | 106869 (P2) | 145006 (P2) | 38,138 | 26.30% | 0 | 0 | 1 |
| Player28 | 28 | 119381 (P2) | 145006 (P2) | 25,626 | 17.67% | 0 | 0 | 1 |

### Candidate substitution boundaries (inferred from complementary observation spans)

| Team | Out Player | Out Last Frame (Time) | In Player | In First Frame (Time) | Period | Frame Δ (in−out) | Overlap | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Home | Player1 (#1) | 46706 (1868.24 s) | Player12 (#12) | 46706 (1868.24 s) | P1 | 0 | 1 | 0 |
| Home | Player6 (#6) | 110849 (4433.96 s) | Player13 (#13) | 110849 (4433.96 s) | P2 | 0 | 1 | 0 |
| Home | Player10 (#10) | 121392 (4855.68 s) | Player14 (#14) | 121392 (4855.68 s) | P2 | 0 | 1 | 0 |
| Away | Player24 (#24) | 106599 (4263.96 s) | Player26 (#26) | 106599 (4263.96 s) | P2 | 0 | 1 | 0 |
| Away | Player22 (#22) | 106869 (4274.76 s) | Player27 (#27) | 106869 (4274.76 s) | P2 | 0 | 1 | 0 |
| Away | Player19 (#19) | 119381 (4775.24 s) | Player28 (#28) | 119381 (4775.24 s) | P2 | 0 | 1 | 0 |

Every one of the 28 players has **exactly 1** continuous observation interval and **0** missing frames within its observed span. No explicit substitution events exist in the events CSV.

## 4. Anomaly 2 — Unusual Player Counts per Frame (Measured)

- **Home** complete player pairs per frame: 11: 145,003 (99.99793%), 12: 3 (0.00207%).
  - Frames with `< 11` players: `0` (none for any count < 11).
  - Frames with `> 11` players: `3` (3 interval(s)).
- **Away** complete player pairs per frame: 11: 145,003 (99.99793%), 12: 3 (0.00207%).
  - Frames with `< 11` players: `0` (none for any count < 11).
  - Frames with `> 11` players: `3` (3 interval(s)).

### All intervals with player count ≠ 11

| Team | Period | Frame | Time | Len (fr) | Transition | Ball Missing | Overlap Coords & Separation | Nearby Events (±10 s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Home | P1 | 46706 | 1868.24 s | 1 | Player1 → Player12 | True | out=(0.4967, 0.9861), in=(0.4967, 0.9861), exact_eq=True, sep=0.0000 norm (0.0 m*) | f=46485 SET PIECE/THROW IN; f=46485 PASS/nan; f=46511 BALL OUT/nan |
| Home | P2 | 110849 | 4433.96 s | 1 | Player6 → Player13 | True | out=(0.4954, 1.0019), in=(0.4954, 1.0019), exact_eq=True, sep=0.0000 norm (0.0 m*) | (none) |
| Home | P2 | 121392 | 4855.68 s | 1 | Player10 → Player14 | False | out=(0.4944, 0.9664), in=(0.4944, 0.9664), exact_eq=True, sep=0.0000 norm (0.0 m*) | (none) |
| Away | P2 | 106599 | 4263.96 s | 1 | Player24 → Player26 | True | out=(0.5056, 0.9714), in=(0.5056, 0.9714), exact_eq=True, sep=0.0000 norm (0.0 m*) | (none) |
| Away | P2 | 106869 | 4274.76 s | 1 | Player22 → Player27 | True | out=(0.4985, 0.9755), in=(0.4985, 0.9755), exact_eq=True, sep=0.0000 norm (0.0 m*) | (none) |
| Away | P2 | 119381 | 4775.24 s | 1 | Player19 → Player28 | False | out=(0.4964, 0.9845), in=(0.4964, 0.9845), exact_eq=True, sep=0.0000 norm (0.0 m*) | (none) |

## 5. Anomaly 3 — Missing Ball Observations (Measured)

- Total frames: `145,006`.
- Observed ball pairs: `88,251` (60.86%).
- Missing ball pairs: `56,755` (39.14%).
- Partial ball coordinates (only x or only y): `0`.
- Consecutive missing intervals: `155` (observed intervals: `155`).
- Missing interval duration: mean = `14.65 s`, std = `19.00 s`, median = `7.84 s`, min = `0.04 s` (`1` fr), max = `131.68 s` (`3,292` fr).
- Missing interval duration percentiles: p10: 0.04 s, p25: 0.16 s, p50: 7.84 s, p75: 24.18 s, p90: 34.36 s, p95: 52.73 s, p99: 65.56 s.
- Frames after last event end frame (`143630`): `1,376` total, `1,376` ball-missing.

### Per-period ball missingness

| Period | Total Frames | Missing Frames | Missing % | Intervals Starting | Intervals Spanning |
| --- | --- | --- | --- | --- | --- |
| P1 | 71,268 | 30,408 | 42.67% | 82 | 82 |
| P2 | 73,738 | 26,347 | 35.73% | 73 | 74 |

### Missing-ball interval duration bins

| Duration Bin | Intervals | Total Missing Frames | % of Missing Frames |
| --- | --- | --- | --- |
| <0.5s | 48 | 127 | 0.22% |
| 0.5–1s | 7 | 128 | 0.23% |
| 1–2s | 5 | 160 | 0.28% |
| 2–5s | 11 | 878 | 1.55% |
| 5–10s | 14 | 2,810 | 4.95% |
| 10–30s | 43 | 21,358 | 37.63% |
| 30–60s | 22 | 21,648 | 38.14% |
| >=60s | 5 | 9,646 | 17.00% |

### Missing-ball intervals grouped by nearest event context

| Context Category | Intervals | Total Frames | % of Missing Frames | Median Dur (s) | Max Dur (s) |
| --- | --- | --- | --- | --- | --- |
| After BALL OUT | 45 | 19,613 | 34.56% | 17.88 | 52.24 |
| After FAULT/CARD | 19 | 14,709 | 25.92% | 22.64 | 131.68 |
| Preceding SET PIECE | 15 | 7,988 | 14.07% | 17.08 | 60.56 |
| After SHOT (out/goal) | 11 | 4,867 | 8.58% | 15.64 | 52.48 |
| After SHOT (other) | 5 | 4,652 | 8.20% | 54.60 | 67.12 |
| Halftime / period boundary | 1 | 1,556 | 2.74% | 62.24 | 62.24 |
| Post-final-event tail (after last event) | 1 | 1,376 | 2.42% | 55.04 | 55.04 |
| Open-play/other (BALL LOST -> PASS) | 2 | 1,044 | 1.84% | 20.88 | 34.60 |
| Open-play/other (CHALLENGE -> RECOVERY) | 4 | 485 | 0.85% | 0.88 | 17.60 |
| Open-play/other (BALL LOST -> RECOVERY) | 39 | 289 | 0.51% | 0.08 | 2.48 |
| Open-play/other (CHALLENGE -> PASS) | 1 | 131 | 0.23% | 5.24 | 5.24 |
| Open-play/other (BALL LOST -> CHALLENGE) | 9 | 42 | 0.07% | 0.16 | 0.56 |
| Open-play/other (CHALLENGE -> CHALLENGE) | 3 | 3 | 0.01% | 0.04 | 0.04 |

### Ball missingness at event Start/End frames by event Type

| Event Type | Total Events | Ball Missing at Start | Ball Missing at End |
| --- | --- | --- | --- |
| BALL LOST | 257 | 1 | 3 |
| BALL OUT | 51 | 0 | 1 |
| CARD | 4 | 4 | 4 |
| CHALLENGE | 233 | 13 | 13 |
| FAULT RECEIVED | 22 | 0 | 0 |
| PASS | 799 | 0 | 1 |
| RECOVERY | 278 | 0 | 0 |
| SET PIECE | 77 | 12 | 12 |
| SHOT | 24 | 0 | 0 |

### Period-crossing missing-ball interval(s)

- Frames `70579` (P1, 2823.16 s) → `72134` (P2, 2885.36 s), `1,556` frames (`62.24 s`), preceded by `BALL LOST/END HALF` (f=70578), followed by `SET PIECE/KICK OFF` (f=72135).

## 6. Anomaly 4 — Out-of-Bound Coordinates Outside [0, 1] (Measured)

- Players with ≥1 out-of-bounds frame: Home `13/14`, Away `13/14` (`26/28`).
- Total out-of-bounds player-frame observations: `30,437`.
- Frames with ≥1 player out of bounds: Home `16,501`, Away `10,291`, either team `24,422` (16.84%).
- Frames with ball out of bounds: `2,423` (2.75% of observed ball frames), across `106` intervals (median `0.24 s`, max `25.80 s`).
- Ball directional counts: `x<0`: 292, `x>1`: 1728, `y<0`: 152, `y>1`: 251.
- Ball observed ranges: `x ∈ [-0.04548, 1.05996]`, `y ∈ [-0.03991, 1.03782]`; max overshoot `dx=0.05996` (6.30 m*), `dy=0.03991` (2.71 m*).
- Frames with any entity (player or ball) out of bounds: `24,867` (17.15%).
- **Exact `y = -0.05` or `y = 1.05` player-frame occurrences**: `y = -0.05`: `71`, `y = 1.05`: `663` (total `734`).
- Events CSV out-of-bounds: Start `(X,Y)` = `25` (x ∈ (0.0, 1.01), y ∈ (-0.02, 1.01)); End `(X,Y)` = `67` (x ∈ (-0.05, 1.06), y ∈ (-0.04, 1.04)).

### Overshoot magnitude distribution (max violation per entity-frame)

| Entity | (0, 0.005] | (0.005, 0.01] | (0.01, 0.02] | (0.02, 0.05) | ==0.05 | >0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| Player | 11438 | 8037 | 7113 | 3115 | 734 | 0 |
| Ball | 506 | 638 | 983 | 290 | 0 | 6 |

### Top event types associated with Ball OOB intervals (within ±2 s)

| Event Label | Ball OOB Intervals |
| --- | --- |
| BALL OUT: (none) | 36 |
| SET PIECE: THROW IN | 24 |
| SHOT: OFF TARGET-OUT | 9 |
| PASS: (none) | 6 |
| SET PIECE: CORNER KICK | 4 |
| BALL OUT: CLEARANCE | 4 |
| BALL OUT: HEAD | 3 |
| SHOT: ON TARGET-SAVED | 2 |
| SHOT: HEAD-OFF TARGET-OUT | 2 |
| BALL OUT: CROSS | 2 |
| RECOVERY: (none) | 2 |
| (no event within ±2s) | 2 |

### Per-player out-of-bounds summary (top 12 by frame count)

| Team | Player | OOB Frames | x<0 | x>1 | y<0 | y>1 | Max Δx | Max Δy | Exact ±0.05 y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Home | Player11 | 3,791 | 1154 | 2637 | 0 | 0 | 0.03240 | 0.00000 | 0 |
| Away | Player22 | 3,493 | 0 | 49 | 784 | 2660 | 0.02241 | 0.05000 | 391 |
| Away | Player25 | 3,262 | 1391 | 1871 | 0 | 0 | 0.02929 | 0.00000 | 0 |
| Home | Player7 | 2,747 | 32 | 251 | 118 | 2346 | 0.02996 | 0.03187 | 0 |
| Home | Player1 | 2,464 | 0 | 68 | 0 | 2396 | 0.00525 | 0.01723 | 0 |
| Home | Player10 | 1,987 | 0 | 484 | 676 | 1038 | 0.01774 | 0.03468 | 0 |
| Home | Player8 | 1,968 | 228 | 401 | 733 | 606 | 0.04722 | 0.05000 | 39 |
| Home | Player4 | 1,635 | 0 | 258 | 665 | 830 | 0.01391 | 0.03494 | 0 |
| Away | Player17 | 1,306 | 83 | 229 | 0 | 994 | 0.01779 | 0.05000 | 27 |
| Away | Player21 | 1,173 | 225 | 0 | 0 | 948 | 0.01203 | 0.04095 | 0 |
| Home | Player2 | 1,004 | 0 | 16 | 0 | 988 | 0.00118 | 0.00791 | 0 |
| Home | Player6 | 886 | 0 | 811 | 246 | 75 | 0.02925 | 0.00740 | 0 |

### Event CSV out-of-bounds counts by Type

- Start `(X,Y)` OOB by Type: `{'PASS': 23, 'BALL LOST': 1, 'RECOVERY': 1}`.
- End `(X,Y)` OOB by Type: `{'BALL OUT': 51, 'SHOT': 14, 'BALL LOST': 1, 'PASS': 1}`.
- Tracking ball OOB at event Start Frame by Type: `{'PASS': 31, 'SET PIECE': 25, 'BALL LOST': 2, 'RECOVERY': 2, 'CHALLENGE': 1}`.

## 7. Computational and Memory Requirements

### Measured for Metrica Game 1 (`T = 145,006` frames, `N = 28` player slots)

| Representation | Memory (MiB) | Method |
| --- | --- | --- |
| Raw CSVs on disk (all 3 files) | 62.66 | Measured (`stat`) |
| Home wide DataFrame (pandas) | 36.51 | Measured (`deep=True`) |
| Away wide DataFrame (pandas) | 36.51 | Measured (`deep=True`) |
| Home + Away wide DataFrames (sum) | 73.02 | Measured (`deep=True`) |
| Combined wide DataFrame (dedup keys/ball) | 67.48 | Measured (`deep=True`) |
| Events DataFrame (1,745 rows) | 0.541 | Measured (`deep=True`) |
| Dense NumPy `float64` + masks + metadata | 77.72 | Measured (`.nbytes`) |
| Dense NumPy `float32` + masks + metadata | 45.64 | Measured (`.nbytes`) |
| Long-format all slots (`4,060,168` rows, naive str) | 1262.3 | Estimated from 10k-row sample |
| Long-format all slots (`4,060,168` rows, cat + f32) | 102.2 | Estimated from 10k-row sample |
| Long-format observed only (`3,190,138` rows, naive str) | 991.8 | Estimated from 10k-row sample |
| Long-format observed only (`3,190,138` rows, cat + f32) | 80.3 | Estimated from 10k-row sample |

### Estimated RAM scaling to multiple matches (analytical linear extrapolation, *estimates*)

| Matches (Scale) | Dense NumPy f64 (GiB) | Dense NumPy f32 (GiB) | Combined Wide DF (GiB) | Long All-Slots cat+f32 (GiB) | Long Observed naive str (GiB) |
| --- | --- | --- | --- | --- | --- |
| 10 matches | 0.76 | 0.45 | 0.66 | 1.00 | 9.69 |
| 100 matches | 7.59 | 4.46 | 6.59 | 9.98 | 96.86 |
| 380 matches (1 league season) | 28.84 | 16.93 | 25.04 | 37.91 | 368.07 |

*(Note: scaling assumes constant match duration/slots similar to Metrica Game 1 at 25 Hz; 10 Hz broadcast tracking uses ~0.4× the frames per match, while larger squads increase slot count.)*

## 8. Diagnostic Figures

- [`01_player_observation_timelines.png`](../figures/data_quality/01_player_observation_timelines.png)
- [`02_observed_player_counts.png`](../figures/data_quality/02_observed_player_counts.png)
- [`03_ball_missingness_overview.png`](../figures/data_quality/03_ball_missingness_overview.png)
- [`04_ball_missing_interval_durations.png`](../figures/data_quality/04_ball_missing_interval_durations.png)
- [`05_coordinate_distributions_and_oob.png`](../figures/data_quality/05_coordinate_distributions_and_oob.png)

## 9. Interpretations, Hypotheses, and Limitations (Not Directly Measured)

1. **Substitutions and participation:** Because every player has exactly 1 uninterrupted observation span and complementary `(out_last_frame, in_first_frame)` pairs align at 3 timestamps per team, the 6 transition pairs are *strongly consistent with* 3 substitutions per team. However, because the events CSV contains **no explicit substitution events**, true official substitution timestamps and injury/bench intervals remain *unconfirmed metadata* unless verified against external match logs or broadcast video.
2. **12-player overlap frames:** All 6 frames with 12 complete player pairs per team (3 Home, 3 Away) are **single-frame (0.04 s) overlaps** located at the exact boundary of complementary entering/exiting pairs, with **bit-for-bit identical `(x, y)` coordinates** (`exact_eq=True`, `sep = 0.0000`) clustered near the halfway-line bottom touchline (`x ∈ [0.4944, 0.5056]`, `y ∈ [0.9664, 1.0019]`). This strongly indicates a tracking-export handoff artifact (inclusive start/end frames at the substitution zone) rather than an extra player on the pitch or a mid-play tracking glitch. It should be **flagged in metadata** rather than silently dropped or assumed to be a universal rule across providers.
3. **Missing ball observations:** Ball missingness (39.14%) is strongly **structured (missing-not-at-random)** rather than uniform random dropout. Long gaps align with stoppages (`BALL OUT`, `SHOT` out/goal, `SET PIECE`, `FAULT/CARD`, halftime transition, and post-`END HALF` tail). Consequently, synthetic uniform random masking will systematically underestimate difficulty compared with real stoppage/visibility missingness.
4. **Out-of-bounds coordinates:** Many player and ball coordinates outside `[0, 1]` are physically plausible off-pitch positions (players standing behind touchlines for throw-ins/corners or running past goal lines after shots/chases). Crucially, player `y` coordinates exhibit **exact saturation at `-0.05` and `1.05`** (±3.4 m if 68 m pitch width), which strongly indicates provider-side clipping/bounding in the y-axis for players; the ball exceeds `[0, 1]` up to `1.05996` in x without hitting a clean `±0.05` clamp. Coordinates must **not** be clipped to `[0, 1]` in the canonical representation.
5. **Event-tracking synchronization and `End Frame == 0`:** Frame/time keys are strictly aligned at 25 Hz across Home, Away, and Events. The single `End Frame == 0` record is Row 0 (`KICK OFF`, `Start Frame = 1`, `End Time = 0.0`), consistent with a sentinel value meaning 'no end frame / instantaneous event' rather than a corrupt timestamp. Median Event-vs-Tracking ball discrepancy is small (~0.40 m*), but rare large outliers (up to `0.79161` norm / ~83 m* on `RECOVERY` / `GOAL KICK` events) indicate human event-tagging position or frame-timing discrepancies relative to optical ball tracking and must not be assumed to match identically.
6. **Attacking direction:** Home GK `Player11` averages low `x` in Period 1 and high `x` in Period 2, while Away GK `Player25` shows the opposite. This *indicates* Home attacks left-to-right (`+x`) in Period 1 and right-to-left (`-x`) in Period 2, though attacking direction is **inferred** rather than explicitly stored in raw CSV headers.
7. **Single-match scope:** All findings apply only to Metrica Sample Game 1. Do not generalize anomaly rates (39.14% ball missingness, 0% outfield player missingness within spans, exact 1-frame sub overlaps) to Metrica Games 2/3, SkillCorner, or broadcast CV tracking.

