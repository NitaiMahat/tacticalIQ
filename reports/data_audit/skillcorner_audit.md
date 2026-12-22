# SkillCorner Open Data Audit & Adapter Contract (Phase 8)

> **Status:** Read-only audit complete on 3 representative matches from [`SkillCorner/opendata`](https://github.com/SkillCorner/opendata) (pinned commit `4340d274572876239c154c90bc507a9b3250a656`). Raw data lives under gitignored `data/raw/skillcorner/`. The `src/tactiq/loading/skillcorner.py` adapter is **proposed only** — not yet implemented.

## 1. Repository Structure, Availability & Licensing

- **License:** **MIT License** (`Copyright (c) 2020 SkillCorner`). Permits research, commercial use, modification, and redistribution provided the copyright and permission notice are retained. The README additionally asks users to credit SkillCorner.
- **Available data:** `data/matches.json` lists **20 matches** from the 2024/2025 Australian A-League (README prose still says 10). Each match directory contains 4 files:
  - `{id}_match.json` — metadata, pitch dimensions, `home_team_side`, player roles, and `playing_time` intervals.
  - `{id}_tracking_extrapolated.jsonl` — 10 Hz tracking stored as **Git LFS** (must be fetched via `media.githubusercontent.com`, not raw pointer text).
  - `{id}_phases_of_play.csv` — provider-derived tactical phase labels (e.g., `create`, `medium_block`).
  - `{id}_dynamic_events.csv` — provider-derived dynamic events (incl. EPV & pressure columns).
- **Note on bodypose:** Two matches (`1925299`, `1996435`) also have ~3.3 GB 3D body-pose JSONs hosted separately on Hugging Face (not downloaded).
- **Reproducible acquisition:** Implemented in [`scripts/download_skillcorner.py`](../../scripts/download_skillcorner.py); refuses raw LFS pointers and verifies exact upstream LFS SHA-256 and byte sizes.

### Downloaded Subset & Verified Checksums (all `downloaded_verified`, `MIT`)

| Match | Fixture (UTC) | File | Size (MiB) | SHA-256 (full in `manifest.json`) |
| --- | --- | --- | ---: | --- |
| `1996435` | Sydney FC vs Adelaide United (`2025-02-01`) | `1996435_tracking_extrapolated.jsonl` | `84.53` | `f42764d8bde2...` (LFS verified) |
| `1996435` | | `match.json` / `phases_of_play.csv` / `dynamic_events.csv` | `0.03 / 0.11 / 4.73` | `f54179645d3c...` / `ff7ed406c900...` / `379e5bbd90df...` |
| `2015213` | Western United vs Auckland FC (`2025-05-03`) | `2015213_tracking_extrapolated.jsonl` | `97.30` | `413990d0024d...` (LFS verified) |
| `2015213` | | `match.json` / `phases_of_play.csv` / `dynamic_events.csv` | `0.03 / 0.13 / 4.21` | `300342194bf3...` / `4ccaa43d8c39...` / `1452564da827...` |
| `2017461` | Melbourne V FC vs Auckland FC (`2025-05-17`) | `2017461_tracking_extrapolated.jsonl` | `85.40` | `59cfa5588efe...` (LFS verified) |
| `2017461` | | `match.json` / `phases_of_play.csv` / `dynamic_events.csv` | `0.03 / 0.11 / 3.77` | `db27759bf734...` / `5331495ecea4...` / `d4ce943cd9b9...` |

## 2. Structural & Coordinate Verification

Audit script: [`scripts/audit_skillcorner.py`](../../scripts/audit_skillcorner.py) → [`skillcorner_audit.json`](skillcorner_audit.json).

| Match | Pitch (`L × W` m) | Rate | JSONL Lines | In-Period (`P1+P2`) | Empty In-Period | Populated | Cam Polygon Present | Duplicate Frame IDs | Declared Players (`GK`) | Companion Rows (`DE / PoP`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1996435` | **`105.0 × 68.0`** | `10.0 Hz` (`dt=0.1s`) | `57,621` | `57,602` (`P1:28,011`, `P2:29,591`) | `14,071` | `43,531` | `38,270` (`66.4%`) | `0` | `36` (`2`) | `5,171 / 442` |
| `2015213` | **`106.0 × 68.0`** | `10.0 Hz` (`dt=0.1s`) | `72,101` | `59,902` (`P1:28,831`, `P2:31,071`) | `11,360` | `48,542` | `39,588` (`66.1%`) | `0` | `36` (`2`) | `4,613 / 490` |
| `2017461` | **`105.0 × 68.0`** | `10.0 Hz` (`dt=0.1s`) | `71,451` | `58,452` (`P1:27,701`, `P2:30,751`) | `18,048` | `40,404` | `33,603` (`57.5%`) | `0` | `36` (`2`) | `4,142 / 433` |

- **Pitch-dimension catch:** Match `2015213` is **`106.0 × 68.0 m`**, not `105 × 68 m`. `CoordinateSpec` must always read `match.json["pitch_length"]` / `["pitch_width"]` (`pitch_dimensions_source="provider_documented"`).
- **Timestamp & frame continuity:** Strictly uniform `0.1 s` (`10 Hz`) inside periods, zero duplicate frame IDs. Lines with `period: null` (`19–12,999` lines) are pre-kickoff / halftime padding with `player_data: []`.
- **ID & `playing_time` integrity:** `0` unknown player IDs in tracking and `0` tracking observations outside any player's `playing_time.by_period` interval across all 3 matches (`4–6` unused bench players lack `playing_time`, cleanly inactive).
- **Coordinate orientation verification (empirical):**
  - `origin="center"`, `unit="meters"`, `x_direction="right"`, `y_direction="up"` — matches TactIQ's `metric_center` directly without flipping `y`.
  - **GK/period flip check (`home_team_side = ["left_to_right", "right_to_left"]` in all 3 matches):**
    - `1996435`: Home GK mean `x` `-44.83 m` (P1) → `+47.34 m` (P2); Away GK `+47.35 m` → `-47.76 m`.
    - `2015213`: Home GK `-42.92 m` → `+47.27 m`; Away GK `+46.15 m` → `-47.28 m`.
    - `2017461`: Home GK `-47.70 m` → `+47.46 m`; Away GK `+47.13 m` → `-48.21 m`.
  - **Camera polygon `y` check:** `y_top_left > y_bottom_left` on **`100.0%`** of camera-present frames (`38,270 / 38,270`, `39,588 / 39,588`, `33,603 / 33,603`), confirming `+y` points toward the far/top touchline.
- **Out-of-bounds preserved:** Detected player coordinates reach `[-60.12, +58.94] m` × `[-38.82, +43.31] m` (`2,155–3,486` detected OOB player-frames + `2,945–5,076` extrapolated OOB player-frames per match).

## 3. Observed vs. Extrapolated & Native Broadcast Missingness

- **Clean explicit provenance flag:** Every entry in `player_data` has boolean `is_detected` (`True` or `False`, never `None`) with **`0` null `(x, y)` pairs** — when a player is on the pitch (`11/11` per team on `100%` of populated frames), SkillCorner always emits a coordinate and marks whether it was directly camera-detected (`True`) or extrapolated (`False`). `ball_data` adds `z` (height in m) and uses `is_detected ∈ {True, False, None}` (`None` exactly matches missing `(x, y)` empty frames).
- **Camera-cut trap (`image_corners_projection == None`):** `12.1%–18.3%` of *populated* frames (`5,270–8,869` frames) have **zero detected players** and `98.85%–99.97%` extrapolation (replays/camera cuts). Filtering to `image_corners_projection != None` is essential to separate genuine broadcast partial observability from replays.

### Player Detection & Camera-Exit Missingness

| Match | All Populated `is_detected=False` | Cam-Present `is_detected=False` | Cam-Present Mean Det. Outfield (`H / A`) | Cam-Present `<10` Det. Outfield (`H / A`) | Near-Side `y<0` vs. Far-Side `y≥0` `P(extrap)` | Mean Cam Trapezoid Width (`top / bot`) |
| --- | ---: | ---: | --- | --- | --- | --- |
| `1996435` | `34.20%` | **`25.13%`** | `8.00 / 7.95` | **`74.1% / 75.2%`** | `21.08%` vs `19.33%` (`+1.75 pp`) | `63.6 m / 23.5 m` |
| `2015213` | `47.46%` | **`35.69%`** | `6.87 / 6.86` | **`91.8% / 93.7%`** | `32.69%` vs `29.83%` (`+2.86 pp`) | `70.6 m / 14.2 m` |
| `2017461` | `48.84%` | **`38.69%`** | `6.52 / 6.60` | **`92.7% / 91.5%`** | `35.88%` vs `32.93%` (`+2.95 pp`) | `69.5 m / 16.0 m` |

- **Gap-length distribution (`is_detected == False` inside `playing_time`, across all populated frames):**
  - `1996435`: `5,335` gaps, mean `6.14 s`, median `3.30 s`, p95 `20.8 s`, max `183.1 s` (`77.8% ≥ 1 s`, `33.7% ≥ 5 s`).
  - `2015213`: `7,057` gaps, mean `7.18 s`, median `4.10 s`, p95 `23.8 s`, max `210.0 s` (`83.8% ≥ 1 s`, `43.4% ≥ 5 s`).
  - `2017461`: `7,085` gaps, mean `6.13 s`, median `3.30 s`, p95 `20.5 s`, max `128.5 s` (`81.7% ≥ 1 s`, `37.0% ≥ 5 s`).
- **Key research insight (why synthetic `|y|>τ` isn't enough):** Real broadcast partial observability is driven by a **panning perspective trapezoid** (`top = 63.6–70.6 m`, `bottom = 14.2–23.5 m`). Near-side (`y < 0`) outfield players are consistently more likely to be extrapolated than far-side players across all 3 matches (`+1.75` to `+2.95 pp`). On camera-present frames, **74.1%–93.7%** of team-frames lack at least 1 detected outfield player (operating continuously in the 20–35% missingness range of our Phase 7 benchmark!).
- **Spatial caveat (epistemic distinction):** Because `is_detected=False` positions are *SkillCorner's own extrapolated coordinates*, `P(extrap | central)` (`30.1–43.1%` cam-present) is higher than `P(extrap | |y|>26m)` (`14.4–26.0%`) partly due to horizontal panning off-screen near `y ≈ 0` and potentially extrapolator regression toward pitch center — do **not** treat extrapolated coordinates as ground-truth locations of unseen players.

### Ball Missingness & Extrapolation (in-period)

| Match | Missing (`x/y = None`) | Extrapolated (`is_detected=False`) | Detected (`is_detected=True`) | `z` Present | Missing Gaps (`n`, med / p95 / max) | Extrap. Gaps (`n`, med / p95 / max) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `1996435` | `24.43%` (`14,071`) | `15.33%` (`8,830`) | `60.24%` (`34,701`) | `75.57%` | `71`, `16.0 / 47.7 / 84.8 s` | `278`, `2.55 / 8.4 / 18.0 s` |
| `2015213` | `18.96%` (`11,360`) | `19.89%` (`11,916`) | `61.14%` (`36,626`) | `81.04%` | `63`, `11.9 / 54.2 / 68.9 s` | `293`, `3.30 / 10.4 / 23.7 s` |
| `2017461` | `30.88%` (`18,048`) | `14.59%` (`8,529`) | `54.53%` (`31,875`) | `69.12%` | `75`, `18.3 / 56.8 / 142.4 s` | `261`, `3.30 / 8.2 / 19.1 s` |

## 4. Proposed Minimal Adapter Contract (`src/tactiq/loading/skillcorner.py`)

**Design goal:** Strictly preserve `DEC-008` contracts and **never mix camera detections with provider-extrapolated positions**. No adapter implemented yet pending review.

```python
load_skillcorner_match(
    match_dir: Path,
    *,
    mode: Literal["detected_only", "include_extrapolated"] = "detected_only",
    dtype: np.dtype = np.float32,
    verify_checksums: bool = True,
    keep_only_in_period: bool = True,
    include_companion_events: bool = True,
) -> TrackingData
```

### Exact Mapping into `TrackingData` / `DEC-008`

| SkillCorner Source Field | TactIQ Field / Enum | Mapping Rule |
| --- | --- | --- |
| `player_data[].is_detected == True` | `player_obs_status`, `player_xy` | `ObservationStatus.OBSERVED`; store `(x, y)` directly in `metric_center` (`float32` default, `float64` optional). |
| `player_data[].is_detected == False` | `player_obs_status`, `player_xy` | **In `detected_only` (default for partial-observability evals):** set `player_xy = NaN`, `ObservationStatus.MISSING` (true camera-exit mask!). **In `include_extrapolated`:** retain `(x, y)` in a **separate read-only reconstruction/extrapolated layer** (or optional `player_estimate_source [T, N] uint8` = `EstimateSource.EXTRAPOLATED`), *never* marking extrapolated points as `OBSERVED`. |
| `ball_data` (`x, y, z, is_detected`) | `ball_xy`, `ball_obs_status` | `None` → `NaN` / `MISSING`; `is_detected=True` → `OBSERVED`; `is_detected=False` → `MISSING` (default `detected_only`) or `EstimateSource.EXTRAPOLATED`. Retain `z` in optional sidecar array. |
| `match.json["players"][i]["playing_time"]` | `player_part_status` | `CONFIRMED_ACTIVE` strictly inside `[start_frame, end_frame]` for matching period; `CONFIRMED_INACTIVE` outside (for players with explicit `playing_time`); `UNKNOWN` if `playing_time` is absent. |
| `match.json["pitch_length/width"]` | `CoordinateSpec` | `unit="meters"`, `origin="center"`, `x_direction="right"`, `y_direction="up"`, `pitch_dimensions_source="provider_documented"`. |
| `match.json["home_team_side"]` | `TeamMetadata.attacking_direction_by_period` | `"+x"` for `"left_to_right"`, `"-x"` for `"right_to_left"`, `source="provider"`. |
| `match.json["players"][i]["player_role"]` | `PlayerMetadata.role_hint` | `"goalkeeper"` when `acronym == "GK"`, `role_source="provider"`. |
| `image_corners_projection` | Optional sidecar / metadata | Store `[T, 4, 2]` float32 camera-polygon vertices (with `NaN` when absent) for **native camera-visibility mask transfer** onto Metrica Games 1–3! |
| `phases_of_play.csv` / `dynamic_events.csv` | `events` DataFrame | Load separately as provider-derived annotations (never silently treated as raw ground truth). |

### Minor `DEC-008` Extension Decision Required Before Coding
Current `TrackingData` has no `player_estimate_source` array or `camera_polygon` field (both deferred in `DEC-008`). Recommended minimal option: keep `TrackingData` unchanged for raw `detected_only` loading, and return extrapolated positions + `camera_polygon [T, 4, 2]` via a tiny lightweight companion dataclass (`SkillCornerExtras`) only when requested — zero bloat for Metrica loaders.
