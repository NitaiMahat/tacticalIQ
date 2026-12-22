# Proposed Internal Tracking Data Representation

- Status: **Approved & Implemented (Sprint 3, `DEC-008`)**
- Date: 2026-12-21
- Evidence basis: [Metrica Sample Game 1 detailed audit](../reports/data_audit/metrica_game_1_detailed_audit.md) and [Games 1–3 cross-match comparison](../reports/data_audit/metrica_cross_match_comparison.md)
- Related decisions: `DEC-001`–`DEC-008` in [`research/decisions.md`](../research/decisions.md)

## 1. Design Goals and Constraints

The internal representation must serve as a **provider-independent boundary** between raw tracking ingestion (Metrica, SkillCorner, and later broadcast CV outputs) and downstream tactical modeling without losing provenance or obscuring partial observability.

Key constraints motivated by the Game 1 audit:

1. Preserve original bytes, coordinates, timestamps, and player identities without silent clipping, dropping, or interpolation.
2. Distinguish **observation status** (`observed`, `missing`, `inactive`, `estimated`, `interpolated`) from **participation status** (`unknown`, `confirmed_active`, `confirmed_inactive`). Never silently convert `unknown` into a confirmed status.
3. Accommodate real anomalies observed in Game 1:
   - Single-frame inclusive handoff overlaps (12 observed players per team on 3 Home / 3 Away frames with identical coordinates at the substitution zone).
   - Structured missing ball intervals (39.14% missing across 155 intervals; 92.77% of missing frames lie in gaps ≥10 s).
   - Out-of-bounds coordinates outside nominal `[0, 1]` (24,422 frames with ≥1 player OOB, exact player `y` saturation at `±0.05` relative to `[0, 1]`, ball up to `x = 1.05996`).
   - Absent explicit substitution events and sentinel `End Frame = 0` on row 0 (`KICK OFF`).
4. Support vectorized linear algebra / ML operations directly in NumPy and event-level exploration in pandas.
5. Stay lightweight (NumPy, pandas, standard library dataclasses/JSON only; no new runtime dependencies).

## 2. Recommended Architecture (Refined Hybrid)

Rather than keeping **both** a dense tensor and a full long-format DataFrame resident in memory simultaneously, we recommend a **three-layer hybrid with lazy long-format export**:

- **Layer A — Immutable raw archive:** Original provider files (e.g., `data/raw/metrica/game_1/*.csv`) plus `manifest.json` (SHA-256, byte count, source URL, UTC acquisition timestamp). Never modified in place.
- **Layer B — Canonical in-memory match bundle (`MatchTracking`):**
  - Dense NumPy arrays for time-indexed numerical tracking data, ball trajectory, and integer status/mask arrays.
  - Compact structured metadata tables (teams, player roster/slot mapping, coordinate specification, provenance, and optional inferred-interval annotations stored *separately* from confirmed participation).
  - Separate events table (`pandas.DataFrame`) linked explicitly by `period`, `start_frame_id` / `end_frame_id` (nullable integers, converting sentinel `0` to `pd.NA` in the normalized table while retaining raw value reference), `team_id`, and `player_id`.
- **Layer C — On-demand tabular views:** Helper methods `to_long_dataframe(observed_only=True, ...)` and `to_wide_dataframe(...)` materialize pandas DataFrames only for subsets, event windows, or exploratory notebooks rather than pinning >100 MiB–1.2 GiB per match in RAM.

### Why challenge the naive always-resident hybrid?

Keeping a full 4.06M-row long-format DataFrame resident alongside dense NumPy arrays duplicates every coordinate and inflates per-match RAM from **45.6 MiB** (`float32` dense) or **77.7 MiB** (`float64` dense) to **~148–1,340 MiB** (measured/estimated below). Generating long-format DataFrames lazily on demand gives the exact same analytical convenience with zero standing RAM penalty.

## 3. Mathematical Representation and Array Schema

For a single match with $T$ synchronized frames and $N$ total player slots across both teams (ordered consistently within each team; e.g., $N = 28$ for Metrica Game 1: 14 Home + 14 Away):

| Array / Field | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `player_xy` | `[T, N, 2]` | `float32` (default) or `float64` | Raw-unit `(x, y)` coordinates in match frame; `NaN` where unobserved. Never clipped. |
| `player_obs_status` | `[T, N]` | `uint8` (enum) | Explicit per-slot observation state (`OBSERVED`, `MISSING`, `PARTIAL_PAIR`). |
| `player_part_status` | `[T, N]` | `uint8` (enum) | Explicit participation state (`UNKNOWN` by default when provider lacks authoritative lineup/sub logs). |
| `ball_xy` | `[T, 2]` | `float32` / `float64` | Ball `(x, y)` coordinates; `NaN` where unobserved. Deduplicated only after mask & value equality check (`atol=1e-6`). |
| `ball_obs_status` | `[T]` | `uint8` (enum) | Ball observation state (same enum as players). |
| `frame_ids` | `[T]` | `int32` | Canonical provider frame IDs (1-indexed for Metrica; supports arbitrary monotonic IDs). |
| `timestamps_s` | `[T]` | `float64` | Elapsed match tracking time in seconds (`Time [s]` for Metrica; preserves sub-ms precision). |
| `periods` | `[T]` | `uint8` | Match period number (`1`, `2`, `3`, `4` for extra time, `0` if unknown). |
| `player_confidence` (optional) | `[T, N]` | `float32` or `None` | Future CV / broadcast detector-tracker confidence `[0, 1]`; `None` for tracking datasets without confidence. |
| `ball_confidence` (optional) | `[T]` | `float32` or `None` | Future CV ball confidence; `None` if unavailable. |
| `frame_flags` | `[T]` | `uint16` (bitmask) | Non-destructive anomaly flags (e.g., `TEAM_COUNT_GT_11`, `TEAM_COUNT_LT_11`, `PERIOD_BOUNDARY`, `OOB_PLAYER`, `OOB_BALL`). |

Derived team-level slices follow naturally without copying:
$P^{\text{home}}_t = X[t, \mathcal{I}_{\text{home}}, :] \in \mathbb{R}^{N_H \times 2}$ and
$P^{\text{away}}_t = X[t, \mathcal{I}_{\text{away}}, :] \in \mathbb{R}^{N_A \times 2}$,
where $\mathcal{I}_{\text{home}}, \mathcal{I}_{\text{away}}$ index the slot metadata table.

### Metadata tables (small, immutable per match)

- **`MatchMetadata`**: `match_id`, `provider`, `source_checksums` (dict of filename → SHA-256), `sampling_rate_hz`, `nominal_dt_s`, `n_frames`, `n_players`, `coordinate_spec`, `period_info`, `schema_version`, `ingestion_version`.
- **`TeamMetadata`** (list of 2 entries): `team_id` (`"home"` / `"away"` or provider ID), `raw_label`, `name` (nullable), `slot_indices`, `attacking_direction_by_period` (dict of `period -> {direction: "+x"|"-x"|"unknown", source: "provider"|"inferred_gk"|"unknown"}`).
- **`PlayerMetadata`** (length $N$): `slot_index` (`0..N-1`), `player_id` (canonical string, unique within match), `team_id`, `raw_jersey` (nullable string/int), `provider_label`, `first_observed_frame`, `last_observed_frame`, `observed_frame_count`, `role_hint` (nullable, e.g., never guessed as confirmed fact).
- **`InferredSubstitutionSpan`** (optional list, explicitly separated from confirmed data): `team_id`, `out_player_id`, `in_player_id`, `boundary_frame`, `overlap_frames`, `gap_frames`, `exact_coord_overlap`, `method` (e.g., `"complementary_observation_span"`), `confirmed: bool = False`.
- **`events_df`** (`pandas.DataFrame`, optional): normalized event columns `event_idx`, `match_id`, `period`, `team_id`, `type`, `subtype`, `start_frame_id` (`Int64`, nullable), `start_time_s`, `end_frame_id` (`Int64`, nullable; Metrica `0` mapped to `<NA>` with raw column or `end_frame_raw` / `is_instantaneous` flag preserved), `end_time_s`, `from_player_id`, `to_player_id`, `start_x`, `start_y`, `end_x`, `end_y`.

### On-demand long-format view schema

When requested via `to_long_dataframe(...)`, emit columns matching the proposed tidy contract:

`match_id`, `period`, `frame_id`, `timestamp_s`, `team_id`, `player_id`, `x`, `y`, `observation_status`, `participation_status`

Using `pandas.Categorical` for string/enum columns and `float32` (optionally `float64`) for coordinates keeps memory near **~102 MiB** (all slots) or **~80 MiB** (observed only) for an entire match.

## 4. Explicit Status Enumerations (No Silent Conflation)

```python
class ObservationStatus(IntEnum):
    OBSERVED = 0  # Complete finite (x, y) pair present in source tracking data
    MISSING = 1  # Absent (both x and y NaN)
    PARTIAL_PAIR = 2  # Malformed source pair (only x or only y finite)


class ParticipationStatus(IntEnum):
    UNKNOWN = 0  # No authoritative provider lineup/substitution record
    CONFIRMED_ACTIVE = 1  # Explicitly confirmed on pitch at this frame
    CONFIRMED_INACTIVE = 2  # Explicitly confirmed off pitch (bench / substituted / sent off)


class EstimateSource(IntEnum):
    NONE = 0  # Reserved for future reconstruction layers (not allocated yet)
    INTERPOLATED = 1
    EXTRAPOLATED = 2
    MODEL_ESTIMATED = 3
```

Critical integrity rules:

- For Metrica Game 1, **all `NaN` player entries map to `ObservationStatus.MISSING` and `ParticipationStatus.UNKNOWN`**, because no explicit substitution log exists in the events CSV.
- All finite player/ball entries map to `ObservationStatus.OBSERVED` and `ParticipationStatus.UNKNOWN` (unless an external verified match sheet is later loaded — observed coordinates prove tracking output exists, not official participation if a handoff overlap occurs!).
- Future imputation or smoothing **must never overwrite `OBSERVED` entries** and must mark newly filled entries as `INTERPOLATED` or `ESTIMATED` in a *derived* copy or layer.
- `EXTRAPOLATED` directly prepares the schema for SkillCorner Open Data and broadcast CV outputs without any breaking change.

## 5. Coordinate Conventions (No Implicit Conversion or Clipping)

`CoordinateSpec` stores explicit geometric metadata alongside every match bundle:

- `unit`: `"normalized"` (Metrica) | `"meters"` (SkillCorner / converted) | `"pixels"` (intermediate CV only)
- `origin`: `"top_left"` (Metrica) | `"center"` (SkillCorner) | `"bottom_left"`
- `x_direction`: `"right"` (`+x`) | `"left"`
- `y_direction`: `"down"` (`+y`, Metrica) | `"up"`
- `pitch_length_m`: `105.0` (Metrica documented; mark `pitch_dimensions_source: "provider_documented" | "assumed" | "unknown"`)
- `pitch_width_m`: `68.0`
- `nominal_bounds`: `((0.0, 1.0), (0.0, 1.0))` for Metrica
- `is_clipped`: `False` (raw canonical representation is **never clipped**)
- `is_direction_normalized`: `False` (attacking direction is **not** flipped during ingestion)

Why store raw normalized units at ingestion and defer metric / direction-normalized conversion to an explicit Phase 1 transformation?

1. Preserves exact auditability back to raw CSV values (`max |diff| == 0`).
2. Avoids silently baking assumed pitch dimensions (`105 × 68 m`) into derived Euclidean distances.
3. Supports separate translation-invariant centered views (`p' = p - C`, `DEC-002`) without mutating absolute pitch positions.
4. Supports unequal physical axis scaling explicitly: in Metrica normalized units, `Δx = 0.01` corresponds to `1.05 m` while `Δy = 0.01` corresponds to `0.68 m` (anisotropy ratio `105 / 68 ≈ 1.54`).

## 6. Evaluation of Representation Alternatives

Measured on Metrica Game 1 (`T = 145,006`, `N = 28`, 3,190,138 observed player-frames; raw CSVs = `62.66 MiB`).

| Criterion | 1. Wide pandas DF | 2. Long pandas DF (cat+f32 / naive) | 3. Dense NumPy + masks (f32 / f64) | 4. Always-resident Hybrid (Dense + Long) | 5. **Recommended: Dense Core + Metadata/Events + Lazy Long** |
| --- | --- | --- | --- | --- | --- |
| RAM / match (measured or est.) | `67.5 MiB` combined (`73.0 MiB` separate) | `102.2 MiB` est. / `1,262 MiB` est. (all slots) | **`45.6 MiB`** / `77.7 MiB` | `147.8–1,340 MiB` | **`46.2 MiB`** / `78.3 MiB` (incl. `0.54 MiB` events) |
| 380-match RAM (est.) | `25.0 GiB` | `37.9 GiB` / `368+ GiB` | **`16.9 GiB`** / `28.8 GiB` | `54.8–397 GiB` | **`17.1 GiB`** / `29.0 GiB` |
| Vectorized linear algebra / ML | Poor (awkward column slicing) | Poor (requires pivot/groupby) | **Excellent** (direct BLAS/SciPy/PyTorch) | Excellent | **Excellent** |
| Easy event/window slicing | Moderate | **Excellent** (filter/groupby) | Good (frame index slicing) | Excellent | **Good** (lazy long view for windows) |
| Implementation simplicity | High | High | Moderate-High | Low (sync risk) | High (single source of truth) |
| Missing data & status masks | Awkward (parallel mask columns) | Clean (status column) | **Clean** (aligned `[T,N]` uint8/bool) | Redundant | **Clean** |
| Substitutions / variable $N$ | Clunky (wide sparse cols) | **Natural** | Clean with slot table & masks | Clean | Clean with slot table & masks |
| Player identity preservation | Column names only | Explicit `player_id` column | Explicit `PlayerMetadata` index map | Duplicated | Explicit `PlayerMetadata` index map |
| Provider independence | Low (schema mirrors CSV) | High | High | High | High |
| CV / partial-observability fit | Poor (no confidence/flags) | Good | **Excellent** (conf + status tensors) | Good | **Excellent** |

### Lightweight on-disk alternatives (future consideration)

Once multi-match loading is needed (Phase 1+ / Phase 5), storing **derived caches** (never replacing raw CSVs) in `.npz` (zero new deps, direct NumPy arrays + JSON metadata) or Apache Parquet (requires adding `pyarrow`, great for event tables / SkillCorner) can eliminate CSV parsing latency. Do **not** add `pyarrow`, `zarr`, `h5py`, or database engines until multi-match I/O becomes a measured bottleneck.

## 7. Approved Implementation Summary (`DEC-008`, Sprint 3)

- **Default dtype:** `float32` coordinates (`42.04 MiB` arrays + `0.759 MiB` events = `42.80 MiB` measured on Game 1; `39.07 MiB` on Game 2) with explicit `dtype=np.float64` option; `timestamps_s` always `float64`; intermediate transform math always `float64`.
- **Immutability:** All NumPy arrays inside `TrackingData` are set non-writeable (`flags.writeable = False`) on construction.
- **Ball deduplication:** Home/Away ball arrays must match in finiteness mask and coordinate values within `ball_tolerance=1e-6`; conflicts raise `ValueError`.
- **Event sentinel:** Metrica `End Frame == 0` with `End Time == 0.0` and `Start Frame > 0` maps to nullable `end_frame_id=<NA>`, preserving `end_frame_raw=0` and `is_zero_end_frame_sentinel=True`.
- **Implemented modules:** `src/tactiq/tracking.py`, `src/tactiq/coordinates.py`, `src/tactiq/loading/metrica.py`, `src/tactiq/visualization/pitch.py`, `src/tactiq/visualization/animation.py`.
- **Deferred:** Persistent derived caching (`.npz`/Parquet), reconstruction storage (`EstimateSource` arrays), and Metrica Game 3 EPTS XML/txt + JSON adapter (`metrica_epts.py`).

## 8. Proposed Phase 1 Module Structure (Not Implemented Yet)

```text
src/tactiq/
  loading/
    __init__.py          # Public exports
    schema.py            # Enums, CoordinateSpec, metadata dataclasses, MatchTracking
    validation.py        # Non-destructive structural & anomaly checks
    metrica.py           # Metrica CSV adapter (reads raw 3-row headers, events)
    views.py             # Lazy to_long_dataframe / to_wide_dataframe helpers
  transforms/            # Deferred until authorized (Phase 1b)
    coordinates.py       # Explicit normalized->metric & direction-flip transforms
```

## 9. Suggested Validation Tests (for Future Implementation)

1. **Round-trip fidelity:** Loaded `player_xy` and `ball_xy` match raw CSV values within `0` (for `float64`) including `NaN` positions and out-of-bounds values (`-0.05`, `1.05996`).
2. **No silent clipping or dropping:** Verify 12-player overlap frames (6 total in Game 1) and OOB frames (24,867 frames) remain present and flagged in `frame_flags`.
3. **Status separation:** On offline synthetic fixtures with missing rows, verify `MISSING` + `UNKNOWN` never silently become `INACTIVE` or `CONFIRMED_ACTIVE`, and `PARTIAL_PAIR` (only x or y finite) is flagged explicitly.
4. **Ball conflict detection:** Synthetic Home/Away fixture with mismatched ball coordinates must raise an explicit error or warning flag rather than silently preferring one team's ball column.
5. **Event linkage:** Synthetic fixture with `End Frame = 0` maps to `<NA>` with instantaneous flag preserved; timestamp mismatch above tolerance raises or flags.
6. **Lazy view consistency:** `to_long_dataframe(observed_only=True)` row count equals `int((player_obs_status == OBSERVED).sum())` and matches coordinates exactly.
7. **Checksum guard:** Optional verification hook confirms raw CSV SHA-256 matches `manifest.json`.
8. **Period/match split readiness:** Verify `match_id`, `period`, and `frame_id` allow leak-free grouped splits (`DEC-004`).

## 10. Open Decisions Requiring Owner & Collaborator Approval

1. **Canonical dtype default:** Confirm `float64` default (exact raw fidelity, 77.7 MiB/match) with optional `float32` (45.6 MiB/match) for multi-match workloads.
2. **Handling 1-frame substitution overlaps in downstream metrics:** Keep raw overlap intact + flagged (`TEAM_COUNT_GT_11`) in canonical storage; decide downstream policy (e.g., flag vs exclude single frame vs keep exiting/entering player only) at Phase 2.
3. **Ball deduplication rule for future providers:** Fail loudly on Home/Away ball mismatch above tolerance (recommended) vs configurable reconciliation strategy.
4. **Metrica `End Frame == 0` representation:** Nullable `Int64` (`<NA>`) plus `end_frame_raw` / `is_instantaneous` flag vs keeping `0` sentinel.
5. **Attacking-direction metadata:** Confirm storing GK-inferred direction strictly as `source="inferred_gk"` (separate from provider-confirmed metadata) and deferring coordinate flipping to an explicit transform step.
6. **On-disk derived cache format:** Defer `.npz` vs Parquet until multi-match benchmarks justify it (recommended) or adopt `.npz` during Phase 1.
7. **Adding Metrica Games 2 & 3:** Decide whether to acquire additional sample matches to test generalization of schema assumptions (especially `y = ±0.05` clamping, overlap frames, and substitution/red-card behavior) before freezing `schema.py`.
