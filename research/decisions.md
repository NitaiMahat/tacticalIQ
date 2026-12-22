# Decision log

Recorded 2026-12-21 from pre-implementation planning. No empirical validation claimed.

## DEC-001 — Tracking data before CV

- Date: 2026-12-21
- Status: Accepted
- Context/problem: Confounding perception errors.
- Approach and alternatives: Start from existing tracking; alternative is broadcast-first.
- Technical/mathematical rationale, tradeoffs and limitations: Isolates tactical method errors; source tracking still has noise.
- Reconsideration: Revisit when reference baselines are validated.
- Related experiments: pending.
- References: literature review pending.

## DEC-002 — Absolute and relative coordinates

- Date: 2026-12-21
- Status: Proposed
- Context/problem: Translation and pitch context.
- Approach and alternatives: Preserve absolute position and investigate centered coordinates; alternative absolute only.
- Technical/mathematical rationale, tradeoffs and limitations: C = mean observed positions, p′ = p − C; translation invariant but centroid biased under missingness.
- Reconsideration: Compare recognition with translated and masked inputs.
- Related experiments: pending.
- References: literature review pending.

## DEC-003 — Permutation invariance

- Date: 2026-12-21
- Status: Proposed
- Context/problem: Ordering and role switches.
- Approach and alternatives: Investigate assignment, optimal transport, graphs or invariant nets; retain identities.
- Technical/mathematical rationale, tradeoffs and limitations: Unordered shape may be invariant to row permutations; identity-sensitive movement needs labels.
- Reconsideration: Evaluate role-switch and order perturbations.
- Related experiments: pending.
- References: literature review pending.

## DEC-004 — Temporal autocorrelation and leakage

- Date: 2026-12-21
- Status: Accepted
- Context/problem: Correlated adjacent frames.
- Approach and alternatives: Group evaluation by match or time blocks; alternative random frame split.
- Technical/mathematical rationale, tradeoffs and limitations: Independent holdout reduces leakage; few matches constrain splits; fit learned transforms on training only.
- Reconsideration: Reassess with more matches, teams and competitions.
- Related experiments: pending.
- References: literature review pending.

## DEC-005 — Classical baselines first

- Date: 2026-12-21
- Status: Accepted
- Context/problem: Model complexity.
- Approach and alternatives: Simple mathematical/statistical models before neural models.
- Technical/mathematical rationale, tradeoffs and limitations: Interpretability and measured improvement; simple methods may underfit.
- Reconsideration: Advance complexity if baseline limitations are measured.
- Related experiments: pending.
- References: literature review pending.

## DEC-006 — Research-first architecture

- Date: 2026-12-21
- Status: Accepted
- Context/problem: Premature infrastructure.
- Approach and alternatives: Local Python and notebooks; alternative production stack.
- Technical/mathematical rationale, tradeoffs and limitations: Fast reproducible iteration; integration deferred.
- Reconsideration: Integrate once core methods justify it.
- Related experiments: pending.
- References: literature review pending.

## DEC-007 — Preserve original data

- Date: 2026-12-21
- Status: Accepted
- Context/problem: Provenance and reproducibility.
- Approach and alternatives: Immutable raw data and separate derived outputs; alternative in-place edits.
- Technical/mathematical rationale, tradeoffs and limitations: Traceability and repeatable transformations, extra storage.
- Reconsideration: Revisit storage strategy without losing original bytes.
- Related experiments: pending.
- References: literature review pending.

## DEC-008 — Internal tracking representation (dense core + lazy tabular views)

- Date: 2026-12-21 (approved & implemented 2026-12-21, Sprint 3)
- Status: **Accepted / Implemented** (tested on synthetic fixtures + Metrica Games 1 & 2)
- Context/problem: Need a provider-independent schema preserving provenance, anomalies, status distinctions, and multi-match scalability for Metrica CSV/EPTS, SkillCorner, and future CV tracking.
- Approach and alternatives: Three-layer refined hybrid — (A) immutable raw files + SHA-256 manifest, (B) read-only dense NumPy core (`player_xy [T, N, 2]`, `player_obs_status [T, N] uint8`, `player_part_status [T, N] uint8`, `ball_xy [T, 2]`, `ball_obs_status [T]`, `frame_ids [T] int32`, `timestamps_s [T] float64`, `periods [T] uint8`, `frame_flags [T] uint16`) + frozen metadata dataclasses + separate `events_df`, (C) lazy on-demand `to_long_dataframe` / `to_wide_dataframe`. Default coordinate dtype is `float32` (`float64` optionally requested; intermediate math uses `float64`). Separate enums: `ObservationStatus` (`OBSERVED`, `MISSING`, `PARTIAL_PAIR`), `ParticipationStatus` (`UNKNOWN`, `CONFIRMED_ACTIVE`, `CONFIRMED_INACTIVE`), and `EstimateSource` (`NONE`, `INTERPOLATED`, `EXTRAPOLATED`, `MODEL_ESTIMATED` — reserved, no unused reconstruction arrays allocated yet). Home/Away ball arrays are checked for mask equality and coordinate agreement (`atol=1e-6`) before deduplication; conflicts raise `ValueError`. Metrica `End Frame == 0` with `End Time == 0.0` and `Start Frame > 0` maps to nullable `end_frame_id=<NA>` while retaining `end_frame_raw=0` and `is_zero_end_frame_sentinel=True`. Inferred GK roles and attacking directions are explicitly tagged `source="inferred_gk"`; inferred substitution spans are stored separately (`confirmed=False`). Persistent derived caching is deferred.
- Technical/mathematical rationale, tradeoffs and limitations: Measured resident memory for Game 1 (`T=145,006, N=28`) is `42.04 MiB` arrays + `0.759 MiB` events = `42.80 MiB` (`39.07 MiB` for Game 2, `T=141,156, N=26`). Arrays are set non-writeable to protect source observations. Preserves out-of-bounds values, NaNs, partial pairs, and overlap frames without silent clipping or dropping. Tradeoff: slightly more indexing code than wide CSVs, and `float32` introduces ~`1e-5 m` coordinate rounding relative to raw CSV decimals (acceptable for tracking data; `float64` remains available).
- Reconsideration: Add persistent derived caching (`.npz`/Parquet) when multi-match I/O warrants it; allocate reconstruction storage when Phase 5 imputation begins; add separate EPTS adapter (`metrica_epts.py`) for Game 3.
- Related experiments: Metrica Game 1 detailed audit, Games 1–3 cross-match comparison, Sprint 3 integration tests and reconstruction figures.
- References: Metrica Sports sample-data repo (`e706dd506b360d69d9d123d5b8026e7c0236bcd8`).
