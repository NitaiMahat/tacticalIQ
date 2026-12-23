# Development log

## 2026-12-21 — Initial research foundation

Objective: initialize the repository, environment, acquisition, audit and research infrastructure.

- Existing repository had an empty main branch and an origin remote. Created the requested scaffold, docs, research records, scripts and offline tests.
- Verified provider Game 1 paths and Git blob hashes via the public API. Acquired all three original CSVs and recorded SHA-256, size, source and UTC timestamps in the ignored manifest.
- System Python 3.9 and Conda Python 3.14 were outside the requested range; an existing Python 3.11 symlink was broken. Conda default channels required terms acceptance, so installed Python 3.12.16 locally using conda-forge, then created .venv.
- Literature seed reviewed: Bialkowski et al. 2014 and Somers et al. 2024. Further literature review remains open.
- Installed all requested dependencies, editable package, and pinned direct dependency versions. pip check reported no broken requirements. Initial lint identified unused notebook imports, UTC alias and string formatting; corrected these. Ruff lint and format checks passed. All 14 pytest tests passed including notebook validation and offline fixture/validation checks.
- Executed audit on all three original files. Tracking has 145,006 frames per team at constant 25 Hz, aligned frame keys and duplicate ball columns across teams. Each team has 14 recorded identifiers, mostly 11 complete pairs per frame, and three frames with 12 pairs. Ball is missing in 56,755 frames. Some positions lie outside nominal pitch boundaries; one event end-frame reference is zero.
- Remaining work: interpretation of anomalies, explicit schema and participation metadata, literature review and initial pitch visualization. Next session should agree on ingestion and coordinate conventions before implementing the pipeline. No commits or pushes performed.

## 2026-12-21 — Sprint 2: detailed Game 1 audit & representation design

Objective: deeply audit Metrica Sports Sample Game 1 raw CSVs, generate diagnostic figures, propose a provider-independent internal tracking representation, and add `GEMINI.md` without implementing production ingestion or downstream algorithms.

- Created `GEMINI.md` referencing `AGENTS.md` and `PROJECT_STATUS.md` as the primary instructions.
- Implemented read-only diagnostic script `scripts/audit_metrica_detailed.py` and offline synthetic unit tests in `tests/test_audit_detailed.py`. Generated `reports/data_audit/metrica_game_1_detailed_audit.md` and 5 figures in `reports/figures/data_quality/`.
- Visual inspection of generated figures caught two bugs before finalization: (1) `log_bins` lower edge used `max(durs.min(), 0.03)` (`0.04`), which excluded 18 single-frame (`0.04 s`) missing-ball intervals from the histogram due to float rounding — fixed to `0.03` with an assertion `sum(counts) == len(durs)`; (2) overlapping scientific-offset frame tick labels on Figure 2 zoom insets — fixed with plain non-offset ticks. Also corrected a premature draft interpretation regarding 12-player overlap separation: actual data shows **bit-for-bit identical `(x, y)` coordinates** (`exact_eq=True`, `sep = 0.0000`) near the halfway-line bottom touchline.
- Key verified findings:
  - Raw checksums verified (3 files unchanged, 62.66 MiB total); Home/Away keys and ball arrays are bit-identical at constant 25 Hz (`145,006` frames).
  - Events CSV has 0 explicit substitution events, 1 sentinel `End Frame = 0` (`KICK OFF`, row 0), 0 period/timestamp mismatches, and median Event-vs-Tracking ball discrepancy of `0.00445` norm (`~0.39 m` assuming 105×68 m) with outliers up to `0.79161` norm (`~82.99 m`).
  - All 28 players have 1 continuous span and 0 missing frames within span; 6 single-frame 12-player overlaps (3 Home, 3 Away) occur at complementary substitution boundaries with exact coordinate equality.
  - Ball missingness is 39.14% (56,755 frames, 155 intervals, mean `14.65 s`, median `7.84 s`, max `131.68 s`), strongly MNAR/bimodal (48 intervals `<0.5 s` = 0.22% of missing frames; 70 intervals `>=10 s` = 92.77%).
  - Out-of-bounds coordinates outside `[0, 1]`: 26/28 players (30,437 player-frames; 24,422 frames), with exact player `y` clamping at `-0.05` (71) and `1.05` (663) and 0 player-frames beyond `0.05`; ball OOB on 2,423 frames (`x ∈ [-0.04548, 1.05996]`, 6 frames `>0.05`).
  - Memory (Game 1): combined wide DF `67.48 MiB`, dense NumPy `f64`+masks `77.72 MiB`, dense NumPy `f32`+masks `45.64 MiB`, events `0.541 MiB`; long-format all-slots est. `102.2 MiB` (cat+f32) to `1,262.3 MiB` (naive str).
- Wrote `docs/tracking_representation.md` and recorded `DEC-008` (Proposed) in `research/decisions.md`. Updated `PROJECT_STATUS.md`, `ROADMAP.md`, and `research/open_questions.md`.
- Validation: `ruff check .` passed; `ruff format --check .` passed (35 files); `pytest -q` passed (`19 passed in 10.01s`, 0 warnings, 0 failed, 0 skipped); SHA-256 and byte-size checks passed for all 3 raw CSVs; `git ls-files data/raw/` empty. Note: `scripts/audit_metrica_detailed.py` was not re-run after formatting/dtype-warning cleanup because numerical logic was unchanged.
- Scope note: no production `src/tactiq/loading/` modules, coordinate transforms, imputation, or tactical algorithms implemented. No commits or pushes performed.
- Limitations: single-match scope (Metrica Game 1 only); no explicit substitution log; physical meter conversions assume documented 105×68 m pitch; long-format RAM figures are extrapolated from a 10k-row sample.
- Next step: review `metrica_game_1_detailed_audit.md` and `docs/tracking_representation.md` with owner and research collaborator to approve/revise `DEC-008` before implementing Phase 1 ingestion.

## 2026-12-21 — Sprint 3: ingestion pipeline, coordinates, Games 2–3, reconstruction & animation

Objective: implement approved `DEC-008` tracking pipeline, coordinate transforms, Metrica Games 2 & 3 acquisition/comparison, first real pitch reconstructions, 10 s animation preview, executed notebook, tests, and research interpretation corrections.

- Approved & implemented `DEC-008` under `src/tactiq/`:
  - `src/tactiq/tracking.py`: read-only dense NumPy `TrackingData`, `CoordinateSpec`, metadata dataclasses, `ObservationStatus` (`OBSERVED`, `MISSING`, `PARTIAL_PAIR`), `ParticipationStatus` (`UNKNOWN`, `CONFIRMED_ACTIVE`, `CONFIRMED_INACTIVE`), reserved `EstimateSource`, `FrameFlag`, zero-copy frame/interval slicing (`searchsorted` lookup), lazy `to_long_dataframe` / `to_wide_dataframe`.
  - `src/tactiq/coordinates.py`: `float64`-computed invertible transforms across `normalized_top_left`, `metric_top_left`, `metric_bottom_left`, and `metric_center` preserving `NaN`s, partial pairs, and OOB coordinates without mutation or clipping.
  - `src/tactiq/loading/metrica.py`: reusable `load_metrica_match` (Games 1 & 2 CSV format) with optional SHA-256 verification, strict Home/Away temporal and ball agreement checks (`atol=1e-6`), sentinel `End Frame == 0` normalization retaining raw + flag, `UNKNOWN` participation default, and `inferred_gk` direction tags.
  - `src/tactiq/visualization/pitch.py` & `animation.py`: true-aspect `mplsoccer` pitch reconstruction (`plot_frame`) and timestamp-paced GIF animation (`animate_interval`) reusing static pitch geometry with non-bridging movement trails.
- Extended `scripts/download_metrica.py` (`--games 1 2 3`) and acquired Metrica Sample Games 2 & 3 (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`; Game 1 untouched; all 9 raw files SHA-256 verified). Repo has no formal LICENSE file (README requests attribution and responsible use).
- Generated `reports/data_audit/metrica_cross_match_comparison.md` via `scripts/compare_metrica_games.py`:
  - Game 2 (`141,156` frames, `26` slots: Home 14, Away 12; `41.01%` ball missing; `0` zero `End Frame` sentinels; raw label `'Player 26'` contains a space, preserved verbatim). Both Games 1 & 2 show single-frame exact-coordinate 12-player overlaps (`6` in G1, `4` in G2) and exact player `y = ±0.05` hits (`734` in G1, `1,023` in G2).
  - Game 3 uses FIFA EPTS (`metadata.xml` + `tracking.txt`, `143,761` lines, `35` players, `25 Hz`, `105×68` normalized, `32.22%` ball NaN lines) + nested JSON events (`3,620` events including `CARRY`: `1,395`). Adapter deferred.
- Generated `reports/figures/game_1_first_reconstruction.png` (Frame 34336), 3 diagnostic figures (`game_1_diag_missing_ball.png` f=1925, `game_1_diag_sub_overlap.png` f=46706, `game_1_diag_oob_player.png` f=8976), and 10 s clip `reports/figures/game_1_clip_10s.gif` (Frames 34211–34461, `1.83 MiB`, PillowWriter since `ffmpeg` is absent). Visually verified all 4 PNGs.
- Updated and executed `notebooks/01_data_exploration.ipynb` via `jupyter nbconvert --execute` (`92 KB`, using relative URL for GIF to avoid base64 bloat).
- Benchmarks (macOS arm64, Python 3.12.16, NumPy 2.5.5): Game 1 load + SHA-256 `0.210 s`; resident `f32` `42.80 MiB` (`42.04 MiB` arrays + `0.759 MiB` events); 10,000 ID lookups `15.99 µs/frame`; full-match transform `0.0651 s`; 10 s GIF `6.67 s`.
- Updated research docs (`research/decisions.md`, `mathematical_foundations.md`, `limitations.md`, `docs/architecture.md`, `tracking_representation.md`, `dataset_catalog.md`, `ROADMAP.md`, `PROJECT_STATUS.md`) with explicit epistemic distinctions (nonuniform missingness vs MNAR, recorded outputs vs ground truth, suspected export artifacts vs confirmed behavior, possible clamping vs provider docs, event discrepancies vs proven tagging errors).
- Validation: `ruff check .` passed; `ruff format --check .` passed (44 files); `pytest -v` passed (**28 passed, 0 failed, 0 skipped** in `2.64s`); all 9 raw files verified unchanged; `git ls-files data/raw/` empty. Note: caught and fixed an `axis=1` vs `axis=-1` bug in the synthetic test fixture helper during test execution, caught by `TrackingData._validate()`.
- Deferred / next step: Metrica Game 3 EPTS adapter, MP4 encoder (`ffmpeg`), persistent derived caches, and Phase 2 spatial mathematical modeling (pending design discussion). No commits or pushes performed.

## 2026-12-21 — Phase 2 Core: spatial metrics & kinematics (`src/tactiq/metrics/`)

Objective: implement and test `team_shape.py` and `kinematics.py` in `float64` `metric_center` coordinates on synthetic fixtures and Metrica Games 1 & 2, keeping raw `TrackingData` immutable and deferring Game 3 EPTS, notebooks, and ML.

- Created `src/tactiq/metrics/__init__.py`, `team_shape.py`, `kinematics.py`, and `tests/test_metrics.py`.
- Key bug caught by real-data integration test: initial naive duplicate-coordinate deduplication fired on ordinary 11-player frames where distinct players share identical moving coordinates (G1: `2,585` H / `820` A; G2: `2,417` H / `448` A), erroneously dropping a 10th outfield player. Fixed by deduplicating exact pairs strictly when `raw_team_obs > max_team_players` (`11`), yielding exact substitution overlap counts (`3, 3` in G1; `3, 1` in G2) while reporting `colocated_normal_frames` explicitly in `TeamShapeMetadata`.
- Key empirical anomalies uncovered without clipping/filtering:
  - Raw player speed quantiles are realistic (`med = 1.35 / 1.37 m/s`, `p99 = 6.22 / 6.04 m/s`, `p99.9 = 8.05 / 8.05 m/s`), while extremes reach `478.05 m/s` (G1 `f=71279–71282`, `Player3`) and `181.94 m/s` (G2 `f=67960–67964`, `Player15`) during provider halftime side-swap transitions in early Period 2 (pre-kickoff).
  - Raw ball speed spikes reach `660.43 m/s` (G1 `f=77580–77581`) and `348.56 m/s` (G2 `f=8147–8148`) from 1-frame teleports.
  - Game 2 Away max raw width hits `74.80 m` (`68 × 1.10`, simultaneous `±0.05` y bounds) vs `60.46 m` trimmed `p5–p95`.
- Runtimes (macOS arm64, Python 3.12.16, NumPy 2.5.5): `compute_team_shape` `~6.1–6.4 s`/team (dominated by `scipy.spatial.ConvexHull` over ~145k frames); `compute_kinematics` `0.14–0.16 s`/match.
- No commits or pushes performed; Game 3 EPTS adapter remains deferred.

## 2026-12-21 — Phase 2.5: active-play state & kinematic quality flagging (`src/tactiq/quality/`)

Objective: add non-destructive kinematic quality flags, pre-kickoff window masking, and conservative estimated `PlayState` classification without modifying raw `TrackingData` or metric outputs.

- Created `src/tactiq/quality/__init__.py`, `flags.py`, `play_state.py`, and `tests/test_quality.py`.
- Handled Metrica event nuances discovered during inspection: Game 1 row 0 `KICK OFF` zero end-frame sentinel (`end_frame_id=<NA>`, `start_frame_id=1`) anchored cleanly on `start_frame_id`; Game 2 P2 first kickoff labeled `KICK OFF-RETAKEN` (`frame_id=67992`), matched via substring `"KICK OFF"`.
- Verified findings on Games 1 & 2:
  - Game 1: `866` pre-kickoff frames (P2 `71269–72134`, containing `Player3` halftime jump `71279–71282`); `386` implausible player-speed player-frames (`381` frames: `16` pre-KO, `365` outside); `137` implausible ball-speed frames (all outside pre-KO, catching `77580–77581`). Player speed `p99.9` / `max`: `8.05 / 478.05` → `8.06 / 69.48` (excl. pre-KO) → `7.98 / 11.98` (excl. pre-KO + flag).
  - Game 2: `100` pre-kickoff frames (P1 `1–50`, P2 `67942–67991`, containing `Player15` halftime jump `67960–67964`); `996` implausible player-speed player-frames (`955` frames: `39` pre-KO, `916` outside); `129` implausible ball-speed frames (all outside pre-KO, catching `8147–8148`). Player speed `p99.9` / `max`: `8.05 / 181.94` → `8.02 / 87.31` (excl. pre-KO) → `7.77 / 11.99` (excl. pre-KO + flag).
  - Estimated `PlayState`: G1 `57.98%` active (`84,074`) / `32.95%` stoppage (`47,785`) / `8.47%` unknown (`12,281`) / `0.60%` pre-KO (`866`); G2 `58.39%` (`82,425`) / `34.83%` (`49,161`) / `6.71%` (`9,470`) / `0.07%` (`100`).
- No commits or pushes performed; Game 3 EPTS adapter and ML clustering remain deferred.

## 2026-12-21 — Phase 3 Core: classical clustering baseline & partial-observability masking benchmark

Objective: build compact 1 Hz team-state features, leakage-free K-Means/GMM baselines (`k ∈ {3,4,5,6}`), cross-match evaluation (G1↔G2), and seeded masking/noise benchmark without mutating source arrays or adding Game 3 EPTS / deep learning.

- Created `src/tactiq/features/team_state.py`, `src/tactiq/discovery/baseline.py`, `src/tactiq/experiments/masking_benchmark.py` (with `__init__.py` exports), `tests/test_discovery.py`, and `scripts/run_phase3_baseline.py`.
- Note: `orient_attack_direction=True` rotates Period 2 `-x`-attacking centroids 180° around center so `+x` consistently points forward across halves/matches (flagged via `uses_inferred_attack_direction`). `masking_benchmark.py` extracts compact `{t-1, t, t+1}` neighborhoods around reference timestamps so full central-difference kinematics match verbatim at ~15× faster runtime, and uses `min_players_eval=3` so coverage loss under 30% dropout is measured transparently alongside ARI/MAE.
- Measured results (G1 `6,718` 1 Hz active rows; G2 `6,587` rows):
  - `k=4` cross-match: G1→G2 KM sil `0.223 → 0.232`, GMM sil `0.178 → 0.174`, H `0.236 → 0.240`; G2→G1 KM sil `0.232 → 0.210`, GMM sil `0.192 → 0.147`, H `0.273 → 0.318`.
  - Masking benchmark (fit G1 `k=4`, eval degraded G2, `seed=42`): `rand_0`/`noise_0` exact (`ARI=1.000`, `MAE=0.00`); `rand_10` (`10.0%` drop: KM ARI `0.825`, GMM ARI `0.734`, `b_W=-1.09 m`) vs `edge_26m` (`9.9%` drop: KM ARI `0.667`, GMM ARI `0.509`, `b_W=-5.30 m`); `edge_18m` (`28.4%` drop: KM ARI `0.343`, GMM ARI `0.228`, `b_W=-14.03 m`, `H=0.136`, `dH=-0.105` — overconfident under shift); `noise_0.5m` (`MAE_W=0.40 m`, `MAE_S=9.05 m/s` from unsmoothed i.i.d. finite-difference noise amplification → KM ARI `-0.001`, GMM ARI `0.017`, `dH=-0.216`).
- Limitations: only 2 matches (limited cluster interpretability and cross-team generalization); single seed (`42`) reported in summary script; Gaussian noise applied i.i.d. per frame without temporal correlation or Savitzky-Golay smoothing.
- No commits or pushes performed; Game 3 EPTS adapter and deep learning remain deferred.

## 2026-12-21 — Phase 3.5: feature-set ablations & Mahalanobis OOD diagnostic

Objective: confirm all 41 tests pass, compare `full_raw` vs `shape_only` vs `full_savgol` (`window_length=11`, `polyorder=2` on `(vx, vy)`), and add `mean_n_observed` + minimum GMM component Mahalanobis distance diagnostics.

- Full baseline `pytest -v`: **41 passed in 29.84 s**.
- Added `min_mahalanobis_distances` (`src/tactiq/discovery/baseline.py`, exported in `__init__.py`, verified against `scipy.spatial.distance.mahalanobis` to `1e-10`). Extended `src/tactiq/experiments/masking_benchmark.py` with `mean_n_observed`, `ref/deg_mean_min_mahalanobis`, `mahalanobis_delta`, and optional `savgol_window` / `savgol_polyorder` (automatically expanding local neighborhood radius to `window//2 + 1`).
- Created and executed `scripts/run_phase3_ablations.py` (G1 `k=4` → degraded G2, `seed=42`, 10 conditions; 3m16s total).
- Key results:
  - `min_mahalanobis_distances` reliably flags both `edge_18m` (`full_raw`: `2.69 → 5.10`, `+2.41`) and `noise_0.5/1.0/2.0m` (`7.97 / 18.13 / 40.02`) even when GMM entropy falsely collapses (`0.240 → 0.136 / 0.024 / 0.004 / 0.000`).
  - `shape_only` dominates under i.i.d. position noise (`noise_0.5/1.0/2.0m` KM ARI `0.949 / 0.896 / 0.801`; GMM ARI `0.926 / 0.864 / 0.717`), `full_savgol` cuts speed MAE ~4.3–6× vs `full_raw` (`1.53 / 4.15 / 9.92` vs `9.05 / 20.03 / 42.18 m/s`) rescuing `noise_0.5m` (`KM 0.506`, `GM 0.702`) before failing at `1.0–2.0 m`, while `full_raw`/`full_savgol` slightly outperform `shape_only` under dropout (`rand_20`: KM `0.701/0.699` vs `0.655`; `edge_18m`: `0.343/0.345` vs `0.293`).
- Limitations: single match pair (G1→G2), single seed (`42`), i.i.d. Gaussian noise rather than temporally correlated CV jitter, SavGol applied to velocity vectors rather than positions. No commits or pushes performed.

## 2026-12-21 — Phase 4: Game 3 FIFA EPTS adapter (`src/tactiq/loading/metrica_epts.py`)

Objective: implement a custom zero-`kloppy` FIFA EPTS loader for Metrica Sample Game 3 returning the exact same read-only `TrackingData` schema, verify all 3 matches pass through Phase 2/2.5 modules, and document EPTS quirks.

- Created `src/tactiq/loading/metrica_epts.py` (exported from `tactiq.loading`) and `tests/test_metrica_epts.py`. Added `"CARRY"` to `_is_active_trigger` in `src/tactiq/quality/play_state.py`.
- Key EPTS schema quirks handled:
  - 11 dynamic `<DataFormatSpecification startFrame="..." endFrame="...">` blocks remap the 22 positional tokens per line across substitutions into 35 stable player slots (`FIFATMA`→`home`, 17 slots; `FIFATMB`→`away`, 18 slots).
  - `tracking.txt` omits timestamps; derived as `frame_id / FrameRate` (`25 Hz`, verified to `9.095e-13 s` against `events.json`).
  - JSON `subtypes` appear in 3 shapes (`null`, single `dict`, `list[dict]`) — normalized to `NaN` / name / `"-"`-joined string while preserving `subtypes_raw`.
  - No 1-frame substitution overlaps (`TEAM_COUNT_GT_11=0`, `ov_dedup=0`) and no `y = ±0.05` clamping (`y min = -0.07787`, `0` hits), unlike legacy CSV Games 1 & 2.
- Verified Game 3 summary: `(143761, 35, 2) float32`, `53.53 MiB` resident, `0.97 s` load w/ SHA-256 verify, `32.22%` ball missing, `3,620` events (`CARRY`: `1,395`), inferred GK directions match XML declarations exactly (`home`: `-x`/`+x`, `away`: `+x`/`-x`). Raw player speed max `47.47 m/s` → `38.00 m/s` (excl. pre-KO) → `11.98 m/s` (excl. pre-KO + flag). `PlayState`: `67.77%` active / `23.59%` stoppage / `8.09%` unknown / `0.55%` pre-KO.
- No commits or pushes performed; deep learning remains deferred.

## 2026-12-21 — Phase 4.5: 3-match LOMO evaluation & publication-ready figures

Objective: execute leave-one-match-out (LOMO) cross-match evaluation across Metrica Games 1, 2 (CSV), and 3 (FIFA EPTS), run the hardest unseen cross-schema masking benchmark (`G1+G2 → degraded G3`), save structured results, and generate 3 publication-ready 300-dpi figures.

- Created `scripts/run_phase4_3match_eval.py`, `scripts/plot_phase4_figures.py`, `reports/phase4_3match_results.json` (`253.9 s`), and 3 visually inspected PNGs under `reports/figures/phase4/` (`fig1_dropout_asymmetry.png` `348 KiB`, `fig2_entropy_vs_mahalanobis.png` `230 KiB`, `fig3_lomo_stability.png` `202 KiB`).
- 1 Hz `ACTIVE_ESTIMATED` row counts: `G1=6,718`, `G2=6,587`, `G3=7,785` (`21,090` total).
- Confirmed all 3 research findings generalize to unseen EPTS `G3`:
  - **LOMO (`k=4`):** `full_raw` KM sil `0.224→0.213` (`G1+G2→G3`), `0.222→0.233` (`G1+G3→G2`), `0.219→0.219` (`G2+G3→G1`).
  - **`H4` (edge > random):** `edge_22m` (`22.0%` drop: KM ARI `0.429`, width bias `-10.88 m`) degrades worse than even `rand_30` (`30.1%`: `0.479`, `-4.01 m`).
  - **`H6` (entropy miscalibration) & Mahalanobis OOD:** `edge_18m` drops entropy (`-0.103` `full_raw`, `-0.207` `shape_only`) while `dM_min` rises `+2.88` to `+3.02`; `noise_0.5–2.0m` collapses `full_raw` entropy to `0.000–0.001` (`dH≈-0.304`) while `dM_min` spikes `+5.53 / +15.89 / +37.42`.
  - **`shape_only` noise robustness:** `noise_0.5/1.0/2.0m` holds KM ARI `0.940 / 0.885 / 0.779` (`GMM ARI: 0.894 / 0.783 / 0.612`).
- Limitations: 3 matches total (single competition sample), single seed (`42`), i.i.d. position noise rather than temporally correlated CV jitter. No commits or pushes performed.

## 2026-12-22 — Phase 5: frame-level error-detection AUROC & paper draft skeleton

Objective: quantify frame-level GMM error-detection AUROC for predictive entropy `H`, min-Mahalanobis `dM_min`, and `missing_count` across `G1+G2 → degraded G3` (`rand_20`, `edge_18m`, `noise_0.5/1.0/2.0m`), save JSON results, and draft `docs/paper_draft.md`.

- Created `scripts/run_phase5_ood_auroc.py`, `reports/phase5_ood_auroc.json` (`158.6 s`), and `docs/paper_draft.md` (grounded solely in verified repo metrics; primary-literature review noted open).
- Key regime-dependent finding: no single detector dominates across all perturbations:
  - `edge_18m` (`61.9–68.1%` err): `H` fails (`0.364–0.502`, inverted on `shape_only`), while `dM_min` (`0.762–0.770`) and `missing_count` (`0.801–0.812`) separate errors cleanly.
  - `rand_20` (`28.8–29.9%` err): `missing_count` (`0.690–0.736`) outperforms `H` (`0.592–0.676`) and `dM_min` (`0.615–0.675`).
  - `shape_only` `noise_0.5/1.0/2.0m` (`4.1–16.9%` err, on-manifold): `H` excels (`0.902 / 0.874 / 0.791`) while `dM_min` sits near chance (`0.476–0.504`).
  - `full_raw` `noise_0.5–2.0m` (`86.5–86.6%` err, catastrophic uniform shift): within-batch AUROC collapses for all detectors (`≤0.503`) despite massive dataset-level `dM_min` shift (`+5.53` to `+37.42`).
- No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 5.5: temporal smoothing baseline & composite uncertainty score

Objective: evaluate lightweight temporal smoothing (`maj_5`, `maj_11`, Markov-Viterbi fit strictly on `G1+G2`) and leakage-free composite uncertainty detectors (`rank_avg`, `LogisticRegression` fit strictly on self-degraded `G1+G2`) on unseen `G3` EPTS.

- Created `scripts/run_phase5_5_temporal_and_composite.py` and `reports/phase5_5_results.json` (`80.7 s`). Updated `docs/paper_draft.md` with Section 4.4.
- Temporal smoothing: `maj_11` halves clean flicker (`5.69→2.77/min` `full_raw`, `7.26→3.35/min` `shape_only`) and lifts `rand_20` GMM ARI (`0.397→0.584` `full_raw`, `0.388→0.519` `shape_only`), while systematic `edge_18m` bias stays flat (`0.061→0.052`, `0.139→0.156`).
- Composite uncertainty: `full_raw` `rank_avg` wins both dropout regimes (`rand_20: 0.801`, `edge_18m: 0.825`); `shape_only` `logreg` (`coef=[0.842, -0.153, 1.904]`) balances all 4 regimes (`0.751 / 0.790 / 0.896 / 0.789`). `full_raw` `logreg` (`[-0.053, 0.824, 0.047]`) was dominated by noise-collapse errors during `G1+G2` fitting.
- No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 6: Hungarian role matching & centroid-bias evaluation (`src/tactiq/roles/`)

Objective: implement permutation-invariant Hungarian role matching (`DEC-003`) with rectangular missing-player support, quantify centroid shift (`DEC-002`) and still-observed role flip rate under random vs touchline dropout (`G1+G2` template → unseen `G3` EPTS).

- Created `src/tactiq/roles/__init__.py`, `matching.py`, `centroid_bias.py`, `tests/test_roles.py`, `scripts/run_phase6_roles.py`, and `reports/phase6_role_bias_results.json` (`5.0 s`).
- Template fitted strictly on `13,324` complete 10-outfield `G1+G2` active frames (`14` iters, final shift `0.0000 m`).
- Unseen `G3` (`seed=42`): `rand_0` exact (`0.00 m`, `0 / 78,080` flips); `rand_10/20/30`: `||dc||=1.48/2.59/3.58 m`, flip `10.89% / 18.83% / 25.30%`; `edge_26m/22m/18m` (`12.8/22.0/32.8%` drop): `||dc||=2.35/3.89/5.46 m` (`p95=7.20/10.32/12.49 m`), `|dy|=2.14/3.57/4.99 m`, signed `dx=-0.31/-0.42/-0.46 m`, flip **`18.75% / 28.18% / 37.93%`**.
- Note: symmetric left/right dropout hides lateral shift in signed `dy_bias` (`-0.06` to `+0.03 m`); always report `|dy|` and `||dc||_2` alongside signed bias.
- No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 6.5: Phase 6 publication figure & paper draft integration

Objective: generate a publication-ready two-panel figure from `reports/phase6_role_bias_results.json` and integrate the Phase 6 Hungarian role / centroid-bias findings into `docs/paper_draft.md`.

- Created `scripts/plot_phase6_figure.py` (Okabe-Ito palette matching `scripts/plot_phase4_figures.py`, 300 dpi) and generated `reports/figures/phase6/fig4_centroid_bias_and_role_flips.png` (Panel A: mean & p95 `||Δc||₂` centroid shift vs. empirical dropout %; Panel B: still-observed role flip rate % vs. empirical dropout %). Visually inspected and nudged `edge_26m` / `rand_0` label offsets to eliminate line contact.
- Updated `docs/paper_draft.md` (header → `Phases 0–6.5`) with Section `4.5`, the full 7-row `G1+G2 → unseen G3 EPTS` centroid-bias and role-flip table, reference to `fig4_centroid_bias_and_role_flips.png`, and explicit discussion of symmetric signed `dy` cancellation vs. `|dy|` / `||Δc||₂` p95 distortion and backward `dx` bias (`-0.31` to `-0.46 m`).
- Updated `PROJECT_STATUS.md`. No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 7: multi-seed variance & 95% Student-*t* CIs (`G1+G2 → G3`)

Objective: quantify stochastic degradation-seed variance across 5 seeds (`[42, 43, 44, 45, 46]`) on frozen `G1+G2` models (`random_state=42`) and the 10-role Hungarian template, reporting `mean`, `std`, and 95% Student-*t* CIs (`df=4`) alongside deterministic `edge_26m/22m/18m`.

- Created `scripts/run_phase7_multiseed_ci.py` and saved `reports/phase7_multiseed_ci.json` (`88.3 s`). Used full `m3` for role stability and `radius=1` compact neighborhood for clustering/OOD so seed `42` reproduced Phases 4.5, 5, and 6 verbatim (`max |diff| = 0.00e+00`).
- Headline gaps (`edge_22m` vs `rand_30` 95% Student-*t* CI) all hold far beyond seed variance except one flagged nuance:
  - `KM ARI`: `full_raw` `0.429` vs `0.488 ± 0.006` (`-10.1 SD`), `shape_only` `0.416` vs `0.491 ± 0.006` (`-13.2 SD`).
  - `shape_only GMM ARI`: `0.171` vs `0.261 ± 0.005` (`-17.1 SD`).
  - Nuance: `full_raw GMM ARI` `edge_22m` (`0.238`) sits slightly above `rand_30` (`0.226 ± 0.007`, `+1.9 SD`), while `edge_18m` drops to `0.061`.
  - Role flips: `28.18%` vs `25.17 ± 0.20%` (`+15.3 SD`); `||Δc||₂` mean `3.89` vs `3.55 ± 0.02 m` (`+15.3 SD`), p95 `10.32` vs `8.18 ± 0.08 m` (`+25.3 SD`).
- Updated `docs/paper_draft.md` (Section `4.6` + Limitations) and `PROJECT_STATUS.md`. Note: CIs capture masking-seed variance on fixed `G1+G2` models and held-out `G3`, not match-sampling or initialization variance. No commits or pushes performed.

## 2026-12-22 — Phase 8: SkillCorner Open Data acquisition, MIT license check & audit

Objective: verify `SkillCorner/opendata` licensing and file structure, acquire 3 representative matches with LFS SHA-256 verification, audit native broadcast partial observability and `is_detected` provenance, and propose a minimal `DEC-008` adapter contract (no adapter implemented yet).

- Verified `SkillCorner/opendata` (`4340d274572876239c154c90bc507a9b3250a656`): **MIT License**, `20` 2024/2025 A-League matches in `data/matches.json`, 10 Hz `tracking_extrapolated.jsonl` hosted via Git LFS (`media.githubusercontent.com`).
- Created `scripts/download_skillcorner.py` and downloaded `1996435` (`84.53 MiB`), `2015213` (`97.30 MiB`), and `2017461` (`85.40 MiB`) plus metadata/events into gitignored `data/raw/skillcorner/`; all LFS SHA-256 and byte sizes verified.
- Created `scripts/audit_skillcorner.py` → `reports/data_audit/skillcorner_audit.json` and wrote `reports/data_audit/skillcorner_audit.md`:
  - `2015213` pitch is `106.0 × 68.0 m` (`1996435` & `2017461` are `105.0 × 68.0 m`). Coordinate axes match `metric_center` (`origin="center"`, `+x` right, `+y` up) verified by GK period flips and `y_top_left > y_bottom_left` on `100%` of camera-present frames.
  - `12.1%–18.3%` of populated frames lack `image_corners_projection` (`98.85%–99.97%` extrapolated camera-cut/replay frames). On camera-present frames, `25.13%–38.69%` of player-frames are extrapolated, `74.1%–93.7%` of team-frames have `< 10` detected outfield players (mean `6.52–8.00`), and the perspective trapezoid (`top 63.6–70.6 m` vs `bottom 14.2–23.5 m`) produces a `+1.75` to `+2.95 pp` near-side (`y<0`) extrapolation asymmetry.
  - Ball in-period: `18.96%–30.88%` missing, `14.59%–19.89%` extrapolated, `54.53%–61.14%` detected.
- Proposed minimal `load_skillcorner_match` contract (`detected_only` default mapping `is_detected=False` to `MISSING` / `NaN`, with optional companion `SkillCornerExtras` for extrapolated coords + `camera_polygon [T, 4, 2]`). Updated `PROJECT_STATUS.md`. No commits or pushes performed; adapter implementation deferred pending review.

## 2026-12-22 — Phase 8.5: SkillCorner loader & real camera-polygon replay onto Metrica G3

Objective: implement `src/tactiq/loading/skillcorner.py` with the approved `SkillCornerExtras` contract, add unit/integration tests, and replay `102,919` real SkillCorner broadcast camera trapezoids onto frozen `G1+G2 → unseen G3 EPTS` vs. matched-rate symmetric edge (`|y|>14.902 m`) and random dropout.

- Implemented `src/tactiq/loading/skillcorner.py` (exported from `tactiq.loading`): strictly separates `is_detected=True` (`OBSERVED`) from `is_detected=False` (`NaN`/`MISSING` in `TrackingData`, preserved in `SkillCornerExtras` as `EstimateSource.EXTRAPOLATED`), maps `playing_time` → `CONFIRMED_ACTIVE`/`CONFIRMED_INACTIVE` (`UNKNOWN` if missing), stores read-only `camera_polygon [T, 4, 2]`, `camera_present [T]`, and `ball_z`.
- Added `tests/test_skillcorner.py` (synthetic contract tests + real `1996435` integration test).
- Created `scripts/run_phase8_camera_polygon_replay.py` → `reports/phase8_camera_polygon_replay.json` (`65.8 s`, 5 seeds `[42..46]`). Caught and tracked unrotated `dy_world_bias_m` so Period 2's 180° attacking flip does not cancel near-side camera drift.
- Key findings at matched `42.45%` drop (near `y<0`: `52.02%`, far `y≥0`: `32.92%`):
  - `KM ARI`: `full_raw` `0.226 ± 0.006` (edge `0.209`, rand `0.380 ± 0.003`); `shape_only` `0.173 ± 0.006` (edge `0.183`, rand `0.370 ± 0.004`).
  - Centroid shift: **`dy_world = +3.26 ± 0.10 m`** (vs oriented `dy_b = -0.04 m`), `dx_b = +0.85 ± 0.04 m`, **`||Δc||₂ = 9.00 ± 0.09 m` (`p95 = 20.80 ± 0.17 m`)** vs edge `6.46 m` (`p95 14.01 m`) and rand `4.82 m` (`p95 11.04 m`).
  - Role flips: `40.91 ± 0.51%` vs edge `44.43%` and rand `32.64 ± 0.45%`.
  - OOD AUROC: `H` `0.569 / 0.477` (`dH = -0.063 / -0.138`), `dM_min` `0.698 / 0.667`, `missing_count` `0.748 / 0.710`.
- Updated `PROJECT_STATUS.md`. Caveat: cross-match polygon replay produces higher dropout (`42.45%`) than native SkillCorner camera-present frames (`25.1–38.7%`) due to uncoupled operator framing anticipation. No commits or pushes performed.

## 2026-12-22 — Phase 8.6: real camera-polygon figure & paper draft integration

Objective: generate a publication-ready 3-panel figure (`fig5`) from `reports/phase8_camera_polygon_replay.json` and integrate Phases 8–8.5 into `docs/paper_draft.md`.

- Created `scripts/plot_phase8_figure.py` (Okabe-Ito palette matching `fig1–fig4`, 300 dpi) and generated `reports/figures/phase8/fig5_real_camera_polygon_replay.png` (`317.9 KiB`): Panel A (`KM ARI`, `full_raw` & `shape_only`), Panel B (`dy_world` bias vs. `||Δc||₂` p95 in meters), Panel C (still-observed Hungarian role flip rate %). Visually inspected via `read_file` with zero label overlap.
- Updated `docs/paper_draft.md` (status `Phases 0–8.6`) with Section `4.7`, both compact comparison tables, link to `fig5_real_camera_polygon_replay.png`, Period 2 `dy_world` (`+3.26 m`) vs. oriented `dy` (`-0.04 m`) insight, and uncoupled panning-anticipation caveat (`42.45%` replayed vs. `25.13%–38.69%` native).
- Updated `PROJECT_STATUS.md`. No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 9: transparent missing-position imputation baselines (`src/tactiq/imputation/`)

Objective: implement three non-destructive classical imputation baselines (`temporal_linear_interpolation`, `constant_velocity_extrapolation`, `role_template_fallback`) preserving `OBSERVED` coordinates and explicit `EstimateSource` masks, and evaluate recovery + uncertainty-monitor effects on full continuous 25 Hz Metrica `G3` EPTS (`rand_20`, `edge_18m`, contiguous 10 Hz SkillCorner `camera_polygon`).

- Created `src/tactiq/imputation/{__init__,baselines}.py`, `tests/test_imputation.py` (`3/3` passed), and `scripts/run_phase9_imputation_eval.py` → `reports/phase9_imputation_eval.json` (`244.4 s`). Note: `role_template_fallback` used oracle clean-reference eligibility mask to measure an upper bound without guessing bench players.
- Key verified findings:
  - `rand_20` (`20.00%`, ~0.05 s i.i.d. flickers): `linear_interp` & `const_vel` (`100%` filled) achieve `KM ARI 0.997–1.000`, `||Δc|| = 0.00 m`, `flip ≤ 0.01%`; `role_template` destroys `full_raw` (`KM ARI = -0.001`, `dM_min = 83.46`).
  - `edge_18m` (`32.64%`, long wide excursions): `linear_interp` fills `0.7%`; `const_vel` fills `10.1%` (`KM ARI 0.303→0.349`, `||Δc|| 5.46→4.97 m`, flips `37.91→35.03%`, `AUC_post = 0.815`); `role_template` fills `100%` (shape `KM ARI 0.287→0.424`) but drops `shape_only` `dM_min` `5.35→1.82` (hiding shift), blinds `AUC_post` (`0.500`), leaves `||Δc||=5.36 m`, and worsens flips (`51.49%`).
  - Contiguous `camera_polygon` (`36.82%`, 10 Hz SkillCorner panning): `const_vel` (`25.2%` filled) wins honestly across every metric (`KM ARI 0.254→0.357` `full_raw`, `0.199→0.315` `shape_only`, `||Δc|| 8.32→6.52 m`, `dy_world +2.67→+2.11 m`, flips `37.93→29.44%`, `AUC_post = 0.792/0.756`). `role_template` (`94.9%` filled) ruins `full_raw` (`KM ARI 0.193`, `dM_min=14.43`), suppresses `shape_only` `dM_min` (`5.30→2.44`), blinds `AUC_post` (`0.500`), and worsens flips (`55.66%`).
- Updated `PROJECT_STATUS.md`. No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 9.5: imputation comparison figure (`fig6`) & paper draft integration

Objective: generate a publication-ready 2×3 figure (`fig6`) from `reports/phase9_imputation_eval.json` and integrate Phase 9 into `docs/paper_draft.md`.

- Created `scripts/plot_phase9_figure.py` (Okabe-Ito palette matching `fig1–fig5`, 300 dpi) and generated `reports/figures/phase9/fig6_imputation_recovery_vs_provenance.png`. Visual inspection caught Panel C (`edge_18m`) legend clipping the `0.815` label — raised `ylim` to `(0.35, 1.06)` and switched legend to `loc="upper center", ncol=2`, then re-verified.
- Updated `docs/paper_draft.md` (status `Phases 0–9.5`) with Section `4.8` containing all 3 compact comparison tables (`rand_20`, `edge_18m`, contiguous `camera_polygon`), the `role_template` oracle-eligibility caveat, link to `fig6_imputation_recovery_vs_provenance.png`, and the core `DEC-008` provenance takeaway.
- Updated `PROJECT_STATUS.md`. No commits or pushes performed; deep learning remains deferred.

## 2026-12-22 — Phase 10: domain-label validation on native SkillCorner `phases_of_play.csv`

Objective: validate zero-shot transfer of frozen Metrica `G1+G2` `k=4` models against SkillCorner's domain tactical phase labels (`TIP`/`OTIP`), measure phase-specific native camera-exit missingness and shape/centroid bias, and confirm bounded `const_vel` (`max_gap_s=1.5 s`) recovery on native `10 Hz` broadcast gaps across all 3 MIT-licensed matches (`1996435`, `2015213`, `2017461`).

- Created `scripts/run_phase10_skillcorner_phases.py` → `reports/phase10_skillcorner_phases.json` (`65.2 s`; `17,134` finite 1 Hz `camera_present` team-frames; exact per-match pitch dims including `106×68 m` for `2015213`). Kept `detected_only`, `const_vel`, and provider `EXTRAPOLATED` upper-bound reference strictly separated.
- Schema verified: `44` columns, `0` overlapping half-open `[frame_start, frame_end)` intervals, 8 `TIP` + 8 `OTIP` labels (`15` active combined labels in pooled 1 Hz sample — note `defending_quick_break`/`quick_break` rare).
- Key findings:
  - Zero-shot `G1+G2` KM alignment: `TIP` vs `OTIP` purity `0.707 / 0.699`; `TIP` 8-class `NMI=0.247 / 0.253`, `ARI=0.188 / 0.186`; `OTIP` 8-class `NMI=0.181 / 0.211`, `ARI=0.139 / 0.167`; combined 15-label `NMI=0.245 / 0.259`.
  - Tactically non-random camera-exit missingness (`2.6×` spread): `TIP transition` (`44.7%`, `||Δc||=9.26 m`, `b_L=-15.34 m`), `OTIP high_block` (`41.0%`), `TIP quick_break` (`39.5%`, `b_L=-17.48 m`), and `OTIP defending_transition` (`35.4%`, `b_L=-17.52 m`) suffer far worse missingness and length shrinkage than `OTIP low_block` (`17.0%`, `3.51 m`) and `OTIP defending_set_play` (`17.9%`, `2.14 m`).
  - Native `const_vel` (`18.8%` filled): `full_raw` `KM ARI 0.388→0.474`, `shape_only 0.315→0.419`, `||Δc|| 5.66→4.86 m` (`p95 14.34→13.47 m`), `AUC_post 0.743→0.772 / 0.709→0.741`, `AUC_dM 0.684→0.704 / 0.663→0.681`.
- Updated `PROJECT_STATUS.md`. Caveat: `EXTRAPOLATED` reference is provider-estimated, not ground truth, and SkillCorner `phases_of_play` are Game Intelligence annotations. No commits or pushes performed.

## 2026-12-23 — Phase 10.5: tactical-phase missingness figure (`fig7`) & paper draft integration

Objective: generate a publication-ready two-panel figure (`fig7`) from `reports/phase10_skillcorner_phases.json` and integrate Phase 10 into `docs/paper_draft.md`.

- Created `scripts/plot_phase10_figure.py` (Okabe-Ito palette matching `fig1–fig6`, 300 dpi) and generated `reports/figures/phase10/fig7_phase_missingness_and_const_vel.png` (`451.0 KiB`): Panel A (all 16 `TIP`/`OTIP` phases sorted by native missingness %, annotated with `b_L`, highlighting `2.6×` spread) and Panel B (`B1` `full_raw` / `B2` `shape_only` `detected_only` vs `const_vel 1.5 s`). Visually inspected via `read_file` — zero overlap.
- Updated `docs/paper_draft.md` (status `Phases 0–10.5`) with Section `4.9` containing the schema summary, alignment table, 16-phase missingness/bias table, `detected_only` vs `const_vel` vs `EXTRAPOLATED` table, link to `fig7_phase_missingness_and_const_vel.png`, and explicit provider-estimate caveats.
- Updated `PROJECT_STATUS.md`. No commits or pushes performed; deep learning remains deferred.

## 2026-12-23 — Phase 11: Stage 1 robustness bundle (AR(1) jitter, model-init variance, `fig8`, paper draft consolidation)

Objective: complete Stage 1 benchmark by testing temporally correlated AR(1) position jitter (`ρ ∈ {0.0, 0.90, 0.98}`, `σ ∈ {0.5, 1.0} m`, 3 seeds) and 5-seed model-initialization variance (`G1+G2 → G3`), generating `fig8`, and consolidating `docs/paper_draft.md`.

- Created `scripts/run_phase11_robustness_bundle.py` → `reports/phase11_robustness_bundle.json` (`140.8 s`). Replaced 136k per-seed `savgol_filter` calls with exact vectorized 11-tap `savgol_coeffs` dot product over full continuous `25 Hz` AR(1) noise.
- Created `scripts/plot_phase11_figure.py` → `reports/figures/phase11/fig8_correlated_noise_and_init_var.png` (300 dpi, Okabe-Ito). Visual inspection caught legend overlapping `shape_only` lines in `A1` and crowded endpoint labels in `A2` — raised `A1` `ylim`, staggered `A2` endpoint labels, regenerated, and re-verified.
- Key findings:
  - AR(1) `ρ=0.98` cuts `σ=0.5 m` `full_raw` `MAE_S` nearly `10×` (`8.97 → 0.91 m/s`, `KM ARI -0.000 → 0.678`); `full_savgol` reaches `0.853` (`MAE_S=0.42 m/s`); `shape_only` is invariant (`0.945–0.947`). At `σ=1.0 m, ρ=0.98`, `full_raw` still collapses (`KM ARI=0.137`).
  - Model-init variance (`5` seeds): `KM ARI` `edge_22m < rand_30` holds `5/5` on both `full_raw` (`-0.050 ± 0.000`) and `shape_only` (`-0.064 ± 0.001`). `shape_only` GMM shows EM init variance (`clean sil SD=0.039`, `4/5` edge<rand); `full_raw` GMM confirms `edge_22m` nuance (`0/5` edge<rand).
- Consolidated `docs/paper_draft.md` (`Phases 0–11 Stage 1 Benchmark Complete`, Section `4.10`, Consolidated Findings Matrix, Related Work & `[TO REVIEW]` Gap Matrix, updated Limitations & Stage 2 Next Steps) and `PROJECT_STATUS.md`. No commits or pushes performed.

## 2026-12-23 — Phase 12: primary literature review, paper hygiene & Stage 1 release readiness

Objective: resolve the three `[TO REVIEW]` slots in `docs/paper_draft.md` with verified primary citations only, write `docs/literature_review.md`, verify all `fig1–fig8` / JSON links, add a Reproducibility Table, update `README.md`, and run full release checks without committing or pushing.

- Created `docs/literature_review.md` with 7 web-verified primary papers: Bialkowski et al. (2014, IEEE ICDM), Somers et al. (2024, CVPRW, `arXiv:2404.11335`), Claasen & de Villiers (2023/2024, `arXiv:2311.10361`, BHITK), Magera et al. (2024/2025, WACV 2025, `arXiv:2412.01721`, BroadTrack), Lee et al. (2018, NeurIPS, `arXiv:1807.03888`), Ovadia et al. (2019, NeurIPS, `arXiv:1906.02530`), and Choi et al. (2024, `arXiv:2408.10878`, MIDAS). Kept unverified topics (`conformal shift`, `TVCalib/PnLCalib/ProCC`, pitch-control bias, snippet-only `arXiv:2607.11548`) explicitly as `[PENDING EXTERNAL VERIFICATION]` with exact search queries.
- Updated `docs/paper_draft.md` (status `Phases 0–12`, resolved Section 6 + tightened novelty claim, added Section 9 Reproducibility Table with exact commands, seeds, runtimes, JSONs, and figures). Link check verified `18/18` referenced report/figure files exist and are non-empty.
- Updated `README.md` and `PROJECT_STATUS.md`. No commits or pushes performed; deep learning and broadcast CV remain deferred to Stage 2.

## 2026-12-23 — Phase 13: scale SkillCorner corpus (`n = 3 → 20`) & match-level 95% CIs

Objective: download and LFS SHA-256 verify the remaining 17 SkillCorner Open Data matches (`n = 20` total), run the native tactical-phase & camera-geometry pipeline with match-level 95% Student-*t* CIs (`df=19`), generate `fig9`, and update docs.

- Downloaded `17/17` remaining matches cleanly via `scripts/download_skillcorner.py` (`20/20` verified in gitignored `data/raw/skillcorner/`, `0` tracked in Git; `105×68`: `10`, `106×68`: `6`, `104×68`: `4`).
- Created `scripts/run_phase13_skillcorner_20m.py` → `reports/phase13_skillcorner_20m.json` (`107.0 s`, `118,794` finite `1 Hz` camera-present team-frames, `0` skipped).
- Created `scripts/plot_phase13_figure.py` → `reports/figures/phase13/fig9_skillcorner_20m_cis.png` (300 dpi, Okabe-Ito). Visually inspected; added crisp translucent white bboxes behind `B1/B2/B3` mean labels to avoid touching scatter dots, then re-verified.
- Key `n = 20` match-level CI findings:
  - Camera-cut trap `15.07 ± 0.98%`; trapezoid `top = 61.85 m`, `bot = 18.99 m`; near-side (`y<0`) minus far-side (`y≥0`) `+3.25 ± 0.85 pp` (`19/20` matches near>far; outlier `2013725`: `-1.2 pp`).
  - Phase missingness re-ranked cleanly at `n=20`: `OTIP high_block` `45.4 ± 2.9%` (#1) and `TIP transition` `39.9 ± 2.8%` (#2) vs `OTIP low_block` `16.4 ± 2.4%` and `OTIP defending_set_play` `13.6 ± 2.7%` (`3.34×` max/min; per-match `TIP transition / low_block` = `2.60 ± 0.32×`).
  - Note: caught a 1-line stdout summary print that labeled `phase_ci[0]` as `TIP transition` after `OTIP high_block` took #1 — fixed print label in script; saved JSON `phase_ci` entries were exact.
  - Zero-shot `TIP vs OTIP` purity `0.730 ± 0.011 / 0.726 ± 0.010`; `const_vel (1.5 s)` (`18.34 ± 0.64%` fill) improved **`20/20`** matches for both `KM ARI` (`+0.086 ± 0.005` / `+0.100 ± 0.006`) and `GMM ARI` (`+0.059 / +0.051`), reduced `||Δc||₂` `-0.83 ± 0.05 m`, and kept `AUC_post = 0.771 / 0.734`, `AUC_dM = 0.693 / 0.665`.
- Updated `docs/paper_draft.md` (Section `4.11`, Findings Matrix, Limitations, Section 9), `README.md`, and `PROJECT_STATUS.md`. No commits or pushes performed.

## 2026-12-23 — Phase 14: submission-ready paper polish & Stage 2 release prep

Objective: tighten `docs/paper_draft.md` into a cohesive submission-ready manuscript across all 23 matches / 3 schemas / 9 figures, reconcile `docs/literature_review.md`, `README.md`, and `PROJECT_STATUS.md`, and run final release hygiene checks ahead of the combined Phase 13 + 14 commit.

- Rewrote `docs/paper_draft.md` header (`Phases 0–14 — Stage 2 Release Ready`), Abstract (~200 words accurately distinguishing Phase 8.5 `+3.26 ± 0.10 m` `dy_world` replay drift vs Phase 13 `19/20` near > far `+3.25 ± 0.85 pp`), and Section 1 (Introduction + 4 bulleted contributions tied to verified outputs).
- Updated Section 2 to summarize all `20/20` SkillCorner matches (`104/105/106 × 68 m`, `118,794` rows, MIT License) alongside the Metrica table.
- Streamlined Section 4 narrative order (`4.1` controlled Metrica `fig1–fig3` → `4.2` Hungarian roles `fig4` → `4.3` 5-seed CIs → `4.4` real camera-polygon replay `fig5` → `4.5` imputation vs. provenance `fig6` → `4.6` native phases & 20-match CIs `fig7`, `fig9` → `4.7` AR(1) noise & init variance `fig8`), preserving every verified table and number verbatim.
- Cleaned stale text in Sections 6–9 (`3.34×` / `2.60 ± 0.32×`, `[PENDING EXTERNAL VERIFICATION]`, concise **Conclusion & Future Work** targeting `> 1.5 s` temporal modeling headroom + Stage 3 broadcast CV, and Section 9 header `Phases 3–13`).
- Updated `docs/literature_review.md` (`Post-Stage 2`, `23` matches, `3.34×` / `2.60 ± 0.32×`, `20/20` `const_vel`; all `7` verified citations intact), `README.md`, and `PROJECT_STATUS.md` (`Ready for Stage 2 Commit`). No commits, pushes, deep learning, or raw data mutations performed.

## 2026-12-23 — Phase 15: targeted `> 1.5 s` masked temporal model & provenance audit

Objective: test whether a lightweight, reproducible masked temporal model recovers tactical fidelity on multi-second (`1.5 < h ≤ 15.0 s`) camera exits where bounded `const_vel (1.5 s)` stops extrapolating, while strictly preserving `DEC-008` `EstimateSource` provenance and uncertainty monitoring.

- Environment check: `torch` not installed in `.venv` (`numpy 2.5.5`, `scipy 1.18.1`, `sklearn 1.10.0`, `pandas 3.1.2`, `matplotlib 3.11.2`) — implemented a clean, zero-dependency pure NumPy heteroscedastic tanh MLP (`30-D → 64 → 64 → 4`, Adam + cosine LR + early stopping + lateral reflection aug + val variance calibration).
- Created `src/tactiq/imputation/temporal_model.py` (exported from `src/tactiq/imputation/__init__.py`) and `tests/test_temporal_model.py` (analytical gradient finite-diff check, deterministic training, non-mutation of `OBSERVED`, `EXTRAPOLATED` vs `MODEL_ESTIMATED` separation, `CONFIRMED_INACTIVE` guard — caught and fixed a `base_result` leak onto inactive slots during testing).
- Created `scripts/run_phase15_temporal_eval.py` → `reports/phase15_temporal_eval.json` (`183.6 s`, deterministic `14/3/3` SkillCorner match split, `X_train=(70000, 30)`, `X_val=(12000, 30)`, trained in `5.8 s`, best epoch `41/45`, `val_nll=3.460`, `cal_scale=1.033`). Also removed an unused `sigma_mean_parts` line that triggered a harmless `invalid value in divide` warning.
- Created `scripts/plot_phase15_figure.py` → `reports/figures/phase15/fig10_temporal_model_vs_const_vel.png` (`496.7 KiB`, 300 dpi, 4-panel Okabe-Ito). Visual inspection caught Panel C legend overlapping the summary box — moved box to `y=0.56`, raised `ylim=24.5`, adjusted `top=0.865`, regenerated, and re-verified zero overlap.
- Key verified findings:
  - Held-out `OBSERVED`-only test (`n=12,000`): RMSE `6.73 m` (`MAE=5.10 m`) vs zero-anchor `15.87 m`; Pearson `r=0.607`, Spearman `ρ=0.673`; `cov68: 0.699 → 0.720`, `cov90: 0.881 → 0.894`.
  - Zero-shot `10 Hz → 25 Hz` Metrica G3 optical GT: `edge_18m` RMSE `7.25 m` (`r=0.574`), `camera_polygon` RMSE `8.14 m` (`r=0.637`).
  - `> 1.5 s` frames (`unimputed → const_vel → const_vel+MLP`): SC 3-test `KM ARI` `0.313 → 0.371 → 0.661` (`shape 0.262 → 0.339 → 0.709`), flips `40.1 → 36.3 → 11.3%`; G3 `camera_polygon` `KM ARI` `0.142 → 0.199 → 0.444` (`shape 0.091 → 0.160 → 0.492`), flips `50.4 → 43.4 → 15.0%`, `dy_world` `+3.68 → +3.05 → +0.76 m`; G3 `edge_18m` `KM ARI` `0.249 → 0.293 → 0.388`, flips `42.4 → 39.7 → 21.8%`.
  - Provenance monitoring: naive `AUC_post` drops as `79.2–88.0%` of cells are filled, while calibrated `AUC_σ` (`miss + σ/10`) restores/exceeds `const_vel` on `gt_1p5s_frames` (SC `0.680 / 0.714`, G3 `camera_polygon` `0.689 / 0.671`).
- Updated `PROJECT_STATUS.md`. No commits, pushes, broadcast CV, or raw data mutations performed.

## 2026-12-23 — Phase 15.5: linear damped-velocity + `Δc_{0,t}` ablation & paper draft integration

Objective: isolate how much of Phase 15's `> 1.5 s` recovery comes from collective team translation (`Δc_{0,t}`) vs. learned MLP nonlinearity, and integrate Section `4.8` (`fig10`) into `docs/paper_draft.md`.

- Created `scripts/run_phase15_5_linear_ablation.py` → `reports/phase15_5_linear_ablation.json` (`170.3 s`, exact Phase 15 `14/3/3` split & Metrica G3 alignment verified `< 1e-9`).
- Key RMSE decomposition (`OBSERVED`-only `n=12,000`, `1.5–15.0 s`): `zero_anchor 15.87 m`, `damped_vel_only 14.37 m` (`16.3%`), `delta_c_only 8.22 m` (`83.8%`), `linear_damped + Δc_{0,t} 9.41 m` (`70.7%` — worse than `delta_c_only` due to double-counting collective team motion), `const_vel + MLP 6.73 m`.
- Downstream `gt_1p5s_frames`: `linear_damped + Δc_{0,t}` captures `67.6%` (SC `KM ARI`), `91.8%` (G3 `camera_polygon`, `dy_world=+0.55 m`), and `41.1%` (G3 `edge_18m`) of the `const_vel → MLP` jump, while MLP clearly leads on RMSE (`6.73` vs `9.41 m`), `GMM ARI` (`+0.051` to `+0.116`), heteroscedastic uncertainty correlation (`ρ=0.673` vs `0.457`), and `AUC_σ` (`+0.046` to `+0.102`).
- Updated `docs/paper_draft.md` (status `Phases 0–15.5`, Section `4.8`, `fig10` link, Section `9` `Phases 3–15.5`) and `PROJECT_STATUS.md`. No commits, pushes, broadcast CV, or raw data mutations performed.

## 2026-12-23 — Phase 16A: single-clip broadcast CV environment audit & pipeline contract

Objective: audit local CV dependencies, define a zero-bloat read-only `BroadcastCVExtras` adapter contract matching `SkillCornerExtras` (`DEC-008`), and add synthetic unit tests plus a CLI audit tool ready for the first 30–60 s broadcast clip.

- Environment audit (`macOS-26.7.3-arm64`, Python `3.12.16`): `PIL 13.0.0` installed; `cv2`, `ultralytics`, `supervision`, `torch`, `torchvision`, `onnxruntime`, `timm`, and `ffmpeg` are not installed. Zero local video clips (`.mp4`/`.mov`/etc.) or CV weights found under `data/` or `reports/`.
- Created `src/tactiq/loading/broadcast_cv.py` (exported in `src/tactiq/loading/__init__.py`) with `BroadcastCVExtras` (15 read-only frozen arrays), `HomographyQualityFlag`, `project_pixel_points`, `compute_camera_polygon`, `load_broadcast_cv_clip`, and `summarize_cv_clip_audit`. Enforces strict `OBSERVED` vs `MODEL_ESTIMATED`/`EXTRAPOLATED` separation, masks invalid homographies out of `TrackingData`, keeps `ParticipationStatus.UNKNOWN`, and preserves unclipped OOB projections.
- Created `scripts/audit_broadcast_cv_clip.py` and `tests/test_broadcast_cv.py`. Updated `PROJECT_STATUS.md`. No commits, pushes, package installs, or raw data mutations performed.

## 2026-12-23 — Phase 16B: first real broadcast clip CV pipeline & end-to-end audit

Objective: run lightweight Apple Silicon MPS detection, tracking, jersey team clustering, and homography propagation on `data/raw/video/sample_clip.mp4` (`1920×1080`, `25.00 fps`, `750` frames, `30.00 s`), export to `data/derived/cv_clips/sample_clip.json`, and audit via `scripts/audit_broadcast_cv_clip.py`.

- Environment verified: `cv2 5.1.0`, `ultralytics 8.4.254` (auto-installed `lap 0.5.14` for built-in ByteTrack), `supervision 0.34.2` (`ByteTrack` removed from `sv` top-level in `0.34.2`), `torch 2.16.0` (`mps=True`), `yolo11n.pt` (`5.4 MB`, gitignored). `git ls-files data/raw/video/` is empty.
- Created `scripts/run_phase16b_cv_pipeline.py` (`53.4 s` on MPS) → `data/derived/cv_clips/sample_clip.json` (`2,761.0 KiB`) + visually verified `reports/figures/phase16/fig11_phase16b_cv_overlay_check.png`.
  - Automated frame-0 homography `H_0` (`105×68 m` assumed): center-circle RMSE `0.365 m` (`2,030` inliers).
  - Frame-to-frame pitch-plane PyrLK homography (`player boxes masked`, `FB < 1.5 px`): `750/750` valid, frame-to-frame median `0.164 px` (`0.0071 m`), `p95 = 0.336 px` (`0.0141 m`). Visual overlay confirms tight alignment through `t=0, 10, 20, 30 s` (note residual is frame-to-frame, not cumulative absolute drift).
  - Caught & fixed jersey label swap during inspection (`argmax L` swapped white vs. neon lime because neon lime has higher `L=229.9` than white `L=207.8`; switched to `argmin` HSV saturation `S`, yielding `team_white 10.25/fr`, `team_lime 10.76/fr`, `unknown/ref/GK 2.45/fr`).
- Audited via `scripts/audit_broadcast_cv_clip.py` → `reports/phase16b_cv_audit.json`: `OBSERVED = 17,588` (all `EstimateSource.NONE`), `MODEL_ESTIMATED = 0`, `EXTRAPOLATED = 0`, `ParticipationStatus.UNKNOWN`, `ball_observed_pct = 4.4%` (`33/750`), `n_track_slots = 101`, `TEAM_UNRESOLVED = 748/750`, `BALL_UNRESOLVED = 717/750`.
- Updated `PROJECT_STATUS.md`. No commits, pushes, or raw data mutations performed.

## 2026-12-23 — Phase 16C: end-to-end broadcast CV analytics & uncertainty propagation

Objective: feed `data/derived/cv_clips/sample_clip.json` (`30.0 s`, `750` frames) through TactIQ's spatial metrics, kinematics, zero-shot Metrica `G1+G2` `k=4` baseline, imputation provenance audit, and `BroadcastCVExtras` uncertainty propagation.

- Created `scripts/run_phase16c_cv_downstream.py` → `reports/phase16c_cv_downstream.json` (`57.3 s`) and `scripts/plot_phase16c_figure.py` → `reports/figures/phase16/fig12_phase16c_cv_end_to_end.png` (`300 dpi`, Okabe-Ito). Visually inspected Panel C and moved the PyrLK summary box to `(0.37, 0.84)` + `ax2 ylim=6.7` to clear the `t=10 s` `team_white` `dM_min` spike.
- Spatial metrics (`750/750` valid at `25 Hz`): `team_white` (`W_trim=45.5 m`, `L_trim=33.6 m`, `spread=18.1 m`, `hull=1,255 m²`), `team_lime` (`W_trim=33.4 m`, `L_trim=27.2 m`, `spread=13.6 m`, `hull=770 m²`). Attacking directions (`team_white=+x`, `team_lime=-x`) applied only on an in-memory view marked `inferred_gk`.
- Zero-shot Metrica `G1+G2` `k=4`: `full_raw` `58/60` valid (`KM={0:14, 1:10, 2:15, 3:19}`, `dM_min med=3.21`, `p95=4.60`, `H=0.418`); `shape_only` `60/60` valid (`KM={0:7, 1:18, 2:22, 3:13}`, `dM_min med=3.12`, `p95=3.92`, `H=0.283`).
- Imputation & fragmentation audit: raw un-stitched `101` slots have `0` internal `>1.5 s` gaps and `62` trailing dead ends (unguarded `const_vel` puts `1,958/2,333` fills on dead IDs; `MLP` puts `15,579/15,579`). Controlled `4.0 s` mask on `trk_16` (`12–16 s`, zero CV training data): `const_vel` `RMSE=1.32 m` (`37 fr`), `MLP` `RMSE=4.58 m` vs zero-anchor `5.80 m` (`63 fr`, `σ_cal=1.74 m`).
- Updated `PROJECT_STATUS.md`. No commits, pushes, or raw data mutations performed.

## 2026-12-23 — Phase 16D: Re-ID tracklet stitching, dead-ID guard & 2×2 tiled ball detection

Objective: resolve the two real-CV blockers from Phase 16C on `sample_clip.mp4` (`750` frames, `30.0 s`) without overwriting `sample_clip.json` or any Phase 2–16C outputs.

- Created `src/tactiq/loading/cv_postprocess.py` (exported in `src/tactiq/loading/__init__.py`) with `stitch_tracklets` (Hungarian non-overlapping matching, team compatibility, kinematic gate, CIELAB/HSV appearance gate) and `filter_imputation_to_internal_gaps` (strict dead-ID boundary guard). Extended `tests/test_broadcast_cv.py` with stitcher + guard unit tests.
- Created `scripts/run_phase16d_cv_fixes.py` (`86.8 s` on MPS) → `data/derived/cv_clips/sample_clip_v2.json`, `reports/phase16d_cv_audit.json`, `reports/phase16d_cv_downstream.json`, and `scripts/plot_phase16d_figure.py` → `reports/figures/phase16/fig13_phase16d_before_after.png` (`300 dpi`, Okabe-Ito, visually inspected).
- Verified before-vs-after: slots `101 → 55` (`46` merges, `0` overlaps; `white 48→27`, `lime 35→18`, `unknown 18→10`), trailing dead-ID fills `CV 1,958 → 0` (internal `375 → 900`) and `MLP 15,579 → 0` (internal `0 → 314`), ball `OBSERVED` `33 (4.4%) → 487 (64.9%)` (`207` static FPs dropped, `med 7.49 m/s`, `max 35.19 m/s`) + `234` sidecar `INTERPOLATED ≤ 1.0 s` bridges (`BALL_UNRESOLVED 717 → 263/750`), zero-shot Metrica `G1+G2` `dM_min med` identical (`3.21 full / 3.12 shape`).
- Updated `PROJECT_STATUS.md`. No commits, pushes, or raw data mutations performed.

## 2026-12-23 — Stage 3b paper draft integration: Section 4.9 (`Phases 16A–16D`)

Objective: integrate the complete Phase 16A–16D broadcast CV pipeline, provenance audit, ByteTrack dead-ID findings, and Re-ID/ball fixes into `docs/paper_draft.md` (`fig11–fig13`) without altering any Phase 2–16D outputs.

- Updated `docs/paper_draft.md` header (`Phases 0–16D`, `13` verified figures `fig1–fig13`), added **Section `4.9`** covering Phases `16A` (`BroadcastCVExtras`, `HomographyQualityFlag`), `16B` (`sample_clip.mp4`, `H₀=0.365 m`, PyrLK `0.71 cm` frame-to-frame, HSV `S` clustering, `fig11`), `16C` (`team_white`/`team_lime` metrics, zero-shot `dM_min=3.21/3.12`, unguarded dead-ID fills `83.9%` / `100%`, `trk_16` `4.0 s` mask, `fig12`), and `16D` (full before-vs-after table, `fig13`), plus explicit real-CV caveats.
- Extended **Section `9` Reproducibility Table** to `Phases 3–16D` (`16A–16D` rows with commands, runtimes, JSONs, and `fig11–fig13`).
- Updated `PROJECT_STATUS.md`. No commits, pushes, or raw data mutations performed.

## 2026-12-23 — Phase 16E: synthetic camera-cut, replay rejection & re-anchoring stress test

Objective: validate `detect_shot_boundaries`, tactical-view rejection, per-shot homography re-anchoring, cut-bounded Hungarian stitching, dead-ID guard, and 2×2 tiled ball detection on a clearly labeled **synthetic** cut/replay stress test built from `sample_clip.mp4` (since real `data/raw/video/sample_clip_2.mp4` is not present; `sample_clip.mp4`, `sample_clip.json`, and `sample_clip_v2.json` left untouched).

- Added pure-NumPy `detect_shot_boundaries` (`ShotBoundaryResult`) and optional `shot_ids` cut-gating inside `stitch_tracklets` in `src/tactiq/loading/cv_postprocess.py` (exported in `src/tactiq/loading/__init__.py`), plus `test_shot_boundary_detection_and_cut_aware_stitching` in `tests/test_broadcast_cv.py`.
- Created `scripts/build_phase16e_synthetic_clip.py` → gitignored `data/derived/cv_clips/sample_clip_2_synthetic.mp4` (`37.13 MiB`, `600` frames, `24.0 s`) + `data/derived/cv_clips/sample_clip_2_synthetic_gt.json`: `3` tactical segments (`0–149`, `225–374`, `450–599`; `450` fr) and `2` synthetic non-tactical segments (`150–224` 4× warm-graded close-up + banner; `375–449` dark blurred replay block; `150` fr), ground-truth cuts `[150, 225, 375, 450]`.
- Extended `scripts/run_phase16e_stress_test.py` with optional `--gt-json` evaluation and explicit cross-cut slot auditing; executed (`77.13 s` on MPS) → `data/derived/cv_clips/sample_clip_2.json`, `reports/phase16e_cv_audit.json`, `reports/phase16e_cv_downstream.json`:
  - Cut detection (exact & `±2` fr): `[150, 225, 375, 450]` vs. GT `[150, 225, 375, 450]` (`P/R/F1 = 1.00 / 1.00 / 1.00`); tactical classification `Acc = 1.000` (`TP=450, TN=150, FP=0, FN=0`).
  - Cut-bounded stitching: `146 → 131` slots (`15` merges, `0` overlaps), `0` slots spanning detected cuts, `0` slots spanning GT cuts. Dead-ID guard reverted `2,994` trailing `const_vel` fills and kept `362` internal fills.
  - Per-shot homography: re-anchored at `[0, 279, 532]`; generic Hough `_auto_anchor_homography` honestly left `54` (`225–278`) and `82` (`450–531`) tactical frames flagged `NO_HOMOGRAPHY` (`286/600` total; `314/600 = 52.3%` valid, PyrLK `reproj_error_m med = 0.0202 m`, `p95 = 0.0383 m`, `px med = 0.210`).
  - Ball `OBSERVED = 39.5%` (`237/600`; `BALL_UNRESOLVED = 363`), `TEAM_UNRESOLVED = 449`. `zeroshot_shape_only = {}` because `def_line_back4_mean` requires inferred attack direction (kept unknown under DEC-008 on short clips).
- Updated and ran `scripts/plot_phase16e_figure.py` → `reports/figures/phase16/fig14_phase16e_cut_stress_test.png` (`368.0 KiB`, `300 dpi`); visually inspected and moved titles left / legends right with gray awaiting-`H₀` bands so zero labels overlap.
- Caveat: synthetic spliced cuts from a single clip test abrupt histogram/luma cuts and replay rejection cleanly, but do not substitute for a real multi-camera broadcast match (gradual dissolves, crowd shots, varied lighting, or learned keypoint `H₀`). No commits, pushes, or raw data mutations performed.

## 2026-12-23 — Stage 3c paper draft wrap-up: Phase 16E (`Section 4.9` & `Section 9`)

Objective: wrap up Stage 3 (`Phases 16A–16E`) in `docs/paper_draft.md` without modifying any Phase 2–16E JSON/PNG outputs or `data/raw/`.

- Updated `docs/paper_draft.md` header (`Phases 0–16E`, `14` verified 300-dpi figures `fig1–fig14`), added Phase 16E synthetic cut/replay stress-test subsection and `fig14` link to Section `4.9` (with exact metrics and scope caveats: single-clip synthetic splice, `zeroshot_shape_only = {}`), and added the Phase 16E row to Section `9` (`Phases 3–16E`).
- Updated `PROJECT_STATUS.md`. No commits, pushes, or raw data mutations performed.
