# Project status

Last updated 2026-12-22. Phase 8.6 complete (`fig5_real_camera_polygon_replay.png` + `docs/paper_draft.md` Section `4.7` integration).

## Completed (Phase 8.6)

- Created `scripts/plot_phase8_figure.py` (Okabe-Ito palette matching `fig1–fig4`, 300 dpi) and generated `reports/figures/phase8/fig5_real_camera_polygon_replay.png` (`317.9 KiB`) comparing `camera_polygon` vs. `edge_matched` vs. `random_matched` across `KM ARI`, `dy_world` vs. `||Δc||₂` p95, and Hungarian role flip rate (with ±1 SD error bars). Visually inspected via `read_file` — crisp labels, zero overlap.
- Updated `docs/paper_draft.md` (status `Phases 0–8.6`, new **Section `4.7`**) covering the Phase 8 SkillCorner audit, `SkillCornerExtras` adapter, `102,919` real polygon replay tables, `fig5` link, Period 2 `dy_world` vs. oriented `dy` insight, and uncoupled panning-anticipation caveat (`42.45%` replayed vs. `25.1–38.7%` native).

## Completed (Phase 8.5)

- Implemented `src/tactiq/loading/skillcorner.py` (exported in `src/tactiq/loading/__init__.py`) returning read-only `(TrackingData, SkillCornerExtras)` with SHA-256 manifest verification, exact per-match `metric_center` dimensions (`106×68 m` for `2015213`), strict `mode="detected_only"` masking (`is_detected=False` → `NaN`/`MISSING`; extrapolated coords isolated in `SkillCornerExtras` as `EstimateSource.EXTRAPOLATED`), authoritative `playing_time` → `CONFIRMED_ACTIVE`/`CONFIRMED_INACTIVE`, `camera_polygon [T, 4, 2]`, `camera_present [T]`, and `ball_z`.
- Added `tests/test_skillcorner.py` (synthetic contract tests + real `1996435` integration test).
- Created `scripts/run_phase8_camera_polygon_replay.py` and saved `reports/phase8_camera_polygon_replay.json` (`65.8 s`, `102,919` real SkillCorner broadcast polygons replayed ball-`x`-anchored across 5 seeds `[42..46]` vs. matched-rate symmetric `edge` `|y|>14.902 m` and matched `random` dropout on `G1+G2 → unseen G3 EPTS`).
- **Key verified findings (`drop = 42.45%`, near `y<0`: `52.02%` vs far `y≥0`: `32.92%`):**
  - **Real trapezoid ≈ worst-case edge dropout on KM ARI:** `full_raw` `0.226 ± 0.006` (vs `edge 0.209`, `rand 0.380 ± 0.003`); `shape_only` `0.173 ± 0.006` (vs `edge 0.183`, `rand 0.370 ± 0.004`).
  - **Massive near-side world-`y` centroid drift:** oriented `dy_b = -0.04 m` hides the effect across Period 2's 180° flip, while unrotated **`dy_world = +3.26 ± 0.10 m`** (`dx_b = +0.85 ± 0.04 m`), **`||Δc||₂ = 9.00 ± 0.09 m` (`p95 = 20.80 ± 0.17 m`!!)** — `1.87×` matched random (`4.82 m`, `p95 = 11.04 m`) and `1.39×` symmetric edge (`6.46 m`, `p95 = 14.01 m`).
  - **Hungarian role flips:** `40.91 ± 0.51%` vs `rand 32.64 ± 0.45%` and `edge 44.43%`.
  - **Detector asymmetry generalizes (`H6`):** `AUROC(H)` drops to `0.569` (`full_raw`) / **`0.477`** (`shape_only`, `dH = -0.138`), while `dM_min` (`0.698 / 0.667`) and `missing_count` (`0.748 / 0.710`) retain strong signal.
  - *Caveat:* random cross-match trapezoid replay yields higher dropout (`42.45%`) than SkillCorner's native camera-present rate (`25.1–38.7%`) because cross-match pairing lacks operator framing anticipation.

## Completed (Phase 8)

- Verified `SkillCorner/opendata` (commit `4340d274572876239c154c90bc507a9b3250a656`): **MIT License**, **20 A-League 2024/2025 matches** (README says 10), 10 Hz `tracking_extrapolated.jsonl` stored via Git LFS.
- Created `scripts/download_skillcorner.py` (refuses raw LFS pointers, verifies exact LFS SHA-256 & byte size) and fetched 3 representative matches into gitignored `data/raw/skillcorner/`: `1996435` (`84.53 MiB`), `2015213` (`97.30 MiB`), and `2017461` (`85.40 MiB`) plus `match.json`, `phases_of_play.csv`, and `dynamic_events.csv`.
- Created `scripts/audit_skillcorner.py`, saved `reports/data_audit/skillcorner_audit.json`, and wrote [`reports/data_audit/skillcorner_audit.md`](reports/data_audit/skillcorner_audit.md) with proposed minimal `load_skillcorner_match` contract.
- **Key verified findings:**
  - `2015213` pitch is **`106.0 × 68.0 m`** (not `105 × 68 m`); all 3 matches match TactIQ's `metric_center` (`origin="center"`, `+x` right, `+y` up — verified via GK flips & `y_top_left > y_bottom_left` on `100%` of cam-present frames).
  - Clean provenance flags: `is_detected ∈ {True, False}` on every player (`0` null coords); `playing_time` covers all active players (`0` outside-span obs); `12.1%–18.3%` of populated frames are camera-cut/replay frames (`cam_poly=None`, `98.85%–99.97%` extrapolated).
  - **Real broadcast partial observability (`cam_poly` present):** **`25.13%–38.69%`** player-frames extrapolated; **`74.1%–93.7%`** of team-frames have `< 10` detected outfield players (mean `6.52–8.00`). Perspective trapezoid (`top = 63.6–70.6 m` vs `bottom = 14.2–23.5 m`) creates a consistent near-side (`y<0`) vs far-side (`y≥0`) asymmetry (`+1.75` to `+2.95 pp`).
  - Ball in-period: `18.96%–30.88%` missing `(x, y)` and `14.59%–19.89%` extrapolated (`54.53%–61.14%` directly detected).

## Completed (Phase 7)

- Created `scripts/run_phase7_multiseed_ci.py` and saved `reports/phase7_multiseed_ci.json` (`88.3 s`). Seed `42` reproduced Phases 4.5, 5, and 6 verbatim (`max |diff| = 0.00e+00`).
- Evaluated `seeds = [42, 43, 44, 45, 46]` (`mean`, `std`, 95% Student-*t* CI `df=4`, `t=2.7764`) on stochastic conditions (`rand_10/20/30`, `noise_0.5/1.0/2.0m`) against deterministic `edge_26m/22m/18m` for `full_raw`, `shape_only`, and Hungarian role stability.
- **Headline gap checks (`edge_22m` vs `rand_30` 95% CI):**
  - `KM ARI`: `full_raw` `0.429` vs `0.488 ± 0.006` (`-10.1 SD`), `shape_only` `0.416` vs `0.491 ± 0.006` (`-13.2 SD`) — holds strongly.
  - `shape_only GMM ARI`: `0.171` vs `0.261 ± 0.005` (`-17.1 SD`) — holds strongly. *(Nuance: `full_raw GMM ARI` `edge_22m=0.238` vs `rand_30=0.226 ± 0.007`, `+1.9 SD`; `edge_18m` collapses to `0.061`.)*
  - Role flips: `28.18%` vs `25.17 ± 0.20%` (`+15.3 SD`); `||Δc||₂` mean `3.89` vs `3.55 ± 0.02 m` (`+15.3 SD`), p95 `10.32` vs `8.18 ± 0.08 m` (`+25.3 SD`).
- Updated `docs/paper_draft.md` (status `Phases 0–7`, Section `4.6`, updated limitations noting CIs reflect masking-seed variance rather than match-sampling variance).

## Completed (Phase 6.5)

- Created `scripts/plot_phase6_figure.py` reading `reports/phase6_role_bias_results.json` and generated publication-ready 300-dpi figure `reports/figures/phase6/fig4_centroid_bias_and_role_flips.png` (two-panel Okabe-Ito comparison of random vs. touchline dropout: mean & p95 `||Δc||₂` centroid shift and still-observed Hungarian role flip rate %). Visually inspected via `read_file`.
- Updated `docs/paper_draft.md` (status `Phases 0–6.5`) with Section `4.5`: full 7-row `G1+G2 → unseen G3 EPTS` table, reference to `fig4_centroid_bias_and_role_flips.png`, symmetric signed `dy` cancellation vs. `|dy|`/`||Δc||₂` p95 distortion note, and backward `dx` bias (`-0.31` to `-0.46 m`) note.

## Completed (Phase 6)

- `src/tactiq/roles/matching.py` — `fit_role_template` (K-Means init + alternating Hungarian refinement strictly on training complete `ACTIVE_ESTIMATED` frames; converged in `14` iters to `0.0000 m` shift on `13,324` `G1+G2` frames) and `assign_roles` (rectangular `k × R` assignment leaving missing roles explicitly `-1`/`NaN`, preserving original slot traceability, reusing exact `raw_team_obs > 11` overlap deduplication).
- `src/tactiq/roles/centroid_bias.py` — `evaluate_centroid_and_role_stability` quantifying `dx`/`dy` bias, `|dx|`/`|dy|` MAE, `||dc||_2` mean/median/p95, and still-observed role flip rate %.
- `tests/test_roles.py` (permutation invariance, rectangular assignment, overlap dedup, zero-degradation identity, asymmetric centroid shift) + `scripts/run_phase6_roles.py` → `reports/phase6_role_bias_results.json` (`5.0 s`).
- **Key findings (`G1+G2` template → unseen `G3` EPTS, `seed=42`):**
  - `rand_0`: exact `0.00 m` bias/shift, `0.00%` flip rate (`0 / 78,080`).
  - Edge dropout causes ~`1.5×` larger centroid shifts than matched random dropout and shifts `dx` slightly backward (`-0.31` to `-0.46 m`), while symmetric left/right cancels signed `dy` (`-0.06` to `+0.03 m`) even as `|dy|` hits `2.14–4.99 m`.
  - Role flips explode under edge truncation: `edge_26m` (`12.8%`: `18.75%` flips, `||dc||=2.35 m`, `p95=7.20 m`) ≈ `rand_20` (`20.0%`: `18.83%`); `edge_22m` (`22.0%`: `28.18%`, `||dc||=3.89 m`) > `rand_30` (`30.1%`: `25.30%`); `edge_18m` (`32.8%`: **`37.93%` flips**, `||dc||=5.46 m`, `p95=12.49 m`).

## Completed (Phase 5.5)

- Created `scripts/run_phase5_5_temporal_and_composite.py` and saved `reports/phase5_5_results.json` (`80.7 s`). Updated `docs/paper_draft.md`.
- **Temporal smoothing (`G1+G2` Markov `T` → `G3`, breaks across team/period/`>2 s`):**
  - Cuts clean flicker ~50% (`full_raw`: `5.69 → 2.77/min` `maj_11`, `3.15/min` `viterbi`; `shape_only`: `7.26 → 3.35/min` `maj_11`, `3.45/min` `viterbi`).
  - Improves `rand_20` stability (`full_raw` GMM ARI `0.397 → 0.584` `maj_11`; `shape_only` `0.388 → 0.519` `maj_11`), but **does not fix systematic `edge_18m` bias** (`0.061 → 0.052–0.058` `full_raw`; `0.139 → 0.147–0.156` `shape_only`).
- **Composite uncertainty (fit strictly on self-degraded `G1+G2`, `seed=101/102`, eval unseen `G3`, `seed=42`):**
  - `full_raw` `comp_rank_avg` beats every individual signal on dropout (`rand_20`: `0.801` vs best `0.736`; `edge_18m`: `0.825` vs best `0.802`); `logreg` was skewed by noise-collapse training rows (`coef = [-0.053, 0.824, 0.047]`).
  - `shape_only` `comp_logreg` (`coef = [0.842, -0.153, 1.904]`) delivers strong all-regime balance (`rand_20`: `0.751`, `edge_18m`: `0.790`, `noise_0.5m`: `0.896`, `noise_2.0m`: `0.789`).

## Completed (Phase 5)

- Created `scripts/run_phase5_ood_auroc.py`, saved results to `reports/phase5_ood_auroc.json` (`158.6 s`), and drafted `docs/paper_draft.md` grounded strictly in verified repo results (primary-literature review marked open).
- **Key AUROC findings (`G1+G2 k=4 → degraded G3 EPTS`, `seed=42`, target `pred_deg != pred_ref`):**
  - Under structured edge dropout (`edge_18m`, `61.9–68.1%` err): `AUROC(H)` fails (`0.502` `full_raw`, `0.500` `full_savgol`, **`0.364`** inverted on `shape_only`), while `dM_min` (`0.762 / 0.770 / 0.762`) and trivial `missing_count` (`0.802 / 0.812 / 0.801`) excel.
  - Under random dropout (`rand_20`, `28.8–29.9%` err): `missing_count` (`0.690–0.736`) beats both `H` (`0.592–0.676`) and `dM_min` (`0.615–0.675`).
  - Under on-manifold noise (`shape_only` `noise_0.5/1.0/2.0m`, `4.1–16.9%` err): `H` excels (`0.902 / 0.874 / 0.791`) while `dM_min` is near chance (`0.476–0.504`).
  - Under catastrophic off-manifold collapse (`full_raw` noise, `86.5–86.6%` err): all frame-level ranking signals fail (`≤0.503`) even though dataset-level `dM_min` spikes `+5.53` to `+37.42`.

## Completed (Phase 4.5)

- Created `scripts/run_phase4_3match_eval.py` (saved results: `reports/phase4_3match_results.json`, `253.9 s`) and `scripts/plot_phase4_figures.py`.
- Generated and visually verified 3 publication-ready 300-dpi figures under `reports/figures/phase4/`:
  - `fig1_dropout_asymmetry.png` — Random vs Edge dropout (`KM ARI` & `width_trimmed` bias, `G1+G2→G3`).
  - `fig2_entropy_vs_mahalanobis.png` — GMM entropy change `dH` vs min-Mahalanobis change `ddM` across `rand_20`, `edge_18m`, and `noise_0.5/1.0/2.0m`.
  - `fig3_lomo_stability.png` — 3-split LOMO train vs test silhouette scores (K-Means & GMM, `k=4`).
- **Key verified findings (`21,090` 1 Hz active rows: `G1=6,718`, `G2=6,587`, `G3=7,785`):**
  - **LOMO stability:** `full_raw` & `full_savgol` KM silhouette holds steady within `±0.011` across all 3 splits (`0.224→0.213`, `0.222→0.233`, `0.219→0.219`); `shape_only` KM sil stays steady (`0.234→0.235`, `0.226→0.205`, `0.232→0.213`).
  - **`H4` generalizes to unseen EPTS `G3`:** `edge_26m` (`12.8%`: KM `0.533`, bias `-6.54 m`) is far worse than `rand_10` (`10.0%`: `0.775`, `-1.15 m`); `edge_22m` (`22.0%`: `0.429`, `-10.88 m`) is even worse than `rand_30` (`30.1%`: `0.479`, `-4.01 m`).
  - **`H6` & Mahalanobis OOD generalize to unseen EPTS `G3`:** on `edge_18m`, GMM entropy *drops* (`-0.103` `full_raw`/`full_savgol`, `-0.207` `shape_only`) while `dM_min` rises `+2.88` to `+3.02`; on `noise_0.5–2.0m`, `full_raw` entropy collapses to `0.000–0.001` (`dH≈-0.304`) while `dM_min` spikes `+5.53 / +15.89 / +37.42`.
  - **`shape_only` noise robustness holds on `G3`:** `noise_0.5/1.0/2.0m` KM ARI `0.940 / 0.885 / 0.779`, GMM ARI `0.894 / 0.783 / 0.612`.

## Completed (Phase 4)

- `src/tactiq/loading/metrica_epts.py` — custom zero-`kloppy` loader `load_metrica_epts_match` returning the exact same read-only `TrackingData` dataclass as `load_metrica_match`. Handles dynamic `DataFormatSpecification` blocks (11 positional slot maps across substitutions), derives `timestamps_s = frame_id / FrameRate` (`float64`, verified to `<1e-12 s` against JSON events), parses nested JSON events (`subtypes` as `None` / `dict` / `list[dict]`, including `CARRY`), verifies SHA-256 against `manifest.json`, leaves `ParticipationStatus` `UNKNOWN`, and marks GK/attacking direction `inferred_gk` (matching XML `attack_direction_first_half` exactly).
- Minor enhancement: added `"CARRY"` to `_is_active_trigger` in `src/tactiq/quality/play_state.py` (no effect on Games 1 & 2, which lack `CARRY`).
- `tests/test_metrica_epts.py` — synthetic unit test (dynamic block swap, NaN/partial/OOB preservation, period splits, JSON subtypes/`CARRY`, read-only arrays) + real Game 3 pipeline integration test.
- **Game 3 verified findings & cross-format differences vs Games 1 & 2:**
  - `player_xy (143761, 35, 2) float32`, `53.53 MiB` resident (`51.28 MiB` arrays + `2.25 MiB` events), load + SHA-256 verify `0.97 s`, `35/35` players observed, `0` partial pairs, `32.22%` ball missing (`46,325` frames).
  - **No 1-frame substitution overlaps** (`TEAM_COUNT_GT_11=0`, `ov_dedup=0`) because EPTS switches positional slots cleanly between `DataFormatSpecification` blocks.
  - **No `y = ±0.05` player clamping** (`0` hits; `y` reaches `-0.07787`), indicating the `±0.05` bound in Games 1 & 2 is likely specific to the legacy CSV export.
  - Co-located normal tracks remain present (`coloc_norm`: Home `397`, Away `1,360`).
  - Cleaner raw kinematics (`max` player speed `47.47 m/s` vs `478.05 / 181.94 m/s`; `73` implausible ball frames vs `137 / 129`); `PlayState`: `67.77%` active / `23.59%` stoppage / `8.09%` unknown / `0.55%` pre-kickoff (higher active share reflects lower ball missingness and `CARRY` events).

## Completed (Phase 3.5)

- Added `min_mahalanobis_distances` (`src/tactiq/discovery/baseline.py`, verified against `scipy.spatial.distance.mahalanobis` to `1e-10`) and extended `masking_benchmark.py` with `mean_n_observed`, `mean_min_mahalanobis`, and optional Savitzky-Golay `(vx, vy)` vector smoothing (`window_length=11` [`0.44 s`], `polyorder=2`).
- Created `scripts/run_phase3_ablations.py` comparing `full_raw`, `shape_only` (7 spatial features), and `full_savgol` (8 features) on G1 (`k=4`) → degraded G2 (`seed=42`, 10 conditions).
- **Key findings:**
  - **OOD detection:** Min GMM Mahalanobis distance catches both structured edge dropout and position noise cleanly even when GMM entropy *drops* (`edge_18m` `full_raw`: `H 0.240→0.136`, `dM_min 2.69→5.10`; `noise_0.5m` `full_raw`: `H→0.024`, `dM_min 2.69→7.97`; `noise_2.0m`: `H→0.000`, `dM_min→40.02`).
  - **Noise vs dropout tradeoff:** `shape_only` resists position noise (`noise_0.5/1.0/2.0m` KM ARI `0.949 / 0.896 / 0.801`, GMM ARI `0.926 / 0.864 / 0.717`), while `full_savgol` cuts speed MAE ~4.3–6× vs `full_raw` (rescuing `noise_0.5m` to KM ARI `0.506` / GMM ARI `0.702`) but still collapses at `1.0–2.0 m`. Conversely, `full_raw`/`full_savgol` outperform `shape_only` slightly under dropout (`rand_20`: KM ARI `0.701/0.699` vs `0.655`; `edge_18m`: `0.343/0.345` vs `0.293`) because `mean_team_speed` is robust to missing players (`MAE_S=0.08–0.42 m/s`).

## Completed (Phase 3 Core)

- `src/tactiq/features/team_state.py` — `build_team_state_features` & `build_match_team_state_features` building compact 1 Hz (`step=25`) 8-feature tables (`centroid_x`, `centroid_y` attacking-direction oriented, `width_trimmed`, `length_trimmed`, `spread`, `convex_hull_area`, `def_line_back4_mean`, `mean_team_speed`) filtered to `ACTIVE_ESTIMATED` and non-flagged frames without mutating source arrays.
- `src/tactiq/discovery/baseline.py` — strict train-only `StandardScaler` + K-Means & GMM (`sweep_k_baselines`, `fit_cross_match_model`, `evaluate_cross_match`, `predictive_entropy`).
- `src/tactiq/experiments/masking_benchmark.py` — seeded non-mutating degradation operators (`random_dropout`, `touchline_dropout`, `gaussian_noise`) evaluating shape MAE/bias, K-Means/GMM ARI & agreement %, and GMM predictive entropy via a frozen reference model (compact `{t-1, t, t+1}` neighborhood slicing preserves exact central-difference kinematics).
- `tests/test_discovery.py` + `scripts/run_phase3_baseline.py` — synthetic leakage/determinism/zero-degradation tests and real G1/G2 benchmark run.
- **Key empirical findings (G1 `k=4` → G2, `seed=42`, `n=6,587` paired 1 Hz rows):**
  - Cross-match `k=4`: G1→G2 KM sil `0.223→0.232`, GMM H `0.236→0.240`; G2→G1 KM sil `0.232→0.210`, GMM H `0.273→0.318`.
  - **Matched dropout (`H4`):** `edge_26m` (`9.9%` drop) degrades KM ARI to `0.667` / GMM ARI `0.509` / width bias `-5.30 m`, substantially worse than `rand_10` (`10.0%` drop: `0.825` / `0.734` / `-1.09 m`). Same pattern at ~18–20% and ~28–30% dropout.
  - **Entropy miscalibration (`H6`):** Under `edge_18m` (`GMM ARI=0.228`, agreement `53.3%`), GMM entropy *drops* (`0.240 → 0.136`, `dH=-0.105`) — overconfident while wrong.
  - **Noise-driven velocity amplification:** Under i.i.d. `noise_0.5m` (`MAE_W=0.40 m`, `MAE_L=0.40 m`), unsmoothed `mean_team_speed` jumps to `MAE=9.05 m/s`, collapsing both K-Means (`ARI=-0.001`) and GMM (`ARI=0.017`, `dH=-0.216`).

## Completed (Phase 2.5)

- `src/tactiq/quality/flags.py` — non-destructive boolean flags (`player_speed_implausible [T, N]` default `>12.0 m/s`, `ball_speed_implausible [T]` default `>45.0 m/s`, `pre_kickoff_window [T]` anchored on `start_frame_id` cleanly handling Game 1 row 0 zero end-frame sentinel) with per-match and per-period counts in metadata.
- `src/tactiq/quality/play_state.py` — conservative `PlayState` enum (`UNKNOWN`, `PRE_KICKOFF`, `STOPPAGE_ESTIMATED`, `ACTIVE_ESTIMATED`) derived from events and `ball_obs_status`, explicitly marked `is_estimated=True`.
- `tests/test_quality.py` — unit tests (thresholds, `NaN` preservation, zero end-frame sentinel, `KICK OFF-RETAKEN`, play-state transitions) + Games 1 & 2 integration checks verifying pre-kickoff containment of halftime jumps (`G1 f=71279–71282`, `G2 f=67960–67964`) and detection of ball teleports (`G1 f=77580–77581`, `G2 f=8147–8148`).
- Key results:
  - Excluding `pre_kickoff_window` alone cuts max player speed `478.05 → 69.48 m/s` (G1) and `181.94 → 87.31 m/s` (G2); also excluding speed flags brings `p99.9` to `7.98 / 7.77 m/s` and max to `11.98 / 11.99 m/s`.
  - Ball flags catch `137` (G1) and `129` (G2) frames (all outside `pre_kickoff_window`), dropping `p99.9` from `55.30 / 50.78 m/s` to `34.32 / 36.53 m/s`.
  - Estimated `PlayState`: G1 `57.98%` active / `32.95%` stoppage / `8.47%` unknown / `0.60%` pre-kickoff; G2 `58.39%` / `34.83%` / `6.71%` / `0.07%`.

## Completed (Phase 2 Core)

- `src/tactiq/metrics/team_shape.py` — `compute_team_shape` in `float64` `metric_center` coordinates (`centroid`, `width`, `length`, `width_trimmed`/`length_trimmed` p5–p95, `spread`, 2D `scipy.spatial.ConvexHull` area, `defensive_line_deepest` & `defensive_line_back4_mean` using `inferred_attack_direction`, `n_observed`, `overlap_deduped`). Excludes `inferred_gk` by default; deduplicates exact-coordinate overlaps **only** on frames where team count > `max_team_players` (11), preserving ordinary co-located tracks and counting them separately in `colocated_normal_frames`; returns `NaN` below `min_players` (default 10).
- `src/tactiq/metrics/kinematics.py` — `compute_kinematics` (central finite differences in `float64`, strictly within contiguous same-period frames, masking period boundaries, frame discontinuities, and frames adjacent to `MISSING`/`PARTIAL_PAIR`) + `smooth_savgol_preserving_nans` (separate read-only array, exact `NaN` mask preserved, segments split at `NaN`s/period breaks/frame jumps).
- `tests/test_metrics.py` — unit tests (known rectangle geometry, overlap dedup, `min_players`, collinear hull, constant velocity/accel, boundary & missingness masking, Savitzky-Golay `NaN`/period preservation) + Metrica Games 1 & 2 integration checks.
- **Real-data edge cases discovered:**
  1. Ordinary 11-player frames contain exact co-located distinct outfield pairs (optical track collisions: G1 `2,585` H / `820` A; G2 `2,417` H / `448` A). Deduplicating strictly on `raw_team_obs > 11` cleanly separates these from substitution overlaps (G1 `3` H / `3` A; G2 `3` H / `1` A).
  2. Raw kinematics are realistic at bulk quantiles (`p50 ≈ 1.35–1.37 m/s`, `p99 ≈ 6.04–6.22 m/s`), but contain extreme tails (`max = 478.05 m/s` G1, `181.94 m/s` G2) caused by **provider halftime side-swap transitions inside early Period 2** (before kickoff) and **1-frame ball teleports** (up to `660.43 m/s` G1, `348.56 m/s` G2).
  3. Trimmed `p5–p95` width reduces max span noticeably vs raw width (G2 Away raw max `74.80 m = 68 × 1.10`, confirming simultaneous `±0.05` touchline bounds vs `60.46 m` trimmed).

## Completed (Sprint 3)

- **Approved & implemented `DEC-008`:** refined hybrid architecture under `src/tactiq`:
  - `src/tactiq/tracking.py` — read-only dense NumPy `TrackingData`, `CoordinateSpec`, metadata dataclasses, `ObservationStatus` (`OBSERVED`, `MISSING`, `PARTIAL_PAIR`), `ParticipationStatus` (`UNKNOWN`, `CONFIRMED_ACTIVE`, `CONFIRMED_INACTIVE`), reserved `EstimateSource`, `FrameFlag`, zero-copy frame/interval slicing, lazy `to_long_dataframe` / `to_wide_dataframe`.
  - `src/tactiq/coordinates.py` — invertible `float64`-computed transforms across `normalized_top_left`, `metric_top_left`, `metric_bottom_left`, and `metric_center` preserving `NaN`s and out-of-bounds values.
  - `src/tactiq/loading/metrica.py` — `load_metrica_match` for Metrica CSV Games 1 & 2 with SHA-256 verification, strict Home/Away temporal & ball equality checks (`atol=1e-6`), sentinel `End Frame = 0` normalization (preserving raw + flag), `UNKNOWN` participation default, and inferred GK/attacking-direction tags (`source="inferred_gk"`).
  - `src/tactiq/visualization/pitch.py` & `animation.py` — true-aspect `mplsoccer` pitch reconstruction (`plot_frame`) and timestamp-paced GIF animation (`animate_interval`) with non-bridging movement trails.
- **Data acquired & compared:** Metrica Sample **Games 2 and 3** downloaded with SHA-256 + Git blob manifests (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`); Game 1 untouched. Comparative audit saved to `reports/data_audit/metrica_cross_match_comparison.md`.
- **Outputs & notebook:**
  - `reports/figures/game_1_first_reconstruction.png` (open play, Frame 34336)
  - `reports/figures/game_1_diag_missing_ball.png` (Frame 1925)
  - `reports/figures/game_1_diag_sub_overlap.png` (Frame 46706)
  - `reports/figures/game_1_diag_oob_player.png` (Frame 8976)
  - `reports/figures/game_1_clip_10s.gif` (Frames 34211–34461, 10 s, 1.83 MiB)
  - `notebooks/01_data_exploration.ipynb` updated to consume `tactiq` and executed cleanly.
- **Documentation & tests:** `tests/test_tracking_pipeline.py` (offline unit + real Game 1/2 integration tests). Research distinctions corrected across `research/decisions.md`, `research/mathematical_foundations.md`, `research/limitations.md`, `docs/tracking_representation.md`, `docs/architecture.md`, `docs/dataset_catalog.md`, `ROADMAP.md`, and `docs/development_log.md`.

## Measured Performance (macOS arm64, Python 3.12.16, NumPy 2.5.5)

- Game 1 load + SHA-256 verify: `0.210 s`; resident `f32` arrays `42.04 MiB` + events `0.759 MiB` = `42.80 MiB` (`(145006, 28, 2)`).
- Game 2 resident `f32` total: `39.07 MiB` (`(141156, 26, 2)`).
- Random frame retrieval by ID (10,000 calls): `15.99 µs/frame`.
- Full-match transform (`normalized_top_left -> metric_center`, `f32`): `0.0651 s`.
- 10 s GIF animation (12.5 fps, 126 frames, trails + labels): `6.67 s` (`1.83 MiB`).

## Remaining Gaps & Next Tasks

- **Deferred:** MP4 encoding (`ffmpeg` absent), persistent derived caches, deep learning/CV, and multi-seed bootstrap CIs.
- **Next step:** Expand primary-literature review, add multi-seed CIs + combined detectors (`H` + `dM_min` + `missing_count`), and evaluate on real broadcast-derived tracking (e.g., SkillCorner Open Data) before moving to sequence/deep models.
