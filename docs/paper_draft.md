# Uncertainty-Aware Tactical Pattern Discovery Under Partial Observability: A Classical Baseline Study on Football Tracking Data

> **Status:** Early research draft skeleton (Phases 0–10.5 complete across 3 Metrica Sports matches + 3 MIT-licensed SkillCorner Open Data broadcast matches). Primary-literature review and multi-competition validation remain open. All numbers below come directly from verified repository outputs.

## Abstract

Automated tactical pattern discovery from broadcast-derived football tracking data must contend with incomplete player visibility, camera-edge truncation, and localization noise. Before introducing complex sequence or deep-learning models, we establish a reproducible, leakage-free classical benchmark on three anonymized Metrica Sports matches (`21,090` 1 Hz estimated active-play team-state observations across legacy CSV Games 1–2 and FIFA EPTS Game 3). Using a provider-independent dense representation (`DEC-008`), we evaluate Leave-One-Match-Out (LOMO) stability for K-Means and Gaussian Mixture Models (`k = 4`) and stress-test the hardest unseen cross-schema split (`G1+G2 → G3`) under random player dropout, touchline/edge dropout, and additive Gaussian position noise. Three empirical findings emerge: (1) **structured edge dropout is disproportionately harmful** compared with random dropout (`edge_22m` at `22.0%` drop lowers `KM ARI` to `0.429` with `-10.88 m` width bias, worse than `rand_30` at `30.1%` drop: `0.479`, `-4.01 m`); (2) **feature choice creates a sharp noise-vs-dropout tradeoff** (`shape_only` retains `KM ARI = 0.779` at `σ = 2.0 m` noise, whereas unsmoothed `full_raw` collapses to `0.000` due to central-difference velocity-noise amplification, `MAE_S = 41.81 m/s`); and (3) **no single frame-level uncertainty signal dominates across all regimes** — under `edge_18m`, GMM predictive entropy `H` fails (`AUROC = 0.364–0.502`, inverted on `shape_only`) while minimum Mahalanobis distance (`dM_min`, `AUROC = 0.762–0.770`) and simple `missing_count` (`AUROC = 0.801–0.812`) excel; conversely, under small on-manifold noise (`shape_only` `noise_0.5m`), `H` achieves `AUROC = 0.902` while `dM_min` stays near chance (`0.504`). Under catastrophic uniform velocity collapse (`full_raw` noise, `86.5–86.6%` error rate), `dM_min` flags dataset-level shift (`+5.53` to `+37.42`) even though within-batch frame ranking drops near chance (`0.422–0.475`).

## 1. Central Research Question & Candidate Contributions

**Central question:** *Can recurring team-level tactical patterns be automatically discovered from spatiotemporal football tracking data, and how reliably can these patterns—and errors in their assignment—be detected when observations are incomplete or noisy?*

**Candidate contributions (novelty unverified pending full literature review):**

1. **Provider-independent, audit-verified tracking schema (`DEC-008`)** separating observation availability (`OBSERVED`, `MISSING`, `PARTIAL_PAIR`), authoritative participation (`UNKNOWN` vs confirmed), and reserved estimation provenance (`EstimateSource`).
2. **Controlled cross-schema partial-observability benchmark (`G1+G2` CSV → `G3` EPTS)** comparing uniform random dropout, structured touchline/edge dropout, and i.i.d. position noise across raw, shape-only, and Savitzky-Golay-smoothed feature sets.
3. **Regime-dependent comparison of three lightweight error/shift detectors** — GMM predictive entropy (`H`), minimum component Mahalanobis distance (`dM_min`), and simple `missing_count` — separating *dataset-level shift detection* from *frame-level error ranking*.

*Related work status:* Initial verified seeds include Bialkowski et al. (2014) on role-specific spatial occupancy formations and Somers et al. (2024) on broadcast game-state reconstruction (`arXiv:2404.11335`). Comprehensive literature review covering partial-observability clustering, calibration under shift, and multi-agent sports analytics remains open.

## 2. Data & Schema Audit

Three official anonymized matches from [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data) (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`), all sampled at `25 Hz` with documented `105 × 68 m` normalized top-left coordinates:

| Match | Format | Frames | Slots | Ball Missing | 1-fr Overlaps (`>11`) | `y = ±0.05` Hits | Co-located (`≤11`) | `ACTIVE_ESTIMATED` | 1 Hz Feature Rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Game 1 | Legacy CSV | `145,006` | `28` | `39.14%` (`56,755`) | `6` (`3 H / 3 A`) | `734` | `2,585 H / 820 A` | `57.98%` | `6,718` |
| Game 2 | Legacy CSV | `141,156` | `26` | `41.01%` (`57,884`) | `4` (`3 H / 1 A`) | `1,023` | `2,417 H / 448 A` | `58.39%` | `6,587` |
| Game 3 | FIFA EPTS + JSON | `143,761` | `35` | `32.22%` (`46,325`) | `0` | `0` (`y_min=-0.07787`) | `397 H / 1,360 A` | `67.77%` | `7,785` |

Notable verified quirks preserved non-destructively:

- Game 1 contains 1 zero `End Frame` sentinel (`KICK OFF`, row 0); Game 2 has raw label `'Player 26'` (internal space) and Period 2 first kickoff `KICK OFF-RETAKEN` (`f=67992`).
- Game 1 (`f=71279–71282`, `478.05 m/s`) and Game 2 (`f=67960–67964`, `181.94 m/s`) exhibit pre-kickoff Period 2 halftime transition jumps; Game 3 has no comparable jump (`max=47.47 m/s`).
- Game 3 EPTS remaps `22` positional pairs per line across `11` dynamic `<DataFormatSpecification>` blocks and adds `1,395` `CARRY` events (contributing alongside lower ball missingness to higher `ACTIVE_ESTIMATED` share).
- **Licensing caveat:** The official Metrica repository contains **no formal `LICENSE` file**; its README requests responsible use and public attribution. Commercial and redistribution terms remain unspecified.

## 3. Methodology

- **Representation (`DEC-008`):** Read-only dense NumPy core (`player_xy [T, N, 2] float32`, `timestamps_s float64`, `frame_ids int32`, `periods uint8`, `uint8` statuses, `uint16` anomaly flags) plus separate `events_df`.
- **Coordinate frame & metrics (`src/tactiq/metrics/`):** Transformed in `float64` to `metric_center` (`x_m = (x - 0.5) L`, `y_m = (0.5 - y) W`, `L=105 m`, `W=68 m`). Outfield shape metrics exclude `inferred_gk`, deduplicate exact-coordinate pairs **only** when `raw_team_obs > 11`, and mask frames with `< min_players`. Kinematics use central differences strictly on contiguous same-period `OBSERVED` triples.
- **Quality & play-state filtering (`src/tactiq/quality/`):** Non-destructive flags mark `player_speed > 12 m/s`, `ball_speed > 45 m/s`, and `pre_kickoff_window` frames. A conservative event + `ball_obs_status` state machine estimates `ACTIVE_ESTIMATED`, `STOPPAGE_ESTIMATED`, `PRE_KICKOFF`, and `UNKNOWN`.
- **Features & LOMO clustering (`src/tactiq/features/`, `src/tactiq/discovery/`):** `1 Hz` (`step=25`) active-play, non-flagged rows using 8 features (`centroid_x`, `centroid_y` attacking-direction oriented, `width_trimmed` p5–p95, `length_trimmed` p5–p95, `spread`, `convex_hull_area`, `def_line_back4_mean`, `mean_team_speed`). Variants compare `full_raw` (8), `shape_only` (7, no speed), and `full_savgol` (8, Savitzky-Golay on `(vx, vy)`, `window=11` [`0.44 s`], `polyorder=2`). `StandardScaler` + K-Means + full-covariance GMM (`k=4`, `seed=42`) are fitted **strictly on training matches** across all 3 LOMO splits (`G1+G2→G3`, `G1+G3→G2`, `G2+G3→G1`).
- **Degradation & error detection (`src/tactiq/experiments/`, Phase 5):** Seeded operators (`seed=42`) run on compact `{t-r..t+r}` neighborhoods of `G3` (`min_players_eval=3`) under `rand_0/10/20/30`, `edge_26m/22m/18m` (`|y| > τ`), and `noise_0.5/1.0/2.0m` (i.i.d. per frame). Binary error target: `is_error = (gmm_pred_degraded != gmm_pred_reference)`. Frame-level AUROC compares predictive entropy `H`, minimum GMM Mahalanobis distance `dM_min = min_c ||(x - μ_c) L_c||_2`, and `missing_count = max(0, 10 - n_observed)`.

## 4. Results

### 4.1 Leave-One-Match-Out (LOMO) stability (`k = 4`)

See [`fig3_lomo_stability.png`](../reports/figures/phase4/fig3_lomo_stability.png) and [`phase4_3match_results.json`](../reports/phase4_3match_results.json).

- `full_raw` and `full_savgol` achieve consistent K-Means silhouette across all 3 splits (`0.224→0.213` on `G1+G2→G3`, `0.222→0.233` on `G1+G3→G2`, `0.219→0.219` on `G2+G3→G1`).
- `shape_only` maintains K-Means silhouette (`0.234→0.235`, `0.226→0.205`, `0.232→0.213`) but exhibits lower GMM silhouette on `G1+G2→G3` (`0.121→0.129` vs `0.181→0.200` for `full_raw`).

### 4.2 Unseen cross-schema masking (`G1+G2 → degraded G3`)

See [`fig1_dropout_asymmetry.png`](../reports/figures/phase4/fig1_dropout_asymmetry.png) and [`fig2_entropy_vs_mahalanobis.png`](../reports/figures/phase4/fig2_entropy_vs_mahalanobis.png).

- **Zero-degradation identity:** `rand_0` yields `ARI=1.000`, `MAE=0.00`, `dH=+0.000`, `ddM=+0.00` across all 3 variants.
- **Edge vs random dropout (`H4`):** `edge_22m` (`22.0%` drop: `KM ARI=0.429`, `bias_W=-10.88 m`) degrades more severely than `rand_30` (`30.1%` drop: `0.479`, `-4.01 m`). At `edge_18m` (`32.8%`), `KM ARI` falls to `0.287–0.303`, `GMM ARI` to `0.061–0.139`, and `bias_W` to `-15.71 m`.
- **Position noise vs feature choice:** Under `noise_0.5 / 1.0 / 2.0 m`, `full_raw` collapses (`KM ARI=-0.001 / 0.000 / 0.000`; `MAE_S=8.91 / 19.81 / 41.81 m/s`). Vector Savitzky-Golay (`full_savgol`) cuts speed error ~4.3–6× (`1.46 / 4.04 / 9.77 m/s`), partially recovering `noise_0.5m` (`KM ARI=0.451`, `GMM ARI=0.536`) before collapsing at `1.0–2.0 m`. `shape_only` remains stable throughout (`KM ARI=0.940 / 0.885 / 0.779`; `GMM ARI=0.894 / 0.783 / 0.612`).
- **Entropy vs Mahalanobis shift (`H6`):** On `edge_18m`, mean GMM entropy *drops* (`dH=-0.103` `full_raw`/`full_savgol`, `-0.207` `shape_only`) while `dM_min` rises (`+2.88` to `+3.02`). On `full_raw` noise, entropy collapses to `0.000–0.001` (`dH≈-0.304`) while `dM_min` rises `+5.53 / +15.89 / +37.42`.

### 4.3 Frame-level GMM error-detection AUROC (`G1+G2 → degraded G3`)

Source: [`reports/phase5_ood_auroc.json`](../reports/phase5_ood_auroc.json).

| Condition | Variant | `n_eval` | Error % | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(missing_count)` |
| --- | --- | --- | --- | --- | --- | --- |
| `rand_20` | `full_raw` | `7,773` | `29.3%` | `0.676` | `0.675` | **`0.736`** |
| `edge_18m` | `full_raw` | `7,645` | `61.9%` | `0.502` | `0.762` | **`0.802`** |
| `noise_0.5m` | `full_raw` | `7,785` | `86.5%` | `0.503` | `0.422` | `0.500` |
| `noise_1.0m` | `full_raw` | `7,785` | `86.6%` | `0.500` | `0.454` | `0.500` |
| `noise_2.0m` | `full_raw` | `7,785` | `86.6%` | `0.500` | `0.475` | `0.500` |
| `rand_20` | `shape_only` | `7,779` | `29.9%` | `0.592` | `0.615` | **`0.690`** |
| `edge_18m` | `shape_only` | `7,645` | `68.1%` | `0.364` | `0.770` | **`0.812`** |
| `noise_0.5m` | `shape_only` | `7,785` | `4.1%` | **`0.902`** | `0.504` | `0.500` |
| `noise_1.0m` | `shape_only` | `7,785` | `8.7%` | **`0.874`** | `0.494` | `0.500` |
| `noise_2.0m` | `shape_only` | `7,785` | `16.9%` | **`0.791`** | `0.476` | `0.500` |
| `rand_20` | `full_savgol` | `7,773` | `28.8%` | `0.668` | `0.673` | **`0.735`** |
| `edge_18m` | `full_savgol` | `7,645` | `61.9%` | `0.500` | `0.762` | **`0.801`** |
| `noise_0.5m` | `full_savgol` | `7,785` | `22.6%` | **`0.724`** | `0.536` | `0.500` |
| `noise_1.0m` | `full_savgol` | `7,785` | `80.9%` | `0.530` | `0.463` | `0.500` |
| `noise_2.0m` | `full_savgol` | `7,785` | `86.5%` | `0.496` | `0.424` | `0.500` |

**Interpretation:** `AUROC(H)` fails completely under structured edge dropout (`0.364–0.502`), actually *inverting* on `shape_only` (`0.364`). Both `dM_min` (`0.762–0.770`) and the trivial `missing_count` baseline (`0.801–0.812`) cleanly separate errors under dropout, with `missing_count` slightly stronger on pure player-dropout regimes. Conversely, when perturbations stay on-manifold (`shape_only` noise), `H` strongly detects boundary-crossing errors (`0.791–0.902`) while `dM_min` sits near chance (`0.476–0.504`). Under catastrophic uniform velocity shift (`full_raw` noise, `86.5–86.6%` errors), *within-batch* ranking fails for all three detectors because nearly every frame is shifted far off-manifold simultaneously.

### 4.4 Temporal smoothing baseline & composite uncertainty (`G1+G2 → G3`)

Source: [`reports/phase5_5_results.json`](../reports/phase5_5_results.json). Markov transition matrix `T` (Laplace `α = 1.0`) and composite detectors were fitted **strictly on `G1+G2`** (self-degraded with `seed=101/102`), never touching `G3` labels (`seed=42`). Sequences break across team, period, and gaps `> 2.0 s`.

**Temporal smoothing (clean flicker & degraded self-consistency):**

| Variant | Decoder | Clean Flicker (/min) | `rand_20` ARI (Agree %) | `edge_18m` ARI (Agree %) |
| --- | --- | --- | --- | --- |
| `full_raw` | `raw` | `5.69` | `0.397` (`70.7%`) | `0.061` (`38.1%`) |
| `full_raw` | `maj_5` | `3.85` | `0.535` (`78.5%`) | `0.058` (`37.3%`) |
| `full_raw` | `maj_11` | **`2.77`** | **`0.584`** (`81.1%`) | `0.052` (`34.6%`) |
| `full_raw` | `viterbi` | `3.15` | `0.438` (`73.2%`) | `0.053` (`35.9%`) |
| `shape_only` | `raw` | `7.26` | `0.388` (`70.1%`) | `0.139` (`31.9%`) |
| `shape_only` | `maj_5` | `4.68` | `0.490` (`75.1%`) | `0.147` (`30.6%`) |
| `shape_only` | `maj_11` | **`3.35`** | **`0.519`** (`76.4%`) | `0.156` (`30.1%`) |
| `shape_only` | `viterbi` | `3.45` | `0.441` (`72.1%`) | `0.148` (`30.7%`) |

Temporal smoothing cuts clean flicker roughly in half (`-51%` to `-54%` with `maj_11`) and substantially stabilizes **uncorrelated** random dropout (`rand_20` ARI `+0.187` `full_raw`, `+0.131` `shape_only`), but **cannot correct persistent systematic edge-dropout bias** (`edge_18m` remains flat at `0.052–0.061` / `0.139–0.156`).

**Composite vs. individual error-detection AUROC on unseen `G3`:**

| Variant | Condition | Err % | `H` | `dM_min` | `miss` | `rank_avg` | `logreg` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full_raw` | `rand_20` | `29.3%` | `0.676` | `0.675` | `0.736` | **`0.801`** | `0.565` |
| `full_raw` | `edge_18m` | `61.9%` | `0.502` | `0.762` | `0.802` | **`0.825`** | `0.724` |
| `full_raw` | `noise_0.5m` | `86.5%` | `0.503` | `0.422` | `0.500` | `0.409` | `0.422` |
| `full_raw` | `noise_2.0m` | `86.6%` | `0.500` | `0.475` | `0.500` | `0.475` | `0.475` |
| `shape_only` | `rand_20` | `29.9%` | `0.592` | `0.615` | `0.690` | `0.715` | **`0.751`** |
| `shape_only` | `edge_18m` | `68.1%` | `0.364` | `0.770` | **`0.812`** | `0.708` | `0.790` |
| `shape_only` | `noise_0.5m` | `4.1%` | **`0.902`** | `0.504` | `0.500` | `0.820` | `0.896` |
| `shape_only` | `noise_2.0m` | `16.9%` | **`0.791`** | `0.476` | `0.500` | `0.721` | `0.789` |

*(LogisticRegression weights fit strictly on `G1+G2` self-degraded splits — `full_raw` `[H, dM, miss] = [-0.053, 0.824, 0.047]`, dominated by noise collapse; `shape_only` `[0.842, -0.153, 1.904]`, balancing boundary uncertainty and missingness.)*

### 4.5 Permutation-invariant Hungarian role matching, centroid bias & role flips (`G1+G2 → G3`)

Source: [`reports/phase6_role_bias_results.json`](../reports/phase6_role_bias_results.json) and [`fig4_centroid_bias_and_role_flips.png`](../reports/figures/phase6/fig4_centroid_bias_and_role_flips.png). A 10-role centroid-relative formation template (attacking-direction oriented, excluding `inferred_gk`, reusing the exact `raw_team_obs > 11` overlap deduplication rule) was fitted strictly on `13,324` complete 10-outfield `ACTIVE_ESTIMATED` team-frames from `G1+G2` via alternating Hungarian refinement (`scipy.optimize.linear_sum_assignment`; converged in `14` iterations to `0.0000 m` final shift). Partial frames (`k < 10`) are solved with rectangular `k × 10` assignment, leaving missing roles explicitly unassigned (`-1`/`NaN`) without imputation.

Evaluated on `7,808` complete 1 Hz active-play team-frames from unseen FIFA EPTS `G3` (`seed=42`):

| Condition | Drop % | Mean `n_obs` | `dx` bias (m) | `dy` bias (m) | `\|dx\|` (m) | `\|dy\|` (m) | `\|\|Δc\|\|₂` mean (m) | `\|\|Δc\|\|₂` p95 (m) | Role Flips (`n / total`) | Flip Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rand_0` | `0.0%` | `10.00` | `+0.00` | `+0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0 / 78,080` | `0.00%` |
| `rand_10` | `10.0%` | `9.00` | `-0.02` | `-0.00` | `0.83` | `1.04` | `1.48` | `4.23` | `7,653 / 70,300` | `10.89%` |
| `rand_20` | `20.0%` | `8.00` | `-0.01` | `+0.00` | `1.47` | `1.82` | `2.59` | `6.29` | `11,756 / 62,435` | `18.83%` |
| `rand_30` | `30.1%` | `6.99` | `-0.03` | `-0.00` | `2.04` | `2.49` | `3.58` | `8.15` | `13,818 / 54,610` | `25.30%` |
| `edge_26m` (`\|y\|>26m`) | `12.8%` | `8.72` | `-0.31` | `-0.06` | `0.69` | `2.14` | `2.35` | `7.20` | `12,768 / 68,087` | `18.75%` |
| `edge_22m` (`\|y\|>22m`) | `22.0%` | `7.80` | `-0.42` | `+0.03` | `1.12` | `3.57` | `3.89` | `10.32` | `17,155 / 60,881` | `28.18%` |
| `edge_18m` (`\|y\|>18m`) | `32.8%` | `6.72` | `-0.46` | `+0.01` | `1.56` | `4.99` | `5.46` | `12.49` | `19,896 / 52,452` | **`37.93%`** |

Two methodological pitfalls emerge directly from these numbers:

1. **Symmetric cancellation hides severe lateral distortion:** Signed mean `dy` bias stays near zero across every touchline condition (`-0.06` to `+0.03 m`) because left- and right-wing dropouts cancel across frames. Frame-level magnitude metrics expose the true distortion: `|dy|` reaches `2.14–4.99 m`, mean `||Δc||₂` reaches `2.35–5.46 m` (~`1.5×` matched random dropout), and the 95th percentile reaches `7.20–12.49 m`.
2. **Consistent backward `dx` bias and disproportionate role instability:** Dropping wide players induces a small systematic backward shift (`dx` bias `-0.31` to `-0.46 m`), consistent with wide players sitting slightly further forward on average than central players. Because Hungarian assignment uses centroid-relative coordinates, centroid shift cascades into role swaps among players who were never missing: `edge_26m` (`12.8%` drop: `18.75%` flips) matches `rand_20` (`20.0%`: `18.83%`), `edge_22m` (`22.0%`: `28.18%`) exceeds `rand_30` (`30.1%`: `25.30%`), and `edge_18m` flips **`37.93%`** of still-observed player-frames.

### 4.6 Multi-seed degradation variance & 95% Student-*t* confidence intervals (Phase 7)

Source: [`reports/phase7_multiseed_ci.json`](../reports/phase7_multiseed_ci.json). To verify that single-seed (`42`) headline gaps exceed stochastic masking variance, we evaluated `5` degradation seeds (`[42, 43, 44, 45, 46]`) on the exact frozen `G1+G2` models (`random_state=42`) and 10-role Hungarian template. Seed `42` reproduced Phases 4.5, 5, and 6 verbatim (`max |diff| = 0.00e+00`). Deterministic touchline/edge conditions have zero seed variance (`det`).

**Clustering & OOD summary (`mean ± std`, `n = 5` seeds; `det` = 1 deterministic run):**

| Variant | Condition | `KM ARI` | `GMM ARI` | `H_deg` | `dM_min` | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(miss)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `full_raw` | `rand_10` | `0.772 ± 0.005` | `0.659 ± 0.008` | `0.312 ± 0.002` | `3.17 ± 0.01` | `0.746 ± 0.006` | `0.662 ± 0.006` | `0.774 ± 0.002` |
| `full_raw` | `rand_20` | `0.612 ± 0.005` | `0.392 ± 0.010` | `0.305 ± 0.004` | `4.11 ± 0.02` | `0.674 ± 0.007` | `0.670 ± 0.005` | `0.734 ± 0.006` |
| `full_raw` | `rand_30` | `0.488 ± 0.006` | `0.226 ± 0.007` | `0.270 ± 0.006` | `5.37 ± 0.02` | `0.613 ± 0.006` | `0.653 ± 0.004` | `0.708 ± 0.004` |
| `full_raw` | `noise_0.5m` | `-0.000 ± 0.000` | `-0.000 ± 0.000` | `0.001 ± 0.000` | `8.22 ± 0.02` | `0.504 ± 0.010` | `0.417 ± 0.010` | `0.500 ± 0.000` |
| `full_raw` | `noise_1.0m` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` | `18.60 ± 0.04` | `0.500 ± 0.001` | `0.453 ± 0.010` | `0.500 ± 0.000` |
| `full_raw` | `noise_2.0m` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` | `40.19 ± 0.08` | `0.500 ± 0.000` | `0.476 ± 0.010` | `0.500 ± 0.000` |
| `full_raw` | `edge_26m` (`det`) | `0.533` | `0.450` | `0.336` | `3.12` | `0.680` | `0.714` | `0.864` |
| `full_raw` | `edge_22m` (`det`) | `0.429` | `0.238` | `0.272` | `4.10` | `0.568` | `0.781` | `0.847` |
| `full_raw` | `edge_18m` (`det`) | `0.303` | `0.061` | `0.200` | `5.67` | `0.502` | `0.762` | `0.802` |
| `shape_only` | `rand_10` | `0.785 ± 0.004` | `0.591 ± 0.010` | `0.330 ± 0.004` | `2.98 ± 0.00` | `0.629 ± 0.010` | `0.616 ± 0.011` | `0.770 ± 0.006` |
| `shape_only` | `rand_20` | `0.618 ± 0.004` | `0.381 ± 0.009` | `0.274 ± 0.002` | `3.93 ± 0.02` | `0.590 ± 0.008` | `0.622 ± 0.008` | `0.693 ± 0.004` |
| `shape_only` | `rand_30` | `0.491 ± 0.006` | `0.261 ± 0.005` | `0.219 ± 0.004` | `5.26 ± 0.01` | `0.562 ± 0.004` | `0.613 ± 0.006` | `0.670 ± 0.005` |
| `shape_only` | `noise_0.5m` | `0.944 ± 0.003` | `0.894 ± 0.004` | `0.374 ± 0.000` | `2.50 ± 0.00` | `0.907 ± 0.005` | `0.484 ± 0.023` | `0.500 ± 0.000` |
| `shape_only` | `noise_1.0m` | `0.892 ± 0.004` | `0.789 ± 0.007` | `0.375 ± 0.001` | `2.52 ± 0.00` | `0.875 ± 0.003` | `0.480 ± 0.013` | `0.500 ± 0.000` |
| `shape_only` | `noise_2.0m` | `0.783 ± 0.005` | `0.615 ± 0.006` | `0.375 ± 0.001` | `2.62 ± 0.01` | `0.792 ± 0.002` | `0.477 ± 0.016` | `0.500 ± 0.000` |
| `shape_only` | `edge_26m` (`det`) | `0.520` | `0.315` | `0.401` | `2.92` | `0.487` | `0.717` | `0.854` |
| `shape_only` | `edge_22m` (`det`) | `0.416` | `0.171` | `0.287` | `3.82` | `0.389` | `0.775` | `0.843` |
| `shape_only` | `edge_18m` (`det`) | `0.287` | `0.139` | `0.168` | `5.35` | `0.364` | `0.770` | `0.812` |

**Role stability (`mean ± std`, `n = 5` seeds; `det` = 1 deterministic run):**

| Condition | Drop % | `\|\|Δc\|\|₂` mean (m) | `\|\|Δc\|\|₂` p95 (m) | Role Flip Rate (%) |
| --- | --- | --- | --- | --- |
| `rand_10` | `9.97 ± 0.10` | `1.49 ± 0.01` | `4.27 ± 0.05` | `10.76 ± 0.12` |
| `rand_20` | `20.03 ± 0.09` | `2.59 ± 0.01` | `6.26 ± 0.02` | `18.64 ± 0.11` |
| `rand_30` | `30.08 ± 0.12` | `3.55 ± 0.02` | `8.18 ± 0.08` | `25.17 ± 0.20` |
| `edge_26m` (`det`) | `12.80` | `2.35` | `7.20` | `18.75` |
| `edge_22m` (`det`) | `22.03` | `3.89` | `10.32` | `28.18` |
| `edge_18m` (`det`) | `32.82` | `5.46` | `12.49` | `37.93` |

**Headline separation (`edge_22m` vs `rand_30` 95% Student-*t* CI, `df = 4`):** `KM ARI` (`full_raw`: `0.429` vs `0.488 ± 0.006 [0.481, 0.495]`, `-10.1 SD`; `shape_only`: `0.416` vs `0.491 ± 0.006 [0.484, 0.498]`, `-13.2 SD`), `shape_only` `GMM ARI` (`0.171` vs `0.261 ± 0.005 [0.255, 0.268]`, `-17.1 SD`), role flips (`28.18%` vs `25.17 ± 0.20% [24.93, 25.42]`, `+15.3 SD`), `||Δc||₂` mean (`3.89` vs `3.55 ± 0.02 m`, `+15.3 SD`), and `||Δc||₂` p95 (`10.32` vs `8.18 ± 0.08 m`, `+25.3 SD`) all fall well outside seed variance. *Nuance:* on `full_raw` **GMM** ARI specifically, `edge_22m` (`0.238`) sits slightly above `rand_30` (`0.226 ± 0.007 [0.218, 0.234]`, `+1.9 SD`); at `edge_18m` (`32.8%` drop), `full_raw` GMM collapses to `0.061`. *(Note: these intervals measure masking-seed variance on fixed `G1+G2` models and one held-out match `G3`, not match-sampling or initialization variance.)*

### 4.7 Real broadcast partial observability & camera-polygon replay (Phases 8–8.6)

Sources: [`reports/data_audit/skillcorner_audit.md`](../reports/data_audit/skillcorner_audit.md), [`reports/phase8_camera_polygon_replay.json`](../reports/phase8_camera_polygon_replay.json), and [`fig5_real_camera_polygon_replay.png`](../reports/figures/phase8/fig5_real_camera_polygon_replay.png).

**Phase 8 — SkillCorner Open Data audit (3 MIT-licensed A-League matches, commit `4340d274572876239c154c90bc507a9b3250a656`):**
We fetched 3 `10 Hz` broadcast-tracking matches (`1996435`: `105×68 m`, `2015213`: **`106×68 m`**, `2017461`: `105×68 m`) with LFS SHA-256 verification. Empirical GK period flips and `y_top_left > y_bottom_left` on `100%` of camera-present frames confirm direct alignment with `metric_center` (`origin="center"`, `+x` right, `+y` up). Three structural findings characterize real broadcast missingness:

- **Camera-cut trap:** `12.1%–18.3%` of *populated* tracking frames (`5,270–8,869` per match) lack `image_corners_projection` and are `98.85%–99.97%` extrapolated (replays/cuts), inflating naive extrapolation rates from `25.13%–38.69%` to `34.20%–48.84%`.
- **High native missingness during play:** Even restricted to `camera_present` frames, **`74.1%–93.7%`** of team-frames have `< 10` detected outfield players (mean `6.52–8.00`), with gap lengths median `3.3–4.1 s`, p95 `20.5–23.8 s`, max `128.5–210.0 s` inside `playing_time`. Ball in-period is `18.96%–30.88%` missing, `14.59%–19.89%` extrapolated, and `54.53%–61.14%` detected.
- **Perspective-trapezoid asymmetry:** The broadcast frustum is far narrower in the foreground (`bottom = 14.2–23.5 m` vs. `top = 63.6–70.6 m`), creating a consistent near-side (`y < 0`) vs. far-side (`y ≥ 0`) extrapolation gap (`+1.75` to `+2.95 pp` across all 3 matches).

**Phase 8.5 — `SkillCornerExtras` adapter & real polygon replay (`G1+G2 → unseen G3 EPTS`):**
`load_skillcorner_match(mode="detected_only")` enforces `DEC-008` provenance by masking `is_detected=False` to `NaN`/`MISSING` in `TrackingData`, isolating extrapolated coordinates inside read-only `SkillCornerExtras` (`EstimateSource.EXTRAPOLATED`), and mapping authoritative `playing_time` to `CONFIRMED_ACTIVE`/`CONFIRMED_INACTIVE`. We replayed **`102,919`** real camera-present, ball-observed SkillCorner trapezoids (`1996435`: `34,692`, `2015213`: `36,519`, `2017461`: `31,708`) ball-`x`-anchored across `5` seeds (`[42..46]`) onto unseen Metrica `G3`, matching dropout rate against deterministic symmetric edge (`|y| > 14.902 m`) and uniform random dropout (`p = 0.4245`):

| Variant | Condition | Drop % | `KM ARI` | `GMM ARI` | `dH` | `dM_min` | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(miss)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `camera_polygon` | `42.45 ± 0.40` | `0.226 ± 0.006` | `0.169 ± 0.003` | `-0.063 ± 0.001` | `5.66 ± 0.04` | `0.569 ± 0.007` | `0.698 ± 0.005` | `0.748 ± 0.004` |
| `full_raw` | `edge_matched` (`det`) | `42.44` | `0.209` | `0.002` | `-0.166` | `7.16` | `0.499` | `0.711` | `0.752` |
| `full_raw` | `random_matched` | `42.49 ± 0.07` | `0.380 ± 0.003` | `0.124 ± 0.004` | `-0.093 ± 0.004` | `7.06 ± 0.04` | `0.586 ± 0.005` | `0.604 ± 0.006` | `0.662 ± 0.005` |
| `shape_only` | `camera_polygon` | `42.45 ± 0.40` | `0.173 ± 0.006` | `0.137 ± 0.002` | `-0.138 ± 0.005` | `5.55 ± 0.04` | `0.477 ± 0.007` | `0.667 ± 0.004` | `0.710 ± 0.004` |
| `shape_only` | `edge_matched` (`det`) | `42.44` | `0.183` | `0.088` | `-0.270` | `6.84` | `0.429` | `0.715` | `0.772` |
| `shape_only` | `random_matched` | `42.49 ± 0.07` | `0.370 ± 0.004` | `0.168 ± 0.003` | `-0.211 ± 0.002` | `7.12 ± 0.03` | `0.547 ± 0.006` | `0.578 ± 0.007` | `0.645 ± 0.006` |

| Condition | `dx` bias (m) | Oriented `dy` (m) | World `dy_world` (m) | `\|\|Δc\|\|₂` mean (m) | `\|\|Δc\|\|₂` p95 (m) | Role Flip Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `camera_polygon` | `+0.85 ± 0.04` | `-0.04 ± 0.05` | **`+3.26 ± 0.10`** | **`9.00 ± 0.09`** | **`20.80 ± 0.17`** | **`40.91 ± 0.51`** |
| `edge_matched` (`det`) | `-0.51` | `-0.08` | `+0.23` | `6.46` | `14.01` | `44.43` |
| `random_matched` | `+0.03 ± 0.02` | `-0.01 ± 0.03` | `+0.03 ± 0.02` | `4.82 ± 0.02` | `11.04 ± 0.11` | `32.64 ± 0.45` |

- **Real trapezoids confirm `H4` and `H6`:** On `KM ARI`, real broadcast polygons (`0.226` / `0.173`) land near worst-case symmetric edge (`0.209` / `0.183`) and far below matched random (`0.380` / `0.370`). GMM entropy *drops* (`dH = -0.063` / `-0.138`) with weak/inverted `AUROC(H)` (`0.569` / `0.477`), whereas `dM_min` (`0.698` / `0.667`) and `missing_count` (`0.748` / `0.710`) maintain separation.
- **Period 2 `dy_world` vs. oriented `dy` insight:** Because the near sideline (`y < 0`) loses `52.02%` of players vs. `32.92%` far (`y ≥ 0`), the true centroid drifts sharply away from the camera (**`dy_world = +3.26 ± 0.10 m`**). Attacking-direction normalization rotates Period 2 `-x` teams by `180°`, hiding this systematic camera bias in oriented `dy` (`-0.04 ± 0.05 m`) even while `||Δc||₂` p95 spikes to **`20.80 ± 0.17 m`** (`1.87×` random, `1.39×` symmetric edge).
- **Methodological caveat (panning anticipation):** Uncoupled cross-match polygon replay produces higher dropout (`42.45%`) than SkillCorner's native camera-present rate (`25.13%–38.69%`), because random pairing omits human/operator framing anticipation (and `32%` missing-ball frames in `G3` fall back to team centroid `x`).

### 4.8 Non-destructive missing-position imputation baselines (Phases 9–9.5)

Sources: [`src/tactiq/imputation/baselines.py`](../src/tactiq/imputation/baselines.py), [`reports/phase9_imputation_eval.json`](../reports/phase9_imputation_eval.json), and [`fig6_imputation_recovery_vs_provenance.png`](../reports/figures/phase9/fig6_imputation_recovery_vs_provenance.png).

We implemented three transparent, read-only reconstruction baselines that leave every `OBSERVED` coordinate untouched and record explicit `EstimateSource` provenance tags: `temporal_linear_interpolation` (internal same-period gaps `≤ 2.0 s`, `INTERPOLATED`), `constant_velocity_extrapolation` (forward same-period gaps `≤ 1.5 s`, velocity baseline `≤ 0.5 s`, `EXTRAPOLATED`), and `role_template_fallback` (frozen `G1+G2` 10-role Hungarian offsets around the observed centroid `c_obs`, `MODEL_ESTIMATED`). Evaluated on full continuous `25 Hz` Metrica `G3` EPTS (`seed=42`) across `rand_20` (short ~`0.05 s` optical flickers), `edge_18m` (multi-second wide excursions), and a contiguous `10 Hz` SkillCorner `camera_polygon` panning sequence (`2.5`-frame step). `AUC_post` measures `AUROC(missing_count)` after imputation hides missingness; `AUC_raw` retains `EstimateSource` provenance. *(Caveat: `role_template_fallback` uses an oracle clean-reference eligibility mask to avoid guessing bench players — an optimistic upper bound for template filling.)*

**`rand_20` (full-match drop `20.00%`; short ~`0.05 s` i.i.d. flickers):**

| Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `dM_min` (`full / shape`) | `AUC_post / raw` (`full`) | `\|\|Δc\|\|₂` / `p95` (m) | `dy_world` (m) | Flip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unimputed` | `0.0` | `0.615 / 0.610` | `0.392 / 0.374` | `4.12 / 3.94` | `0.734 / 0.734` | `2.61 / 6.45` | `-0.01` | `18.67` |
| `linear_interp` | `100.0` | **`0.998 / 1.000`** | **`0.999 / 1.000`** | `2.67 / 2.49` | `0.500 / 0.850` | `0.00 / 0.00` | `+0.00` | **`0.00`** |
| `const_vel` | `100.0` | **`0.997 / 1.000`** | **`0.998 / 1.000`** | `2.67 / 2.49` | `0.500 / 0.559` | `0.00 / 0.00` | `+0.00` | **`0.01`** |
| `role_template` | `100.0` | **`-0.001`** / `0.608` | `-0.002 / 0.441` | **`83.46`** / `2.37` | `0.500 / 0.508` | `2.52 / 6.61` | `-0.04` | `28.51` |

**`edge_18m` (full-match drop `32.64%`; multi-second wide excursions):**

| Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `dM_min` (`full / shape`) | `AUC_post / raw` (`full`) | `\|\|Δc\|\|₂` / `p95` (m) | `dy_world` (m) | Flip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unimputed` | `0.0` | `0.303 / 0.287` | `0.061 / 0.139` | `5.67 / 5.35` | `0.802 / 0.802` | `5.46 / 12.48` | `+0.26` | `37.91` |
| `linear_interp` | `0.7` | `0.306 / 0.290` | `0.064 / 0.139` | `5.64 / 5.32` | `0.803 / 0.800` | `5.42 / 12.42` | `+0.26` | `37.76` |
| `const_vel` | `10.1` | **`0.349 / 0.334`** | `0.109 / 0.144` | `5.17 / 4.86` | **`0.815`** / `0.795` | **`4.97 / 11.87`** | `+0.26` | **`35.03`** |
| `role_template` | `100.0` | `0.372 / 0.424` | `0.306 / 0.213` | `5.92` / **`1.82`** | **`0.500`** / `0.742` | `5.36 / 12.40` | `+0.22` | **`51.49`** |

**Contiguous `10 Hz` SkillCorner `camera_polygon` (full-match drop `36.82%`):**

| Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `dM_min` (`full / shape`) | `AUC_post / raw` (`full`) | `\|\|Δc\|\|₂` / `p95` (m) | `dy_world` (m) | Flip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unimputed` | `0.0` | `0.254 / 0.199` | `0.208 / 0.168` | `5.41 / 5.30` | `0.749 / 0.749` | `8.32 / 20.12` | `+2.67` | `37.93` |
| `linear_interp` | `7.8` | `0.283 / 0.229` | `0.220 / 0.187` | `5.22 / 5.11` | `0.761 / 0.748` | `7.81 / 19.51` | `+2.56` | `35.64` |
| `const_vel` | `25.2` | **`0.357 / 0.315`** | **`0.284 / 0.246`** | `4.76 / 4.62` | **`0.792`** / `0.734` | **`6.52 / 17.66`** | **`+2.11`** | **`29.44`** |
| `role_template` | `94.9` | **`0.193`** / `0.259` | `0.198 / 0.122` | **`14.43`** / **`2.44`** | **`0.500`** / `0.646` | `8.19 / 20.04` | `+2.59` | **`55.66`** |

**Core `DEC-008` takeaway:** Bounded `constant_velocity_extrapolation` is the clear honest baseline on real broadcast panning — it fills `25.2%` of dropped player-frames, raises `KM ARI` (`+0.103 / +0.116`), cuts role flips (`-8.49 pp`), and preserves uncertainty monitoring (`AUC_post = 0.792` `full_raw`, `0.756` `shape_only`). Conversely, naive `role_template` filling destroys kinematics via teleport spikes (`dM_min = 83.46` on `rand_20`, `14.43` on `camera_polygon`), **artificially suppresses `shape_only` `dM_min` (`5.35 → 1.82` on `edge_18m`, `5.30 → 2.44` on `camera_polygon`)**, blinds `AUC_post` (`0.500`), fails to correct centroid bias, and worsens Hungarian role flips (`+13.6` to `+17.7 pp`). Separating `OBSERVED` from `EstimateSource` is therefore essential before passing imputed tracking to downstream models.

### 4.9 Domain-label validation on native SkillCorner `phases_of_play.csv` (Phases 10–10.5)

Sources: [`reports/phase10_skillcorner_phases.json`](../reports/phase10_skillcorner_phases.json) and [`fig7_phase_missingness_and_const_vel.png`](../reports/figures/phase10/fig7_phase_missingness_and_const_vel.png).

**Schema & evaluation pool:** Each match's `{id}_phases_of_play.csv` (`44` columns; `1996435`: `442` rows, `2015213`: `490`, `2017461`: `433`) contains non-overlapping half-open `[frame_start, frame_end)` intervals pairing 8 in-possession (`TIP`: `build_up`, `create`, `finish`, `direct`, `chaotic`, `set_play`, `transition`, `quick_break`) and 8 out-of-possession (`OTIP`: `high_block`, `medium_block`, `low_block`, `defending_direct`, `chaotic`, `defending_set_play`, `defending_transition`, `defending_quick_break`) phase labels. Evaluating strictly on `camera_present == True` frames at `1 Hz` (`step=10` at `10 Hz`) with exact per-match pitch dimensions (`106×68 m` for `2015213`) yields **`17,134`** finite team-frames (`1996435`: `6,106`, `2015213`: `5,714`, `2017461`: `5,316`). We strictly separate `detected_only` (`TrackingData`), bounded `const_vel` (`max_gap_s=1.5 s`), and SkillCorner's `EXTRAPOLATED` upper-bound reference.

**Zero-shot cluster-to-phase alignment (`G1+G2` Metrica `k=4` → SkillCorner `EXTRAPOLATED` ref):**

| Variant | Target | `n` | Labels | `NMI` (KM / GMM) | `ARI` (KM / GMM) | Purity (KM / GMM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `TIP` (8 phases) | `8,567` | `8` | `0.247 / 0.187` | `0.188 / 0.129` | `0.481 / 0.437` |
| `full_raw` | `OTIP` (8 phases) | `8,567` | `8` | `0.181 / 0.174` | `0.139 / 0.150` | `0.443 / 0.440` |
| `full_raw` | Combined `TIP+OTIP` | `17,134` | `15` | `0.245 / 0.221` | `0.144 / 0.131` | `0.328 / 0.316` |
| `full_raw` | **`TIP` vs `OTIP`** | `17,134` | `2` | `0.135 / 0.141` | `0.115 / 0.120` | **`0.707 / 0.692`** |
| `shape_only` | `TIP` (8 phases) | `8,567` | `8` | `0.253 / 0.124` | `0.186 / 0.083` | `0.480 / 0.410` |
| `shape_only` | `OTIP` (8 phases) | `8,567` | `8` | `0.211 / 0.128` | `0.167 / 0.084` | `0.460 / 0.406` |
| `shape_only` | Combined `TIP+OTIP` | `17,134` | `15` | `0.259 / 0.179` | `0.151 / 0.084` | `0.335 / 0.292` |
| `shape_only` | **`TIP` vs `OTIP`** | `17,134` | `2` | `0.139 / 0.149` | `0.127 / 0.092` | **`0.699 / 0.679`** |

Unsupervised `k=4` shape clusters transfer zero-shot across leagues, providers, and sampling rates (`25 Hz → 10 Hz`) to capture macro possession/block state (`~70%` `TIP` vs `OTIP` purity vs `50%` chance), though not fine-grained 15-way tactical sub-phases.

**Native camera-exit missingness & bias across all 16 tactical phases (`2.6×` spread):**

| Poss | Phase | `n` | Missing % | Cov % (`≥3`) | `b_W` (m) | `b_L` (m) | `\|\|Δc\|\|₂` (m) | `p95` (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TIP` | `transition` | `356` | **`44.7`** | `88.2` | `-4.28` | `-15.34` | `9.26` | **`19.29`** |
| `OTIP` | `high_block` | `1,511` | **`41.0`** | `97.5` | `-5.58` | `-14.39` | `9.12` | `16.63` |
| `TIP` | `quick_break` | `137` | **`39.5`** | `98.5` | `-5.74` | **`-17.48`** | **`9.38`** | `17.14` |
| `OTIP` | `defending_transition` | `356` | `35.4` | `98.9` | `-4.90` | **`-17.52`** | `8.03` | `18.59` |
| `TIP` | `build_up` | `1,511` | `33.4` | `99.3` | `-5.29` | `-14.40` | `7.93` | `15.55` |
| `TIP` | `finish` | `1,810` | `31.4` | `99.2` | `-3.38` | `-13.99` | `6.84` | `15.16` |
| `TIP` | `direct` | `341` | `30.3` | `96.5` | `-5.11` | `-9.71` | `6.24` | `15.32` |
| `TIP` | `set_play` | `363` | `28.8` | `99.2` | `-3.89` | `-11.72` | `5.03` | `10.81` |
| `OTIP` | `defending_quick_break` | `137` | `27.1` | `99.3` | `-5.55` | `-15.80` | `6.58` | `15.09` |
| `OTIP` | `chaotic` | `954` | `26.3` | `99.0` | `-3.51` | `-9.31` | `4.99` | `12.12` |
| `TIP` | `create` | `3,096` | `25.2` | `99.3` | `-3.81` | `-8.16` | `5.23` | `13.27` |
| `OTIP` | `defending_direct` | `341` | `25.0` | `98.5` | `-2.71` | `-9.11` | `5.25` | `13.96` |
| `TIP` | `chaotic` | `954` | `23.9` | `98.6` | `-3.09` | `-8.09` | `4.35` | `10.70` |
| `OTIP` | `medium_block` | `3,096` | `23.7` | `98.0` | `-2.89` | `-5.95` | `4.10` | `11.01` |
| `OTIP` | `defending_set_play` | `363` | **`17.9`** | `99.7` | `-1.73` | `-4.59` | **`2.14`** | `7.17` |
| `OTIP` | `low_block` | `1,810` | **`17.0`** | `99.6` | `-2.24` | `-7.80` | `3.51` | `11.19` |

Broadcast camera missingness is strongly **tactically non-random**: stretched, high-tempo phases (`transition`, `high_block`, `quick_break`, `defending_transition`) lose `35.4%–44.7%` of players with `-14.4` to `-17.5 m` trimmed length shrinkage, whereas compact phases (`low_block`, `defending_set_play`) lose only `17.0%–17.9%`.

**`detected_only` vs. `const_vel` (`1.5 s`) vs. `EXTRAPOLATED` reference (pooled 3 matches):**

| Method | Fill % | Variant | Cov % | `KM ARI` | `GMM ARI` | `dM_min` | `AUC_post` | `AUC_raw` | `AUC_dM` | `\|\|Δc\|\|₂` (m) | `p95` (m) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `detected_only` | `0.0` | `full_raw` | `95.8` | `0.388` | `0.312` | `5.30` | `0.743` | `0.743` | `0.684` | `5.66` | `14.34` |
| `detected_only` | `0.0` | `shape_only` | `96.3` | `0.315` | `0.235` | `5.11` | `0.709` | `0.709` | `0.663` | `5.66` | `14.34` |
| `const_vel` (`1.5 s`) | `18.8` | `full_raw` | **`97.5`** | **`0.474`** | **`0.379`** | `4.85` | **`0.772`** | `0.738` | **`0.704`** | **`4.86`** | **`13.47`** |
| `const_vel` (`1.5 s`) | `18.8` | `shape_only` | **`97.8`** | **`0.419`** | **`0.294`** | `4.64` | **`0.741`** | `0.705` | **`0.681`** | **`4.86`** | **`13.47`** |

Bounded `const_vel` reproduces Phase 9's synthetic replay gains directly on **native** broadcast gaps (`KM ARI +0.086 / +0.104`, `||Δc||₂ -0.80 m`) while keeping `AUC_post` (`0.772 / 0.741`) and `AUC_dM` (`0.704 / 0.681`) elevated. *Explicit caveats:* the `EXTRAPOLATED` reference is provider-estimated, not independently verified ground truth, and `phases_of_play.csv` labels are SkillCorner Game Intelligence annotations rather than raw observations.

## 5. Limitations & Epistemic Distinctions

- **Small sample & single source:** Only 3 anonymized Metrica matches (`21,090` 1 Hz rows); Phase 7 adds 5-seed degradation-masking CIs on `G1+G2 → G3`, but match-sampling variance, model-initialization variance, multi-competition generalization, and real broadcast CV detections remain open.
- **Inferred metadata & states:** Goalkeeper identities, attacking directions (`inferred_gk`), substitution boundaries, and `PlayState` labels (`ACTIVE_ESTIMATED`) are derived heuristics—not ground-truth annotations.
- **Observed patterns vs confirmed mechanisms:** Nonuniform stoppage-clustered ball missingness (`32–41%`) is not conclusively proven MNAR from CSV/EPTS files alone; complete recorded player spans are not independently verified positional ground truth; `y=±0.05` hits and 1-frame overlaps in Games 1–2 are undocumented export behaviors absent in Game 3.
- **Synthetic noise model:** Additive i.i.d. Gaussian noise lacks temporal correlation characteristic of real trackers/broadcast homography jitter.
- **Scope:** Classical baselines only; no neural networks, imputation models, or formal tactical label validation yet. Primary-literature review remains open before any novelty claim.

## 6. Next Steps

1. Expand literature review on uncertainty-aware clustering, OOD detection under structured missingness, and broadcast sports tracking.
2. Add multi-seed confidence intervals and temporally correlated / real broadcast-visibility masks (e.g., SkillCorner Open Data).
3. Test combined detectors (e.g., `H` + `dM_min` + `missing_count`) and position-level temporal smoothing/imputation baselines before advancing to sequence or deep models.
