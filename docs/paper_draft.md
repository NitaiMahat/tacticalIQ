# Uncertainty-Aware Tactical Pattern Discovery Under Partial Observability: A Provenance-Preserving Benchmark on Football Tracking Data

> **Status:** **Phases 0–16E (Stage 3 Broadcast CV Complete, `14` verified 300-dpi figures `fig1–fig14`)** — `23` tracking matches across `3` schemas (`3` Metrica Sports `25 Hz` CSV/EPTS + all `20/20` MIT-licensed SkillCorner Open Data `10 Hz` A-League matches), `1` real `30.0 s` (`750`-frame, `1080p`) Bundesliga broadcast clip processed end-to-end into TactIQ plus a clearly labeled synthetic cut/replay stress test (`600` frames, `24.0 s`), `14` verified 300-dpi figures (`fig1–fig14`), and `7` web-verified primary citations ([`docs/literature_review.md`](literature_review.md)). All metrics below come directly from verified repository outputs.

## Abstract

Tactical pattern discovery from broadcast football tracking must contend with incomplete player visibility, perspective truncation, and localization noise. We present a provenance-preserving (`DEC-008`) classical benchmark across `23` matches and `3` schemas: `3` Metrica Sports `25 Hz` matches (legacy CSV and FIFA EPTS; `21,090` `1 Hz` active team-frames) and `20/20` SkillCorner Open Data `10 Hz` A-League matches (`118,794` camera-present team-frames). Evaluating Leave-One-Match-Out clustering (`k = 4`), cross-schema masking, Hungarian role matching, imputation baselines, and native `phases_of_play` labels yields four findings. First, native broadcast missingness is **tactically non-random**, spanning **`3.34×`** from `OTIP high_block` (`45.4 ± 2.9%`) to `OTIP defending_set_play` (`13.6 ± 2.7%`; `TIP transition / OTIP low_block = 2.60 ± 0.32×`), with near-side > far-side dropout in `19/20` matches (`+3.25 ± 0.85 pp`). Second, replaying `102,919` real polygons onto Metrica Game 3 produces hidden **`+3.26 ± 0.10 m`** `dy_world` centroid drift (masked by Period 2 flipping) and `20.80 m` `p95` error. Third, entropy fails under edge dropout (`AUROC = 0.364–0.502`), whereas Mahalanobis distance (`0.762–0.770`) and `missing_count` (`0.801–0.812`) excel; on-manifold noise reverses this ranking. Fourth, bounded `const_vel (1.5 s)` improves **`20/20`** matches (`+0.086 ± 0.005` `full_raw` `KM ARI`, `-0.83 ± 0.05 m` `‖Δc‖₂`) while keeping monitors active (`AUC_post = 0.771`, `AUC_dM = 0.693`), whereas naive `role_template` filling blinds `AUC_post` (`0.500`).

## 1. Introduction

Modern football analytics increasingly relies on broadcast-derived tracking data rather than expensive fixed-stadium optical systems. Unlike full-pitch optical feeds, single-camera broadcasts only observe the subset of players inside a dynamic, Pan-Tilt-Zoom perspective frustum. Players exit the frame during transitions, high presses, and wide attacks; camera cuts produce multi-second blind spots; and localization pipelines inject temporally correlated drift or silently overwrite missing observations with extrapolated coordinates.

When partial observability is treated silently as complete data, downstream tactical models break in two distinct ways. First, **geometric and semantic bias**: dropping edge or near-side players shrinks team width and length, shifts team centroids away from the camera, flips Hungarian role assignments among players who were never missing, and under-observes stretched tactical phases far more heavily than compact low blocks. Second, **uncertainty blindness**: off-manifold feature shifts push standard probabilistic clusterers into overconfident wrong regions, while naive imputation hides missingness counts and artificially suppresses out-of-distribution (OOD) scores.

**Central research question:** *Can recurring team-level tactical patterns be automatically discovered from spatiotemporal football tracking data, and how reliably can these patterns—and errors in their assignment—be detected when observations are incomplete, noisy, or partially imputed?*

**Key contributions:**

1. **Provenance-preserving multi-schema core (`DEC-008`):** A read-only dense NumPy representation unifying legacy CSV (`Metrica G1–G2`), FIFA EPTS (`Metrica G3`), and `10 Hz` broadcast JSONL (`SkillCorner`) while strictly separating `ObservationStatus`, `ParticipationStatus`, and `EstimateSource` (`NONE`, `INTERPOLATED`, `EXTRAPOLATED`, `MODEL_ESTIMATED`).
2. **Controlled cross-schema & real-frustum distortion benchmark:** Quantifying how random dropout, symmetric touchline dropout, and **`102,919`** replayed real SkillCorner camera polygons distort K-Means/GMM states, centroid drift (`+3.26 ± 0.10 m` hidden `dy_world`), and Hungarian role stability (`37.9%–40.9%` flips), validated across masking seeds and model-initialization seeds.
3. **20-match native tactical-phase missingness & recovery audit:** Establishing match-level 95% Student-*t* confidence intervals across all `20/20` MIT-licensed SkillCorner A-League matches (`118,794` `1 Hz` team-frames), documenting the **`3.34×`** phase-missingness spread (`OTIP high_block` `45.4 ± 2.9%` vs. `defending_set_play` `13.6 ± 2.7%`) and **`19/20`** near-side extrapolation asymmetry (`+3.25 ± 0.85 pp`).
4. **Regime-dependent OOD & imputation-blindness evaluation:** Mapping when predictive entropy (`H`), minimum Mahalanobis distance (`dM_min`), and `missing_count` succeed or invert—and proving that bounded `const_vel (1.5 s)` universally improves **`20/20`** matches without blinding monitors, whereas naive `role_template` imputation collapses `AUC_post` to `0.500`.

## 2. Data & Schema Audit

Our `23`-match corpus spans `2` independent providers and `3` distinct tracking schemas, all SHA-256 verified against per-match `manifest.json` files and kept strictly gitignored:

**Metrica Sports Sample Data (3 matches, `25 Hz`, `105 × 68 m` normalized top-left):**
From [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data) (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`):

| Match | Format | Frames | Slots | Ball Missing | 1-fr Overlaps (`>11`) | `y = ±0.05` Hits | Co-located (`≤11`) | `ACTIVE_ESTIMATED` | 1 Hz Feature Rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Game 1 | Legacy CSV | `145,006` | `28` | `39.14%` (`56,755`) | `6` (`3 H / 3 A`) | `734` | `2,585 H / 820 A` | `57.98%` | `6,718` |
| Game 2 | Legacy CSV | `141,156` | `26` | `41.01%` (`57,884`) | `4` (`3 H / 1 A`) | `1,023` | `2,417 H / 448 A` | `58.39%` | `6,587` |
| Game 3 | FIFA EPTS + JSON | `143,761` | `35` | `32.22%` (`46,325`) | `0` | `0` (`y_min=-0.07787`) | `397 H / 1,360 A` | `67.77%` | `7,785` |

Notable verified Metrica quirks preserved non-destructively:

- Game 1 contains 1 zero `End Frame` sentinel (`KICK OFF`, row 0); Game 2 has raw label `'Player 26'` (internal space) and Period 2 first kickoff `KICK OFF-RETAKEN` (`f=67992`).
- Game 1 (`f=71279–71282`, `478.05 m/s`) and Game 2 (`f=67960–67964`, `181.94 m/s`) exhibit pre-kickoff Period 2 halftime transition jumps; Game 3 has no comparable jump (`max=47.47 m/s`).
- Game 3 EPTS remaps `22` positional pairs per line across `11` dynamic `<DataFormatSpecification>` blocks and adds `1,395` `CARRY` events (contributing alongside lower ball missingness to higher `ACTIVE_ESTIMATED` share).

**SkillCorner Open Data (20/20 matches, `10 Hz`, JSONL + `phases_of_play.csv`):**
From [SkillCorner/opendata](https://github.com/SkillCorner/opendata) (2024/2025 Australian A-League, commit `4340d274572876239c154c90bc507a9b3250a656`): all `20` matches pass LFS SHA-256 verification and yield **`118,794`** finite `1 Hz` camera-present team-frames across exact per-match pitch dimensions (`105×68 m` [`10`], `106×68 m` [`6`], `104×68 m` [`4`]). Every player observation carries an explicit `is_detected ∈ {True, False}` flag and authoritative `playing_time` interval, alongside `image_corners_projection` camera polygons and `44`-column `phases_of_play.csv` annotations (`8` `TIP` + `8` `OTIP` labels).

**Licensing caveats:** The official Metrica repository contains **no formal `LICENSE` file** (README requests responsible use and attribution; commercial/redistribution terms unspecified). SkillCorner Open Data is distributed under the **MIT License** (copyright notice & attribution required).

## 3. Methodology

- **Representation (`DEC-008`):** Read-only dense NumPy core (`player_xy [T, N, 2] float32`, `timestamps_s float64`, `frame_ids int32`, `periods uint8`, `uint8` statuses, `uint16` anomaly flags) plus separate `events_df`. SkillCorner provider-estimated coordinates, `camera_polygon [T, 4, 2]`, `camera_present [T]`, and `ball_z` live separately inside read-only `SkillCornerExtras`.
- **Coordinate frame & metrics (`src/tactiq/metrics/`):** Transformed in `float64` to `metric_center` (`x_m = (x - 0.5) L`, `y_m = (0.5 - y) W`; Metrica `105 × 68 m`, SkillCorner exact per-match dimensions). Outfield shape metrics exclude `inferred_gk`, deduplicate exact-coordinate pairs **only** when `raw_team_obs > 11`, and mask frames with `< min_players`. Kinematics use central differences strictly on contiguous same-period `OBSERVED` triples.
- **Quality & play-state filtering (`src/tactiq/quality/`):** Non-destructive flags mark `player_speed > 12 m/s`, `ball_speed > 45 m/s`, and `pre_kickoff_window` frames. A conservative event + `ball_obs_status` state machine estimates `ACTIVE_ESTIMATED`, `STOPPAGE_ESTIMATED`, `PRE_KICKOFF`, and `UNKNOWN`.
- **Features & LOMO clustering (`src/tactiq/features/`, `src/tactiq/discovery/`):** `1 Hz` (`step=25` at `25 Hz`, `step=10` at `10 Hz`) active-play, non-flagged rows using 8 features (`centroid_x`, `centroid_y` attacking-direction oriented, `width_trimmed` p5–p95, `length_trimmed` p5–p95, `spread`, `convex_hull_area`, `def_line_back4_mean`, `mean_team_speed`). Variants compare `full_raw` (8), `shape_only` (7, no speed), and `full_savgol` (8, Savitzky-Golay on `(vx, vy)`, `window=11` [`0.44 s`], `polyorder=2`). `StandardScaler` + K-Means + full-covariance GMM (`k=4`, `seed=42`) are fitted **strictly on training matches** across all 3 LOMO splits (`G1+G2→G3`, `G1+G3→G2`, `G2+G3→G1`).
- **Degradation & error detection (`src/tactiq/experiments/`, Phase 5):** Seeded operators run on compact `{t-r..t+r}` neighborhoods of `G3` (`min_players_eval=3`) under `rand_0/10/20/30`, `edge_26m/22m/18m` (`|y| > τ`), `noise_0.5/1.0/2.0m` (i.i.d. per frame), real camera-polygon replay, and AR(1) temporally correlated jitter. Binary error target: `is_error = (gmm_pred_degraded != gmm_pred_reference)`. Frame-level AUROC compares predictive entropy `H`, minimum GMM Mahalanobis distance `dM_min = min_c ||(x - μ_c) L_c||_2`, and `missing_count = max(0, 10 - n_observed)`.

## 4. Results

Results progress from controlled cross-schema Metrica ablations (`fig1–fig4`), to real broadcast camera-polygon replay (`fig5`), imputation vs. uncertainty provenance (`fig6`), native tactical-phase missingness across all `20` SkillCorner matches (`fig7`, `fig9`), and AR(1) noise / initialization robustness (`fig8`).

### 4.1 Controlled Metrica cross-schema ablations (`G1+G2 → G3`, `fig1–fig3`)

#### Leave-One-Match-Out (LOMO) stability (`k = 4`)

See [`fig3_lomo_stability.png`](../reports/figures/phase4/fig3_lomo_stability.png) and [`phase4_3match_results.json`](../reports/phase4_3match_results.json).

- `full_raw` and `full_savgol` achieve consistent K-Means silhouette across all 3 splits (`0.224→0.213` on `G1+G2→G3`, `0.222→0.233` on `G1+G3→G2`, `0.219→0.219` on `G2+G3→G1`).
- `shape_only` maintains K-Means silhouette (`0.234→0.235`, `0.226→0.205`, `0.232→0.213`) but exhibits lower GMM silhouette on `G1+G2→G3` (`0.121→0.129` vs `0.181→0.200` for `full_raw`).

#### Unseen cross-schema masking (`G1+G2 → degraded G3`)

See [`fig1_dropout_asymmetry.png`](../reports/figures/phase4/fig1_dropout_asymmetry.png) and [`fig2_entropy_vs_mahalanobis.png`](../reports/figures/phase4/fig2_entropy_vs_mahalanobis.png).

- **Zero-degradation identity:** `rand_0` yields `ARI=1.000`, `MAE=0.00`, `dH=+0.000`, `ddM=+0.00` across all 3 variants.
- **Edge vs random dropout (`H4`):** `edge_22m` (`22.0%` drop: `KM ARI=0.429`, `bias_W=-10.88 m`) degrades more severely than `rand_30` (`30.1%` drop: `0.479`, `-4.01 m`). At `edge_18m` (`32.8%`), `KM ARI` falls to `0.287–0.303`, `GMM ARI` to `0.061–0.139`, and `bias_W` to `-15.71 m`.
- **Position noise vs feature choice:** Under `noise_0.5 / 1.0 / 2.0 m`, `full_raw` collapses (`KM ARI=-0.001 / 0.000 / 0.000`; `MAE_S=8.91 / 19.81 / 41.81 m/s`). Vector Savitzky-Golay (`full_savgol`) cuts speed error ~4.3–6× (`1.46 / 4.04 / 9.77 m/s`), partially recovering `noise_0.5m` (`KM ARI=0.451`, `GMM ARI=0.536`) before collapsing at `1.0–2.0 m`. `shape_only` remains stable throughout (`KM ARI=0.940 / 0.885 / 0.779`; `GMM ARI=0.894 / 0.783 / 0.612`).
- **Entropy vs Mahalanobis shift (`H6`):** On `edge_18m`, mean GMM entropy *drops* (`dH=-0.103` `full_raw`/`full_savgol`, `-0.207` `shape_only`) while `dM_min` rises (`+2.88` to `+3.02`). On `full_raw` noise, entropy collapses to `0.000–0.001` (`dH≈-0.304`) while `dM_min` rises `+5.53 / +15.89 / +37.42`.

#### Frame-level GMM error-detection AUROC (`G1+G2 → degraded G3`)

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

#### Temporal smoothing baseline & composite uncertainty (`G1+G2 → G3`)

Source: [`reports/phase5_5_results.json`](../reports/phase5_5_results.json). Markov transition matrix `T` (Laplace `α = 1.0`) and composite detectors were fitted **strictly on `G1+G2`** (self-degraded with `seed=101/102`), never touching `G3` labels (`seed=42`). Sequences break across team, period, and gaps `> 2.0 s`.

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

### 4.2 Permutation-invariant Hungarian role matching & centroid bias (`fig4`)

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

### 4.3 Multi-seed degradation variance & 95% Student-*t* confidence intervals

Source: [`reports/phase7_multiseed_ci.json`](../reports/phase7_multiseed_ci.json). To verify that single-seed (`42`) headline gaps exceed stochastic masking variance, we evaluated `5` degradation seeds (`[42, 43, 44, 45, 46]`) on the exact frozen `G1+G2` models (`random_state=42`) and 10-role Hungarian template. Seed `42` reproduced prior phases verbatim (`max |diff| = 0.00e+00`). Deterministic touchline/edge conditions have zero seed variance (`det`).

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

**Headline separation (`edge_22m` vs `rand_30` 95% Student-*t* CI, `df = 4`):** `KM ARI` (`full_raw`: `0.429` vs `0.488 ± 0.006 [0.481, 0.495]`, `-10.1 SD`; `shape_only`: `0.416` vs `0.491 ± 0.006 [0.484, 0.498]`, `-13.2 SD`), `shape_only` `GMM ARI` (`0.171` vs `0.261 ± 0.005 [0.255, 0.268]`, `-17.1 SD`), role flips (`28.18%` vs `25.17 ± 0.20% [24.93, 25.42]`, `+15.3 SD`), `||Δc||₂` mean (`3.89` vs `3.55 ± 0.02 m`, `+15.3 SD`), and `||Δc||₂` p95 (`10.32` vs `8.18 ± 0.08 m`, `+25.3 SD`) all fall well outside seed variance. *Nuance:* on `full_raw` **GMM** ARI specifically, `edge_22m` (`0.238`) sits slightly above `rand_30` (`0.226 ± 0.007 [0.218, 0.234]`, `+1.9 SD`); at `edge_18m` (`32.8%` drop), `full_raw` GMM collapses to `0.061`. *(Note: these intervals measure masking-seed variance on fixed `G1+G2` models and one held-out match `G3`, not match-sampling or initialization variance; see Sections 4.6 and 4.7.)*

### 4.4 Real broadcast partial observability & camera-polygon replay (`fig5`)

Sources: [`reports/data_audit/skillcorner_audit.md`](../reports/data_audit/skillcorner_audit.md), [`reports/phase8_camera_polygon_replay.json`](../reports/phase8_camera_polygon_replay.json), and [`fig5_real_camera_polygon_replay.png`](../reports/figures/phase8/fig5_real_camera_polygon_replay.png).

**SkillCorner Open Data audit (initial 3 MIT-licensed A-League matches, commit `4340d274572876239c154c90bc507a9b3250a656`):**
We fetched 3 `10 Hz` broadcast-tracking matches (`1996435`: `105×68 m`, `2015213`: **`106×68 m`**, `2017461`: `105×68 m`) with LFS SHA-256 verification. Empirical GK period flips and `y_top_left > y_bottom_left` on `100%` of camera-present frames confirm direct alignment with `metric_center` (`origin="center"`, `+x` right, `+y` up). Three structural findings characterize real broadcast missingness:

- **Camera-cut trap:** `12.1%–18.3%` of *populated* tracking frames (`5,270–8,869` per match) lack `image_corners_projection` and are `98.85%–99.97%` extrapolated (replays/cuts), inflating naive extrapolation rates from `25.13%–38.69%` to `34.20%–48.84%`.
- **High native missingness during play:** Even restricted to `camera_present` frames, **`74.1%–93.7%`** of team-frames have `< 10` detected outfield players (mean `6.52–8.00`), with gap lengths median `3.3–4.1 s`, p95 `20.5–23.8 s`, max `128.5–210.0 s` inside `playing_time`. Ball in-period is `18.96%–30.88%` missing, `14.59%–19.89%` extrapolated, and `54.53%–61.14%` detected.
- **Perspective-trapezoid asymmetry:** The broadcast frustum is far narrower in the foreground (`bottom = 14.2–23.5 m` vs. `top = 63.6–70.6 m`), creating a consistent near-side (`y < 0`) vs. far-side (`y ≥ 0`) extrapolation gap (`+1.75` to `+2.95 pp` across all 3 matches).

**`SkillCornerExtras` adapter & real polygon replay (`G1+G2 → unseen G3 EPTS`):**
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

### 4.5 Non-destructive missing-position imputation baselines (`fig6`)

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

### 4.6 Native tactical phases & 20-match confidence intervals (`fig7`, `fig9`)

Sources: [`reports/phase10_skillcorner_phases.json`](../reports/phase10_skillcorner_phases.json), [`fig7_phase_missingness_and_const_vel.png`](../reports/figures/phase10/fig7_phase_missingness_and_const_vel.png), [`reports/phase13_skillcorner_20m.json`](../reports/phase13_skillcorner_20m.json), and [`fig9_skillcorner_20m_cis.png`](../reports/figures/phase13/fig9_skillcorner_20m_cis.png).

**Pilot `n = 3` matches (`phases_of_play.csv` schema & zero-shot transfer):**
Each match's `{id}_phases_of_play.csv` (`44` columns; `1996435`: `442` rows, `2015213`: `490`, `2017461`: `433`) contains non-overlapping half-open `[frame_start, frame_end)` intervals pairing 8 in-possession (`TIP`: `build_up`, `create`, `finish`, `direct`, `chaotic`, `set_play`, `transition`, `quick_break`) and 8 out-of-possession (`OTIP`: `high_block`, `medium_block`, `low_block`, `defending_direct`, `chaotic`, `defending_set_play`, `defending_transition`, `defending_quick_break`) labels. Restricting strictly to `camera_present == True` frames at `1 Hz` (`step=10`) with exact per-match pitch dimensions (`106×68 m` for `2015213`) yields **`17,134`** finite team-frames (`1996435`: `6,106`, `2015213`: `5,714`, `2017461`: `5,316`). We strictly separate `detected_only` (`TrackingData`), bounded `const_vel` (`max_gap_s=1.5 s`), and SkillCorner's `EXTRAPOLATED` upper-bound reference.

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

**Pilot `n = 3` native missingness & bias (`2.6×` spread):**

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

**Pilot `n = 3` `detected_only` vs. `const_vel` (`1.5 s`) vs. `EXTRAPOLATED` reference:**

| Method | Fill % | Variant | Cov % | `KM ARI` | `GMM ARI` | `dM_min` | `AUC_post` | `AUC_raw` | `AUC_dM` | `\|\|Δc\|\|₂` (m) | `p95` (m) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `detected_only` | `0.0` | `full_raw` | `95.8` | `0.388` | `0.312` | `5.30` | `0.743` | `0.743` | `0.684` | `5.66` | `14.34` |
| `detected_only` | `0.0` | `shape_only` | `96.3` | `0.315` | `0.235` | `5.11` | `0.709` | `0.709` | `0.663` | `5.66` | `14.34` |
| `const_vel` (`1.5 s`) | `18.8` | `full_raw` | **`97.5`** | **`0.474`** | **`0.379`** | `4.85` | **`0.772`** | `0.738` | **`0.704`** | **`4.86`** | **`13.47`** |
| `const_vel` (`1.5 s`) | `18.8` | `shape_only` | **`97.8`** | **`0.419`** | **`0.294`** | `4.64` | **`0.741`** | `0.705` | **`0.681`** | **`4.86`** | **`13.47`** |

**Full `n = 20` SkillCorner corpus & match-level 95% Student-*t* CIs (`df = 19`):**
Scaling from `n = 3` to **all `20/20` verified matches** (`0` skipped; **`118,794`** finite `1 Hz` camera-present team-frames; pitch dimensions: `105×68 m` [`10`], `106×68 m` [`6`], `104×68 m` [`4`]) confirms every pilot finding at match level:

- **Camera-cut trap:** `15.07 ± 0.98%` of populated frames (`99.70 ± 0.14%` extrapolated).
- **Camera-present native extrapolation:** `28.65 ± 2.31%` (`SD = 4.94%`).
- **Trapezoid widths:** `top = 61.85 ± 4.61 m` vs. `bottom = 18.99 ± 1.54 m`.
- **Near-side (`y < 0`) vs. far-side (`y ≥ 0`) asymmetry:** `30.20 ± 2.28%` vs. `26.95 ± 2.44%` (**`+3.25 ± 0.85 pp`**, **`19/20`** matches have `near > far`; single exception `2013725`: `-1.2 pp`).

| Metric | Phase 10 (`n = 3`) | Phase 13 (`n = 20`, `95% CI`) | Status |
| --- | ---: | ---: | --- |
| Per-match `TIP transition / OTIP low_block` ratio | `2.6×` (`44.7 / 17.0%`) | **`2.60 ± 0.32×`** (`39.9 / 16.4%`) | Confirmed |
| Most-missing phase | `TIP transition` (`44.7%`) | **`OTIP high_block` (`45.4 ± 2.9%`)** | Re-ranked (`n=20`) |
| Least-missing phase | `OTIP low_block` (`17.0%`) | **`OTIP defending_set_play` (`13.6 ± 2.7%`)** | Re-ranked (`n=20`) |
| Zero-shot `TIP vs OTIP` purity (`full_raw / shape`) | `0.707 / 0.699` | **`0.730 ± 0.011 / 0.726 ± 0.010`** | Strengthened |
| `const_vel` fill % (`max_gap_s=1.5 s`) | `18.8%` | **`18.34 ± 0.64%`** | Stable |
| `full_raw` `KM ARI`: `det → cv` (`Δ`) | `0.388 → 0.474` (`+0.086`) | `0.375 → 0.461` (**`+0.086 ± 0.005`**, **`20/20`**↑) | Universal |
| `shape_only` `KM ARI`: `det → cv` (`Δ`) | `0.315 → 0.419` (`+0.104`) | `0.298 → 0.398` (**`+0.100 ± 0.006`**, **`20/20`**↑) | Universal |
| Mean `‖Δc‖₂` (m): `det → cv` (`Δ`) | `5.66 → 4.86` (`-0.80`) | `5.93 → 5.10` (**`-0.83 ± 0.05`**, **`20/20`**↓) | Universal |
| `const_vel` `AUC_post / AUC_dM` (`full_raw`) | `0.772 / 0.704` | **`0.771 ± 0.015 / 0.693 ± 0.013`** | Confirmed |
| `const_vel` `AUC_post / AUC_dM` (`shape_only`) | `0.741 / 0.681` | **`0.734 ± 0.018 / 0.665 ± 0.014`** | Confirmed |

**All 16 `TIP`/`OTIP` phases (`n = 20` matches each, match-level `mean ± 95% Student-t CI`):**

| Poss | Phase | `n` Frames | Missing % | `b_L` (m) | `b_W` (m) | `\|\|Δc\|\|₂` (m) | `p95` (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OTIP` | `high_block` | `9,154` | **`45.4 ± 2.9`** | `-15.48 ± 1.18` | `-6.56` | **`9.97 ± 0.63`** | `17.07` |
| `TIP` | `transition` | `2,133` | **`39.9 ± 2.8`** | `-15.60 ± 1.21` | `-4.09` | `9.18 ± 0.62` | **`19.41`** |
| `TIP` | `quick_break` | `980` | `36.8 ± 2.2` | **`-16.41 ± 1.37`** | `-4.68` | `8.42 ± 0.59` | `16.07` |
| `TIP` | `build_up` | `9,154` | `35.0 ± 2.9` | `-14.98 ± 1.10` | `-6.24` | `8.43 ± 0.65` | `16.04` |
| `TIP` | `finish` | `13,571` | `32.9 ± 2.2` | `-14.28 ± 0.80` | `-4.11` | `7.23 ± 0.35` | `15.79` |
| `TIP` | `direct` | `2,179` | `32.5 ± 2.6` | `-10.83 ± 0.98` | `-5.20` | `6.83 ± 0.63` | `16.07` |
| `OTIP` | `defending_transition` | `2,133` | `31.9 ± 2.8` | **`-16.54 ± 1.41`** | `-4.47` | `7.53 ± 0.66` | `15.40` |
| `OTIP` | `chaotic` | `5,685` | `28.2 ± 2.1` | `-10.53 ± 0.71` | `-3.67` | `5.84 ± 0.42` | `14.86` |
| `OTIP` | `defending_direct` | `2,179` | `27.7 ± 2.3` | `-10.17 ± 1.01` | `-3.06` | `5.89 ± 0.55` | `14.67` |
| `OTIP` | `medium_block` | `23,345` | `26.9 ± 3.8` | `-6.47 ± 0.95` | `-3.49` | `4.73 ± 0.57` | `11.20` |
| `TIP` | `set_play` | `2,350` | `26.7 ± 2.7` | `-10.12 ± 0.95` | `-3.14` | `4.45 ± 0.46` | `9.90` |
| `TIP` | `create` | `23,345` | `26.6 ± 3.3` | `-8.47 ± 1.10` | `-4.54` | `5.70 ± 0.63` | `12.61` |
| `OTIP` | `defending_quick_break` | `980` | `24.8 ± 2.6` | `-12.34 ± 1.32` | `-4.97` | `5.63 ± 0.58` | `12.16` |
| `TIP` | `chaotic` | `5,685` | `24.6 ± 2.1` | `-9.66 ± 0.76` | `-3.07` | `4.95 ± 0.40` | `12.51` |
| `OTIP` | `low_block` | `13,571` | **`16.4 ± 2.4`** | `-7.43 ± 0.92` | `-2.22` | `3.41 ± 0.41` | `10.10` |
| `OTIP` | `defending_set_play` | `2,350` | **`13.6 ± 2.7`** | **`-2.65 ± 0.74`** | `-1.20` | **`1.59 ± 0.36`** | `6.12` |

At `n = 20`, every core finding replicates cleanly: the extreme-phase spread widens to **`3.34×`** (`OTIP high_block 45.4%` vs `OTIP defending_set_play 13.6%`), `TIP transition / OTIP low_block` locks at **`2.60 ± 0.32×`**, `const_vel (1.5 s)` improves **both** `KM ARI` and `GMM ARI` on **`20/20` matches** for both `full_raw` and `shape_only`, and zero-shot `TIP vs OTIP` purity rises to **`73.0%`**. *Explicit caveats:* the `EXTRAPOLATED` reference is provider-estimated (not optical ground truth), and `phases_of_play.csv` labels are SkillCorner Game Intelligence annotations rather than raw observations.

### 4.7 Temporally correlated AR(1) jitter & model-initialization variance (`fig8`)

Sources: [`reports/phase11_robustness_bundle.json`](../reports/phase11_robustness_bundle.json) and [`fig8_correlated_noise_and_init_var.png`](../reports/figures/phase11/fig8_correlated_noise_and_init_var.png).

**A. Temporally correlated jitter (`AR(1)`: $e_t = \rho e_{t-1} + \sqrt{1 - \rho^2}\,\varepsilon_t$, $\varepsilon_t \sim \mathcal{N}(0,\sigma^2)$, `n = 3` seeds `[42–44]`, full continuous `25 Hz` timeline, reset on period/frame breaks):**

| Variant | Condition | `KM ARI` | `GMM ARI` | `MAE_S` (m/s) | `H_deg` | `dM_min` | `AUROC(H)` | `AUROC(dM)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `σ=0.5, ρ=0.00` (i.i.d.) | `-0.000 ± 0.000` | `-0.000 ± 0.000` | `8.97 ± 0.01` | `0.001 ± 0.000` | `8.26 ± 0.01` | `0.501 ± 0.006` | `0.424 ± 0.004` |
| `full_raw` | `σ=0.5, ρ=0.90` | `0.084 ± 0.005` | `0.014 ± 0.000` | `3.02 ± 0.01` | `0.261 ± 0.004` | `3.66 ± 0.00` | `0.464 ± 0.004` | `0.523 ± 0.010` |
| `full_raw` | `σ=0.5, ρ=0.98` | **`0.678 ± 0.009`** | **`0.762 ± 0.006`** | **`0.91 ± 0.01`** | `0.367 ± 0.001` | `2.80 ± 0.00` | `0.840 ± 0.006` | `0.529 ± 0.005` |
| `full_raw` | `σ=1.0, ρ=0.00` (i.i.d.) | `0.000 ± 0.000` | `0.000 ± 0.000` | `19.94 ± 0.02` | `0.000 ± 0.000` | `18.68 ± 0.02` | `0.500 ± 0.001` | `0.461 ± 0.007` |
| `full_raw` | `σ=1.0, ρ=0.90` | `-0.002 ± 0.000` | `-0.000 ± 0.000` | `7.57 ± 0.02` | `0.003 ± 0.000` | `7.02 ± 0.02` | `0.534 ± 0.006` | `0.412 ± 0.008` |
| `full_raw` | `σ=1.0, ρ=0.98` | `0.137 ± 0.002` | `0.057 ± 0.004` | `2.65 ± 0.01` | `0.319 ± 0.003` | `3.49 ± 0.00` | `0.486 ± 0.005` | `0.530 ± 0.009` |
| `full_savgol` | `σ=0.5, ρ=0.00` (i.i.d.) | `0.446 ± 0.004` | `0.529 ± 0.012` | `1.46 ± 0.00` | `0.407 ± 0.001` | `3.00 ± 0.00` | `0.717 ± 0.007` | `0.531 ± 0.004` |
| `full_savgol` | `σ=0.5, ρ=0.90` | `0.516 ± 0.005` | `0.608 ± 0.001` | `1.30 ± 0.00` | `0.398 ± 0.004` | `2.94 ± 0.00` | `0.758 ± 0.005` | `0.532 ± 0.006` |
| `full_savgol` | `σ=0.5, ρ=0.98` | **`0.853 ± 0.005`** | **`0.889 ± 0.005`** | **`0.42 ± 0.00`** | `0.328 ± 0.001` | `2.68 ± 0.00` | `0.909 ± 0.003` | `0.514 ± 0.009` |
| `full_savgol` | `σ=1.0, ρ=0.00` (i.i.d.) | `0.006 ± 0.000` | `-0.011 ± 0.000` | `4.05 ± 0.01` | `0.112 ± 0.003` | `4.26 ± 0.00` | `0.519 ± 0.007` | `0.469 ± 0.008` |
| `full_savgol` | `σ=1.0, ρ=0.90` | `0.025 ± 0.001` | `-0.011 ± 0.000` | `3.64 ± 0.01` | `0.162 ± 0.003` | `4.01 ± 0.00` | `0.487 ± 0.003` | `0.492 ± 0.011` |
| `full_savgol` | `σ=1.0, ρ=0.98` | `0.522 ± 0.011` | `0.598 ± 0.006` | `1.25 ± 0.00` | `0.398 ± 0.003` | `2.94 ± 0.00` | `0.766 ± 0.007` | `0.519 ± 0.003` |
| `shape_only` | `σ=0.5, ρ=0.00 / 0.90 / 0.98` | `0.945 / 0.947 / 0.946` | `0.893 / 0.897 / 0.894` | `n/a` | `0.373` | `2.50` | `0.907 / 0.906 / 0.907` | `0.470 / 0.489 / 0.486` |
| `shape_only` | `σ=1.0, ρ=0.00 / 0.90 / 0.98` | `0.890 / 0.893 / 0.892` | `0.797 / 0.795 / 0.796` | `n/a` | `0.373–0.374` | `2.52` | `0.869 / 0.875 / 0.871` | `0.483 / 0.485 / 0.484` |

Temporal correlation substantially dampens finite-difference amplification (consistent with $\sqrt{1-\rho^2}$ scaling): at `σ=0.5 m`, `ρ=0.98` cuts `full_raw` `MAE_S` nearly `10×` (`8.97 → 0.91 m/s`) and rescues `KM ARI` from `-0.000` to `0.678` (`full_savgol`: `0.853`). At `σ=1.0 m`, however, even smooth `ρ=0.98` drift leaves `full_raw` heavily degraded (`KM ARI = 0.137`, `MAE_S = 2.65 m/s`), reinforcing why Savitzky-Golay smoothing or `shape_only` features remain necessary.

**B. Model-initialization variance (`5` `G1+G2` train seeds `[42–46]`, fixed `mask_seed=42`):**

| Variant | Clean `G3` Sil (`KM / GMM`) | `KM ARI`: `edge_22m` vs `rand_30` (gap) | `GMM ARI`: `edge_22m` vs `rand_30` (gap) |
| --- | --- | --- | --- |
| `full_raw` | `0.213 ± 0.000 / 0.200 ± 0.000` | `0.429 ± 0.000` vs `0.479 ± 0.000` (`-0.050`, **`5/5`** edge<rand) | `0.242 ± 0.003` vs `0.224 ± 0.001` (`+0.018`, `0/5` edge<rand) |
| `shape_only` | `0.234 ± 0.001 / 0.146 ± 0.039` | `0.415 ± 0.001` vs `0.479 ± 0.002` (`-0.064`, **`5/5`** edge<rand) | `0.191 ± 0.046` vs `0.258 ± 0.003` (`-0.067 ± 0.043`, **`4/5`** edge<rand) |

The `edge_22m < rand_30` `KM ARI` gap holds on **`5/5`** initialization seeds for both variants with negligible init variance (`SD ≤ 0.002`). `shape_only` GMM exhibits notable EM initialization sensitivity (`clean sil SD = 0.039`, `edge_22m SD = 0.046`, `4/5` edge<rand), while `full_raw` GMM reproduces the `edge_22m` nuance consistently (`0/5` edge<rand; collapses at `edge_18m` to `0.061`).

### 4.8 Targeted `> 1.5 s` masked temporal modeling & linear ablation (`fig10`)

Sources: [`src/tactiq/imputation/temporal_model.py`](../src/tactiq/imputation/temporal_model.py), [`reports/phase15_temporal_eval.json`](../reports/phase15_temporal_eval.json), [`reports/phase15_5_linear_ablation.json`](../reports/phase15_5_linear_ablation.json), and [`fig10_temporal_model_vs_const_vel.png`](../reports/figures/phase15/fig10_temporal_model_vs_const_vel.png).

Bounded `const_vel (1.5 s)` leaves multi-second (`> 1.5 s`) camera exits untouched (`~82%` of native SkillCorner gaps). Using a strictly leak-free deterministic **`14 / 3 / 3` match-level SkillCorner split** (`seed=42`, zero `EXTRAPOLATED` inputs), we trained a lightweight **pure NumPy heteroscedastic masked temporal MLP** (`30-D → 64 → 64 → 4`, tanh, Adam + cosine LR + early stopping + lateral reflection augmentation; `X_train=(70,000, 30)`, `X_val=(12,000, 30)`, best epoch `41/45`, `val_nll=3.460`, `cal_scale=1.033`) predicting oriented player displacement `(μ_dx, μ_dy)` and predictive uncertainty `(σ_x, σ_y)` strictly for `1.5 < h ≤ 15.0 s`. Crucially, collective context uses **paired common-observed teammates (`S_{0,t}`)** observed at both anchor `t_0` and target `t` to eliminate camera-pan composition shifts. Every `≤ 1.5 s` `const_vel` cell retains `EstimateSource.EXTRAPOLATED`, every `> 1.5 s` cell is tagged `EstimateSource.MODEL_ESTIMATED`, `OBSERVED` cells stay `NONE`, and `CONFIRMED_INACTIVE` slots are never filled.

**A. Held-out `OBSERVED`-only RMSE decomposition (`3` test matches, `n = 12,000`, `1.5–15.0 s`):**

| Model / Ablation | Overall RMSE (m) | `1.5–3.0 s` | `3.0–6.0 s` | `6.0–15.0 s` | Share of MLP Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zero_anchor` (`Δx = Δy = 0`) | `15.87` | `6.06` | `11.10` | `19.65` | `0.0%` |
| `damped_vel_only` (`τ(1-e^{-h/τ})v_0`, `τ=2.5 s`) | `14.37` | `3.37` | `8.54` | `18.34` | `16.3%` |
| `delta_c_only` (`Δc_{0,t}` common teammates) | **`8.22`** | `3.83` | `6.53` | `9.88` | **`83.8%`** |
| `linear_damped + Δc_{0,t}` (naive sum) | `9.41` | `4.43` | `7.68` | `11.25` | `70.7%` |
| **`const_vel + MLP`** (`30-D` heteroscedastic) | **`6.73`** | **`2.09`** | **`4.68`** | **`8.40`** | **`100.0%`** |

Two sharp mechanistic findings emerge: (1) **naive `linear_damped + Δc_{0,t}` (`9.41 m`) underperforms `delta_c_only` (`8.22 m`) at every horizon** because a player's exit velocity `v_0` correlates positively with collective team movement `Δc_{0,t}`, so summing them **double-counts team translation**; and (2) **paired `Δc_{0,t}` drives `83.8%` of total RMSE reduction** (`15.87 → 8.22 m`), while the MLP removes an additional `1.49 m` over `delta_c_only` (`2.68 m` over `linear_damped + Δc_{0,t}`, `-45%` at `1.5–3.0 s`) by learning relative velocity residuals and ball/position interactions. The MLP's heteroscedastic uncertainty also tracks error far better than horizon-only `sqrt(h)` scaling (`c_val=3.471`): **`r = 0.607`, `ρ = 0.673`** (`cov68: 0.699→0.720`, `cov90: 0.881→0.894`) vs. linear **`r = 0.431`, `ρ = 0.457`** (`cov68 = 0.725`, `cov90 = 0.892`).

**B. Downstream tactical & provenance comparison (`scope = gt_1p5s_frames`, Phase 15 + 15.5):**

| Testbed | Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `\|\|Δc\|\|₂` / `p95` (m) | `dy_world` (m) | Flip % | `AUC_post / raw / σ` (`full`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SkillCorner `3` held-out *(vs. `EXTRAPOLATED`)* | `unimputed` | `0.0` | `0.313 / 0.262` | `0.214 / 0.127` | `7.15 / 16.01` | `+0.04` | `40.13` | `0.652 / 0.652 / n/a` |
| SkillCorner `3` held-out | `const_vel (1.5 s)` | `17.8` | `0.371 / 0.339` | `0.241 / 0.147` | `6.37 / 14.89` | `+0.16` | `36.33` | `0.664 / 0.641 / n/a` |
| SkillCorner `3` held-out | `linear_damped + Δc` | `79.2` | `0.567 / 0.621` | `0.444 / 0.312` | `2.71 / 8.25` | `+0.01` | `14.86` | `0.552 / 0.613 / 0.634` |
| SkillCorner `3` held-out | **`const_vel + MLP`** | **`79.2`** | **`0.661 / 0.709`** | **`0.560 / 0.422`** | **`1.92 / 6.49`** | `+0.10` | **`11.33`** | `0.600 / 0.604` / **`0.680`** |
| Metrica G3 `camera_polygon` *(optical GT)* | `unimputed` | `0.0` | `0.142 / 0.091` | `0.119 / 0.096` | `10.15 / 21.01` | `+3.68` | `50.38` | `0.662 / 0.662 / n/a` |
| Metrica G3 `camera_polygon` | `const_vel (1.5 s)` | `24.4` | `0.199 / 0.160` | `0.146 / 0.128` | `8.52 / 18.97` | `+3.05` | `43.42` | `0.674 / 0.635 / n/a` |
| Metrica G3 `camera_polygon` | `linear_damped + Δc` | `88.0` | `0.424` / **`0.497`** | `0.336 / 0.327` | `3.00 / 8.52` | **`+0.55`** | `16.92` | `0.598 / 0.610 / 0.635` |
| Metrica G3 `camera_polygon` | **`const_vel + MLP`** | **`88.0`** | **`0.444`** / `0.492` | **`0.387 / 0.351`** | **`2.67 / 8.08`** | `+0.76` | **`15.01`** | `0.630 / 0.627` / **`0.689`** |
| Metrica G3 `edge_18m` *(optical GT)* | `unimputed` | `0.0` | `0.249 / 0.228` | `0.039 / 0.148` | `6.04 / 12.85` | `+0.27` | `42.43` | `0.764 / 0.764 / n/a` |
| Metrica G3 `edge_18m` | `const_vel (1.5 s)` | `10.1` | `0.293 / 0.272` | `0.073 / 0.150` | `5.53 / 12.42` | `+0.26` | `39.71` | `0.777 / 0.758 / n/a` |
| Metrica G3 `edge_18m` | `linear_damped + Δc` | `60.1` | `0.332 / 0.339` | `0.256 / 0.139` | `3.33 / 8.38` | `+0.25` | `22.29` | `0.672 / 0.655 / 0.672` |
| Metrica G3 `edge_18m` | **`const_vel + MLP`** | **`60.1`** | **`0.388 / 0.397`** | **`0.342 / 0.165`** | **`2.79 / 7.41`** | `+0.23` | **`21.82`** | `0.763 / 0.715` / **`0.774`** |

**Collective translation vs. MLP nonlinearity:** Zero-parameter `linear_damped + Δc_{0,t}` captures **`67.6%`** of the `const_vel → MLP` `full_raw` `KM ARI` gain on SkillCorner (`0.371 → 0.567` vs. `0.661`), **`91.8%`** on zero-shot Metrica G3 `camera_polygon` (`0.199 → 0.424` vs. `0.444`, virtually tying on `shape_only` and cutting `dy_world` to `+0.55 m` vs. `+0.76 m`), and **`41.1%`** on `edge_18m` (`0.293 → 0.332` vs. `0.388`). The learned MLP delivers its clearest real advantages in three areas: (i) **pointwise accuracy without double-counting** (`6.73` vs. `9.41 m` on SkillCorner `OBSERVED`, `7.25` vs. `10.17 m` on G3 `edge_18m`, `8.14` vs. `9.85 m` on G3 `camera_polygon`), (ii) **tighter `GMM ARI` and wide-edge recovery** (`+0.116` SC, `+0.086` `edge_18m`, `+0.051` `camera_polygon`), and (iii) **state-aware uncertainty monitoring (`AUC_σ = miss + σ/10`)**, improving over `linear_damped + Δc_{0,t}` by `+0.046` (SC), `+0.054` (`camera_polygon`), and **`+0.102`** (`edge_18m`) while recovering the naive `AUC_post` drop caused by filling `60–88%` of missing cells.

### 4.9 End-to-end broadcast computer vision pipeline & real-video audit (`fig11–fig14`)

Sources: [`src/tactiq/loading/broadcast_cv.py`](../src/tactiq/loading/broadcast_cv.py), [`src/tactiq/loading/cv_postprocess.py`](../src/tactiq/loading/cv_postprocess.py), [`reports/phase16b_cv_audit.json`](../reports/phase16b_cv_audit.json), [`reports/phase16c_cv_downstream.json`](../reports/phase16c_cv_downstream.json), [`reports/phase16d_cv_audit.json`](../reports/phase16d_cv_audit.json), [`reports/phase16d_cv_downstream.json`](../reports/phase16d_cv_downstream.json), [`reports/phase16e_cv_audit.json`](../reports/phase16e_cv_audit.json), [`reports/phase16e_cv_downstream.json`](../reports/phase16e_cv_downstream.json), [`fig11_phase16b_cv_overlay_check.png`](../reports/figures/phase16/fig11_phase16b_cv_overlay_check.png), [`fig12_phase16c_cv_end_to_end.png`](../reports/figures/phase16/fig12_phase16c_cv_end_to_end.png), [`fig13_phase16d_before_after.png`](../reports/figures/phase16/fig13_phase16d_before_after.png), and [`fig14_phase16e_cut_stress_test.png`](../reports/figures/phase16/fig14_phase16e_cut_stress_test.png).

**Architecture & `DEC-008` provenance contract (Phase 16A):**
To keep the core `tactiq` package lightweight and independent of PyTorch/OpenCV, we introduced a zero-CV-dependency adapter (`load_broadcast_cv_clip`) mapping standardized per-frame CV JSON outputs into read-only `TrackingData` paired with **`BroadcastCVExtras`** (`15` frozen arrays mirroring `SkillCornerExtras`: `homography_matrix`, `homography_valid`, `reproj_error_m`, `reproj_error_px`, `homography_inliers`, `homography_flags`, `camera_present`, `camera_polygon`, `player_bbox_xyxy`, `player_det_conf`, `model_player_xy`, `player_estimate_source`, `ball_det_conf`, `model_ball_xy`, and `ball_estimate_source`). A per-frame `HomographyQualityFlag` bitmask (`NO_HOMOGRAPHY`, `DEGENERATE_DET`, `LOW_INLIERS`, `HIGH_REPROJ_ERROR`, `TEAM_UNRESOLVED`, `BALL_UNRESOLVED`) masks invalid projections out of `TrackingData.player_xy`. Only directly detected observations (`is_detected=True`) on valid homographies enter `TrackingData` (`OBSERVED`, `EstimateSource.NONE`); tracker-predicted or interpolated coordinates remain `NaN`/`MISSING` in `TrackingData` and are isolated inside `BroadcastCVExtras`. `ParticipationStatus` stays `UNKNOWN`, assumed pitch dimensions (`105 × 68 m`) are labeled `assumed`, and out-of-bounds projections are preserved unclipped.

**First real `30.0 s` broadcast clip (Phase 16B, `fig11`):**
Running on Apple Silicon (`mps`, `torch 2.16.0`, `cv2 5.1.0`, `ultralytics 8.4.254`), we processed a continuous `1920 × 1080`, `25.0 fps`, `750`-frame Bundesliga broadcast clip (`data/raw/video/sample_clip.mp4`, gitignored) in `53.4 s` using pretrained `yolo11n.pt` + built-in Ultralytics ByteTrack (`imgsz=1280`, `conf=0.20`). An automated frame-0 anchor homography (`H₀`, white-line Huber fitting + center-circle ellipse nonlinear refinement) achieved **`0.365 m`** center-circle radial RMSE (`2,030` inliers). Propagating `H_t` via pitch-plane Shi-Tomasi corners + forward-backward PyrLK (`FB < 1.5 px`, player boxes masked) maintained `750/750` valid frames (`inliers`: `min=90`, `med=170`, `max=449`; **frame-to-frame** median residual `0.164 px` / `0.0071 m`, `p95 = 0.336 px` / `0.0139 m` across frames `1–749`; note this reports frame-to-frame jitter, not cumulative absolute drift, which visual inspection confirms remains within a few pixels across `t = 0, 10, 20, 30 s` in `fig11`). Two-cluster CIELAB/HSV jersey K-Means (using lowest HSV saturation `S` rather than lightness `L` to avoid swapping bright neon-lime with white) cleanly separated `team_white` (`10.25/fr`), `team_lime` (`10.76/fr`), and `unknown` referees/goalkeeper/staff (`2.45/fr`, flagged `TEAM_UNRESOLVED`). All `17,588` player cells were directly `OBSERVED` (`EstimateSource.NONE`, `0` model-estimated, `0` extrapolated).

**Downstream metrics & ByteTrack fragmentation audit (Phase 16C, `fig12`):**
Feeding `sample_clip.json` directly through TactIQ yielded `750/750` valid `25 Hz` spatial frames (`team_white`: `W_trim = 45.47 m`, `L_trim = 33.58 m`, `spread = 18.10 m`, `convex_hull = 1,255.22 m²`; `team_lime`: `W_trim = 33.43 m`, `L_trim = 27.18 m`, `spread = 13.58 m`, `convex_hull = 769.88 m²`; attacking directions applied on an in-memory view only, labeled `inferred_gk`). Zero-shot projection onto the frozen Metrica `G1+G2` `k=4` baseline populated all `4` clusters (`full_raw`: `58/60` valid, `KM = {0:14, 1:10, 2:15, 3:19}`, **`dM_min med = 3.21`**, `p95 = 4.60`, `H = 0.418`; `shape_only`: `60/60` valid, `KM = {0:7, 1:18, 2:22, 3:13}`, **`dM_min med = 3.12`**, `p95 = 3.92`, `H = 0.283`). Crucially, auditing un-stitched ByteTrack IDs (`101` raw slots, `0` internal gaps `> 1.5 s`, `62` trailing dead ends) exposed a severe real-CV failure mode: **unguarded `const_vel` placed `1,958 / 2,333` (`83.9%`) fills onto trailing dead tracklet IDs, and unguarded `MLP` placed `15,579 / 15,579` (`100.0%`) fills onto dead IDs.** On a controlled `4.0 s` mask of the clip's longest continuous tracklet `trk_16` (`12.0–15.96 s`, zero CV training data), `const_vel` (`≤ 1.5 s`, `37 fr`) achieved `RMSE = 1.32 m` while `MLP` (`> 1.5 s`, `63 fr`) achieved **`4.58 m`** vs. zero-anchor `5.80 m` (with `σ_cal = 1.74 m`, under-covering this single out-of-distribution sprint).

**Re-ID tracklet stitching, dead-ID guard & `2×2` tiled ball detection (Phase 16D, `fig13`):**
We resolved both Phase 16C blockers without altering `sample_clip.json`: (i) deterministic Hungarian offline stitching (`stitch_tracklets`, enforcing strict non-overlap, team compatibility, kinematic sprint gates, and CIELAB/HSV appearance similarity) plus an explicit internal-gap-only boundary guard (`filter_imputation_to_internal_gaps`); and (ii) `2×2` overlapping tiled `yolo11n.pt` ball detection (`imgsz=1024`, `conf=0.14`, MPS) with cross-tile deduplication, size gating, data-driven static-FP rejection (`207` painted-spot FPs dropped), and DP kinematic ball linking (`≤ 42 m/s`), storing short internal `≤ 1.0 s` bridges strictly in `BroadcastCVExtras.model_ball_xy` (`INTERPOLATED`).

| Metric (`sample_clip.mp4`, `750` frames, `30.0 s`) | Phase 16B/C (Raw) | Phase 16D (`sample_clip_v2.json`) |
| --- | ---: | ---: |
| Player track slots (`white / lime / unknown`) | `101` (`48 / 35 / 18`) | **`55`** (`27 / 18 / 10`; `46` merges, `0` overlaps) |
| `const_vel` trailing dead-ID fills *(internal kept)* | `1,958` *(`375`)* | **`0`** *(`900`)* |
| `MLP` trailing dead-ID fills *(internal kept)* | `15,579` *(`0`)* | **`0`** *(`314`)* |
| Ball `OBSERVED` (`EstimateSource.NONE`) | `33 / 750` (`4.4%`) | **`487 / 750` (`64.9%`)** *(`med = 7.49`, `max = 35.19 m/s`)* |
| Ball sidecar `INTERPOLATED ≤ 1.0 s` (`model_ball_xy`) | `0` | **`234`** frames *(`96.1%` combined coverage)* |
| `BALL_UNRESOLVED` frames | `717 / 750` | **`263 / 750`** (`-63.3%`) |
| `TEAM_UNRESOLVED` frames | `748 / 750` | `748 / 750` *(refs/GK/staff visibly present)* |
| Zero-shot Metrica `G1+G2` `dM_min` med (`full / shape`) | `3.21 / 3.12` | **`3.21 / 3.12`** *(identical)* |

*Real-CV scope caveats:* Single continuous `30.0 s` clip with no camera cuts/replays yet; `18` tiny `< 1 s` flicker/duplicate tracklet fragments remain honestly preserved inside the `55` stitched slots; and `sample_clip.mp4` carries an assumed `105 × 68 m` pitch scale.

**Synthetic camera-cut, replay rejection & re-anchoring stress test (Phase 16E, `fig14`):**
Because no second multi-cut broadcast clip was present locally, we constructed a clearly labeled **synthetic** cut/replay stress test via [`scripts/build_phase16e_synthetic_clip.py`](../scripts/build_phase16e_synthetic_clip.py) (`600` frames, `24.0 s` at `25.0 fps`, gitignored `sample_clip_2_synthetic.mp4`): `3` tactical wide-angle segments (`0–149`, `225–374`, `450–599`; `450` fr) interleaved with `2` synthetic non-tactical segments (`150–224` 4× warm-graded close-up crop + studio banner; `375–449` heavily blurred dark replay block; `150` fr), yielding ground-truth cuts at `[150, 225, 375, 450]`. Extending `cv_postprocess.py` with pure-NumPy `detect_shot_boundaries` (HSV histogram correlation + luma delta) and `shot_ids` cut-gating inside `stitch_tracklets`, we ran the full cut-aware pipeline (`77.13 s` on MPS) with exact ground-truth evaluation (`fig14`):

- **Cut & replay detection:** Detected all `4` ground-truth cuts exactly (`[150, 225, 375, 450]`; exact & `±2` fr `P / R / F1 = 1.00 / 1.00 / 1.00`), and classified tactical vs. non-tactical shots at **`100.0%` accuracy** (`TP = 450`, `TN = 150`, `FP = 0`, `FN = 0`).
- **Cut-bounded stitching & dead-ID guard:** Collapsed `146 → 131` track slots (`15` merges, `0` overlaps) with **`0` slots spanning detected cuts** and **`0` slots spanning ground-truth cuts**. The dead-ID boundary guard reverted `2,994` trailing `const_vel` fills while keeping `362` internal fills.
- **Per-shot `H₀` re-anchoring & honest `NO_HOMOGRAPHY`:** Re-anchored cleanly at frames `[0, 279, 532]`, yielding `314/600 (52.3%)` valid homographies (`reproj_error_m med = 0.0202 m`, `p95 = 0.0383 m`, `px med = 0.210`) and `286/600` `NO_HOMOGRAPHY` frames (`150` rejected replay frames + `136` tactical frames—`54` in shot 2 and `82` in shot 4—honestly left unprojected while awaiting sufficient visible Hough pitch lines). Ball `OBSERVED` coverage reached `237/600 (39.5%)` (`BALL_UNRESOLVED = 363`, `TEAM_UNRESOLVED = 449`).

*Phase 16E scope caveats:* Because segments are synthetically spliced from a single match clip, this validates abrupt histogram/luma cuts, replay rejection, per-shot re-anchoring, and cut-gated stitching—not gradual dissolves, crowd cutaways, cross-match lighting variance, or a learned pitch-keypoint anchor model. Additionally, `zeroshot_shape_only` remained `{}` because `load_broadcast_cv_clip` keeps `inferred_attack_direction` unknown on short clips (`def_line_back4_mean = NaN`), preserving `DEC-008` epistemic honesty.

## 5. Consolidated Findings Matrix

| Core Claim | Exact Verified Metric | Dataset / Split | Figure |
| --- | --- | --- | --- |
| Structured edge dropout > random dropout (`H4`) | `edge_22m` (`22.0%`) vs `rand_30` (`30.1%`): `KM ARI` `0.429` vs `0.488 ± 0.006` (`-10.1 SD`, `5/5` init seeds); role flips `28.18%` vs `25.17 ± 0.20%` (`+15.3 SD`) | `G1+G2` CSV → `G3` EPTS | `fig1`, `fig4`, `fig8` |
| Perspective trapezoid creates hidden `dy_world` bias | Near `52.0%` vs far `32.9%` dropped; `dy_world = +3.26 ± 0.10 m` (vs oriented `dy = -0.04 m`); `\|\|Δc\|\|₂` p95 `20.80 m` (`1.87×` rand) | `102,919` SkillCorner polys → `G3` | `fig5` |
| Native broadcast missingness is tactically non-random (`2.6–3.3×`) | `OTIP high_block` `45.4 ± 2.9%` vs `OTIP defending_set_play` `13.6 ± 2.7%` (`3.34×`); `TIP transition / low_block = 2.60 ± 0.32×`; `19/20` near > far (`+3.25 ± 0.85 pp`) | `20` SkillCorner A-League (`118,794` rows) | `fig7`, `fig9` |
| Regime-dependent OOD & entropy miscalibration (`H6`) | `edge_18m`: `AUROC(H) = 0.364–0.502`, `dM_min = 0.762–0.770`, `miss = 0.801–0.812`; `shape_only` noise `0.5 m`: `H = 0.907`, `dM_min = 0.484` | `G1+G2` → `G3` EPTS | `fig2` |
| `const_vel` recovers panning without blinding monitors | `20/20` matches improved (`ΔKM ARI +0.086 ± 0.005` `full_raw`, `+0.100 ± 0.006` `shape_only`; `AUC_post 0.771 / 0.734`); `role_template` blinds `AUC_post` (`0.500`) | `G3` replay & `20` SkillCorner | `fig6`, `fig7`, `fig9` |
| Temporal noise correlation mitigates raw velocity collapse | `σ=0.5 m`: `full_raw` `MAE_S 8.97→0.91 m/s` (`KM ARI -0.000→0.678` at `ρ=0.98`); `σ=1.0 m, ρ=0.98` still collapses (`0.137`) | `G1+G2` → `G3` EPTS (`3` seeds) | `fig8` |

## 6. Related Work & Novelty Gap Matrix

See [`docs/literature_review.md`](literature_review.md) for full bibliographic details, summaries, and remaining `[PENDING EXTERNAL VERIFICATION]` queries (conformal shift detection, 3D calibration benchmarks, and pitch-control bias under missing players). All entries below were verified against primary arXiv/NeurIPS/IEEE sources.

| Research Area | Verified Primary Reference | Core Contribution | Gap / Relation to TactIQ |
| --- | --- | --- | --- |
| Role discovery / formations | Bialkowski et al. (2014), IEEE ICDM | Minimum-entropy role partitioning on complete tracking | Assumes complete pitch; TactIQ quantifies centroid drift & role flips under partial observability |
| Broadcast game-state reconstruction | Somers et al. (2024), CVPRW, `arXiv:2404.11335` | End-to-end broadcast CV tracking, calibration & GS-HOTA | Optimizes perception; TactIQ isolates downstream tactical-state bias & phase-dependent missingness |
| Broadcast homography uncertainty | Claasen & de Villiers (2023/2024), `arXiv:2311.10361` (BHITK); Magera et al. (2024/2025), WACV 2025, `arXiv:2412.01721` (BroadTrack) | Sequential Bayesian homography & PTZ tripod dynamics | Targets calibration error; TactIQ tests AR(1) correlated drift on kinematics & downstream clusters |
| OOD detection & shift uncertainty | Lee et al. (2018), NeurIPS, `arXiv:1807.03888`; Ovadia et al. (2019), NeurIPS, `arXiv:1906.02530` | Mahalanobis OOD score; shift degrades post-hoc calibration | TactIQ maps the regime split between `H`, `dM_min`, and `missing_count` under broadcast dropout |
| Multi-agent tracking imputation | Choi et al. (2024), `arXiv:2408.10878` (MIDAS) | Set-Transformer trajectory imputation for occluded sports | Optimizes pointwise error; TactIQ exposes imputation-induced `dM_min` suppression & `AUC_post` blindness |

**Tightened novelty statement:** TactIQ does **not** claim novel CV perception, OOD scoring formulas, or neural imputation architectures. Its defensible contribution is an **open, provenance-preserving (`DEC-008`) cross-schema benchmark** demonstrating (i) hidden asymmetric `dy_world` replay drift (`+3.26 ± 0.10 m`), `19/20` near-side extrapolation asymmetry (`+3.25 ± 0.85 pp`), and **`3.34×` max/min** (`TIP transition / OTIP low_block = 2.60 ± 0.32×`) tactically non-random broadcast missingness across all `20/20` SkillCorner A-League matches, (ii) regime-dependent failure of predictive entropy vs. Mahalanobis/missingness signals, and (iii) why bounded `const_vel (1.5 s)` universally improves `20/20` matches while preserving uncertainty monitoring, whereas naive template imputation silently suppresses OOD signals.

## 7. Limitations & Threats to Validity

- **Sample size & competition diversity:** `23` matches total across `2` sources (`3` anonymized Metrica CSV/EPTS matches, all `20` Australian A-League `10 Hz` SkillCorner matches across `104/105/106 × 68 m` pitches). Match-level 95% CIs cover one league (A-League); cross-league and European top-flight generalization remain open.
- **Provider-derived references & labels:** SkillCorner's `EXTRAPOLATED` upper-bound reference is model-estimated (not optical ground truth), and `phases_of_play.csv` are Game Intelligence annotations. Uncoupled cross-match polygon replay (`42.45%` drop) exceeds native SkillCorner camera-present rates (`28.65 ± 2.31%` mean across `n=20`) due to omitted operator panning anticipation.
- **Inferred heuristics:** Metrica goalkeeper identities, attacking directions (`inferred_gk`), substitution boundaries, and `PlayState` labels (`ACTIVE_ESTIMATED`) are derived heuristics — not ground-truth annotations.
- **Observed patterns vs. confirmed mechanisms:** Nonuniform Metrica ball missingness (`32%–41%`) is not conclusively proven MNAR from raw files alone; complete recorded player spans are not independently verified positional ground truth; `y=±0.05` clamping hits and 1-frame overlaps in Metrica Games 1–2 are undocumented legacy CSV export behaviors absent in Game 3 EPTS.
- **Synthetic noise & oracle template eligibility:** AR(1) noise is isotropic per player rather than shared camera-homography error across players; `role_template_fallback` used an oracle clean-reference eligibility mask (optimistic upper bound).
- **Remaining unverified literature items:** The `[PENDING EXTERNAL VERIFICATION]` items in [`docs/literature_review.md`](literature_review.md) (conformal shift detection, 3D calibration benchmarks, and pitch-control FOV bias) must be checked against primary metadata before camera-ready submission.

## 8. Conclusion & Future Work

Across `23` verified matches spanning `3` tracking schemas, we demonstrate that broadcast partial observability is neither uniform nor benign: it disproportionately deletes stretched high-block and transition phases (`3.34×` spread), introduces hidden near-side `dy_world` centroid drift masked by orientation flipping, breaks predictive entropy under edge truncation, and flips up to `40.9%` of still-observed role assignments. Crucially, provenance matters as much as reconstruction: bounded `const_vel (1.5 s)` universally recovers `20/20` SkillCorner matches while keeping downstream uncertainty monitors active, whereas naive `role_template` imputation hides missingness and blinds `AUC_post` (`0.500`).

**Stage 3 future work:**

1. **Targeted masked temporal modeling:** Bounded `const_vel (1.5 s)` already resolves `18.34 ± 0.64%` of native broadcast gaps cleanly; learned permutation-equivariant temporal imputers (e.g., MIDAS-style Set Transformers) should be benchmarked **only** on the multi-second (`> 1.5 s`) headroom that `const_vel` leaves unresolved, strictly retaining `EstimateSource` provenance and uncertainty monitoring.
2. **Shared homography drift & conformal monitoring:** Replace isotropic AR(1) jitter with shared camera-homography covariance parameterized from BHITK/BroadTrack-style estimators, and test conformal/density-ratio shift detectors alongside `H`, `dM_min`, and `missing_count`.
3. **Cross-league & broadcast CV expansion:** Complete the remaining `[PENDING EXTERNAL VERIFICATION]` citations in [`docs/literature_review.md`](literature_review.md), validate across additional competitions beyond the A-League, and connect an end-to-end broadcast CV pipeline (Stage 3) directly into the same `DEC-008` tracking contract.

## 9. Reproducibility Table (Phases 3–16E)

All commands run from the repository root using `.venv/bin/python`. Every figure and JSON path listed below was verified non-empty on disk (`2026-12-23`).

| Phase | Script Command | Seed(s) | Runtime (s) | Output JSON | Figure(s) |
| --- | --- | --- | ---: | --- | --- |
| 3 / 3.5 | `.venv/bin/python scripts/run_phase3_baseline.py` / `run_phase3_ablations.py` | `42` | stdout | *(printed tables)* | — |
| 4.5 | `.venv/bin/python scripts/run_phase4_3match_eval.py` + `plot_phase4_figures.py` | `42` | `253.87` | [`phase4_3match_results.json`](../reports/phase4_3match_results.json) | `fig1`, `fig2`, `fig3` |
| 5 | `.venv/bin/python scripts/run_phase5_ood_auroc.py` | `42` | `158.64` | [`phase5_ood_auroc.json`](../reports/phase5_ood_auroc.json) | — |
| 5.5 | `.venv/bin/python scripts/run_phase5_5_temporal_and_composite.py` | `train=101`, `test=42` | `80.67` | [`phase5_5_results.json`](../reports/phase5_5_results.json) | — |
| 6 / 6.5 | `.venv/bin/python scripts/run_phase6_roles.py` + `plot_phase6_figure.py` | `42` | `4.97` | [`phase6_role_bias_results.json`](../reports/phase6_role_bias_results.json) | `fig4` |
| 7 | `.venv/bin/python scripts/run_phase7_multiseed_ci.py` | `[42, 43, 44, 45, 46]` | `88.32` | [`phase7_multiseed_ci.json`](../reports/phase7_multiseed_ci.json) | — |
| 8.5 / 8.6 | `.venv/bin/python scripts/run_phase8_camera_polygon_replay.py` + `plot_phase8_figure.py` | `[42, 43, 44, 45, 46]` | `65.81` | [`phase8_camera_polygon_replay.json`](../reports/phase8_camera_polygon_replay.json) | `fig5` |
| 9 / 9.5 | `.venv/bin/python scripts/run_phase9_imputation_eval.py` + `plot_phase9_figure.py` | `42` | `244.38` | [`phase9_imputation_eval.json`](../reports/phase9_imputation_eval.json) | `fig6` |
| 10 / 10.5 | `.venv/bin/python scripts/run_phase10_skillcorner_phases.py` + `plot_phase10_figure.py` | `42` | `65.23` | [`phase10_skillcorner_phases.json`](../reports/phase10_skillcorner_phases.json) | `fig7` |
| 11 | `.venv/bin/python scripts/run_phase11_robustness_bundle.py` + `plot_phase11_figure.py` | noise `[42–44]`, init `[42–46]` | `140.80` | [`phase11_robustness_bundle.json`](../reports/phase11_robustness_bundle.json) | `fig8` |
| 13 | `.venv/bin/python scripts/run_phase13_skillcorner_20m.py` + `plot_phase13_figure.py` | `42` | `107.00` | [`phase13_skillcorner_20m.json`](../reports/phase13_skillcorner_20m.json) | `fig9` |
| 15 | `.venv/bin/python scripts/run_phase15_temporal_eval.py` + `plot_phase15_figure.py` | `42` | `183.60` | [`phase15_temporal_eval.json`](../reports/phase15_temporal_eval.json) | `fig10` |
| 15.5 | `PYTHONPATH=. .venv/bin/python scripts/run_phase15_5_linear_ablation.py` | `42` | `170.30` | [`phase15_5_linear_ablation.json`](../reports/phase15_5_linear_ablation.json) | — |
| 16A | `.venv/bin/python scripts/audit_broadcast_cv_clip.py --clip-json <json>` | — | CLI | *(contract + unit tests)* | — |
| 16B | `.venv/bin/python scripts/run_phase16b_cv_pipeline.py` + `audit_broadcast_cv_clip.py` | `42` | `53.40` | [`phase16b_cv_audit.json`](../reports/phase16b_cv_audit.json) | `fig11` |
| 16C | `.venv/bin/python scripts/run_phase16c_cv_downstream.py` + `plot_phase16c_figure.py` | `42` | `57.30` | [`phase16c_cv_downstream.json`](../reports/phase16c_cv_downstream.json) | `fig12` |
| 16D | `.venv/bin/python scripts/run_phase16d_cv_fixes.py` + `audit_broadcast_cv_clip.py` + `plot_phase16d_figure.py` | `42` | `86.78` | [`phase16d_cv_audit.json`](../reports/phase16d_cv_audit.json), [`phase16d_cv_downstream.json`](../reports/phase16d_cv_downstream.json) | `fig13` |
| 16E | `.venv/bin/python scripts/build_phase16e_synthetic_clip.py` + `run_phase16e_stress_test.py --video ... --gt-json ...` + `plot_phase16e_figure.py` | `42` | `77.13` | [`phase16e_cv_audit.json`](../reports/phase16e_cv_audit.json), [`phase16e_cv_downstream.json`](../reports/phase16e_cv_downstream.json) | `fig14` |
