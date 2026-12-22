# Uncertainty-Aware Tactical Pattern Discovery Under Partial Observability: A Classical Baseline Study on Football Tracking Data

> **Status:** Early research draft skeleton (Phases 0–5.5 complete on 3 Metrica Sports matches). Primary-literature review and multi-competition validation remain open. All numbers below come directly from verified repository outputs.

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

## 5. Limitations & Epistemic Distinctions

- **Small sample & single source:** Only 3 anonymized Metrica matches (`21,090` 1 Hz rows) with a single seed (`42`) in Phases 4.5–5; no multi-competition generalization, bootstrap CIs, or real broadcast CV detections yet.
- **Inferred metadata & states:** Goalkeeper identities, attacking directions (`inferred_gk`), substitution boundaries, and `PlayState` labels (`ACTIVE_ESTIMATED`) are derived heuristics—not ground-truth annotations.
- **Observed patterns vs confirmed mechanisms:** Nonuniform stoppage-clustered ball missingness (`32–41%`) is not conclusively proven MNAR from CSV/EPTS files alone; complete recorded player spans are not independently verified positional ground truth; `y=±0.05` hits and 1-frame overlaps in Games 1–2 are undocumented export behaviors absent in Game 3.
- **Synthetic noise model:** Additive i.i.d. Gaussian noise lacks temporal correlation characteristic of real trackers/broadcast homography jitter.
- **Scope:** Classical baselines only; no neural networks, imputation models, or formal tactical label validation yet. Primary-literature review remains open before any novelty claim.

## 6. Next Steps

1. Expand literature review on uncertainty-aware clustering, OOD detection under structured missingness, and broadcast sports tracking.
2. Add multi-seed confidence intervals and temporally correlated / real broadcast-visibility masks (e.g., SkillCorner Open Data).
3. Test combined detectors (e.g., `H` + `dM_min` + `missing_count`) and position-level temporal smoothing/imputation baselines before advancing to sequence or deep models.
