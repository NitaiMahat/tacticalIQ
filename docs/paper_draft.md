# Uncertainty-Aware Tactical Pattern Discovery Under Partial Observability: A Provenance-Preserving Benchmark on Football Tracking Data

**Nitai Mahat**  
nitaimahat24@augustana.edu

---

## Abstract

Single-camera broadcast football tracking suffers from incomplete player visibility, perspective truncation, and localization noise, yet downstream tactical pipelines frequently treat missing or imputed observations as complete ground truth. This paper presents a provenance-preserving evaluation contract (DEC-008) and empirical benchmark spanning 23 tracking matches across three schemas—three Metrica Sports 25 Hz matches (legacy CSV and FIFA EPTS; 21,090 1 Hz active team-frames) and 20 MIT-licensed SkillCorner Open Data 10 Hz A-League matches (118,794 camera-present team-frames)—paired with an end-to-end broadcast computer vision (CV) audit on a 30.0 s (750-frame, 1080p) Bundesliga clip and a 24.0 s synthetic camera-cut stress test. Across leave-one-match-out clustering, real camera-polygon replay, Hungarian role matching, bounded imputation, and native tactical-phase annotations, three findings emerge. First, broadcast missingness is tactically non-random, spanning 3.34x from out-of-possession high block (45.4 ± 2.9%) to defending set play (13.6 ± 2.7%), while replaying 102,919 real frustums onto Metrica Game 3 induces +3.26 ± 0.10 m of hidden world-frame lateral drift masked by period orientation flips. Second, predictive entropy fails under edge truncation (AUROC = 0.364–0.502), whereas Mahalanobis distance (0.762–0.770) and missing-player count (0.801–0.812) detect assignment errors; on-manifold position noise reverses this ranking. Third, bounded constant-velocity extrapolation (1.5 s) improves 20 of 20 SkillCorner matches (+0.086 ± 0.005 full-feature K-Means ARI) without blinding monitors (AUC_post = 0.771), whereas unguarded temporal extrapolation hallucinates dead ByteTrack identities (83.9% constant-velocity, 100.0% MLP fills) on raw broadcast video. Generalization beyond one league and one real broadcast clip remains the primary limitation.

---

## Table of Contents

- [Abstract](#abstract)
- [List of Figures](#list-of-figures)
- [List of Tables](#list-of-tables)
- [1. Introduction](#1-introduction)
- [2. Related Work](#2-related-work)
- [3. Data, Provenance Contract, and Methodology](#3-data-provenance-contract-and-methodology)
  - [3.1 Datasets and Licensing](#31-datasets-and-licensing)
  - [3.2 The DEC-008 Provenance Contract](#32-the-dec-008-provenance-contract)
  - [3.3 Spatial Metrics, Quality Filtering, and LOMO Clustering](#33-spatial-metrics-quality-filtering-and-lomo-clustering)
  - [3.4 Imputation Baselines and Masked Temporal Modeling](#34-imputation-baselines-and-masked-temporal-modeling)
  - [3.5 Broadcast Computer Vision Pipeline](#35-broadcast-computer-vision-pipeline)
- [4. Empirical Results](#4-empirical-results)
  - [4.1 Controlled Metrica Cross-Schema Ablations](#41-controlled-metrica-cross-schema-ablations)
  - [4.2 Permutation-Invariant Hungarian Role Matching and Centroid Bias](#42-permutation-invariant-hungarian-role-matching-and-centroid-bias)
  - [4.3 Multi-Seed Degradation Variance](#43-multi-seed-degradation-variance)
  - [4.4 Real Broadcast Partial Observability and Camera-Polygon Replay](#44-real-broadcast-partial-observability-and-camera-polygon-replay)
  - [4.5 Non-Destructive Missing-Position Imputation Baselines](#45-non-destructive-missing-position-imputation-baselines)
  - [4.6 Native Tactical Phases and Twenty-Match Confidence Intervals](#46-native-tactical-phases-and-twenty-match-confidence-intervals)
  - [4.7 Temporally Correlated Noise and Model-Initialization Variance](#47-temporally-correlated-noise-and-model-initialization-variance)
  - [4.8 Targeted Multi-Second Masked Temporal Modeling and Linear Ablation](#48-targeted-multi-second-masked-temporal-modeling-and-linear-ablation)
  - [4.9 End-to-End Broadcast Computer Vision Pipeline Audit](#49-end-to-end-broadcast-computer-vision-pipeline-audit)
- [5. Discussion](#5-discussion)
- [6. Limitations and Threats to Validity](#6-limitations-and-threats-to-validity)
- [7. Conclusion and Future Work](#7-conclusion-and-future-work)
- [References](#references)
- [Appendix A. Reproducibility Table (Phases 3–16E)](#appendix-a-reproducibility-table-phases-316e)
- [Appendix B. Schema and Provenance Flag Definitions](#appendix-b-schema-and-provenance-flag-definitions)
- [Appendix C. Supplementary Broadcast CV Audit Tables](#appendix-c-supplementary-broadcast-cv-audit-tables)

### List of Figures

- Figure 1. Random vs. touchline/edge dropout asymmetry on unseen Metrica Game 3 ([`fig1_dropout_asymmetry.png`](../reports/figures/phase4/fig1_dropout_asymmetry.png))
- Figure 2. GMM predictive entropy change vs. minimum Mahalanobis distance change ([`fig2_entropy_vs_mahalanobis.png`](../reports/figures/phase4/fig2_entropy_vs_mahalanobis.png))
- Figure 3. Leave-one-match-out silhouette stability across Metrica Games 1–3 ([`fig3_lomo_stability.png`](../reports/figures/phase4/fig3_lomo_stability.png))
- Figure 4. Centroid shift magnitude and Hungarian role flip rate under dropout ([`fig4_centroid_bias_and_role_flips.png`](../reports/figures/phase6/fig4_centroid_bias_and_role_flips.png))
- Figure 5. Replay of 102,919 SkillCorner camera polygons onto Metrica Game 3 ([`fig5_real_camera_polygon_replay.png`](../reports/figures/phase8/fig5_real_camera_polygon_replay.png))
- Figure 6. Imputation recovery vs. uncertainty-monitor blindness ([`fig6_imputation_recovery_vs_provenance.png`](../reports/figures/phase9/fig6_imputation_recovery_vs_provenance.png))
- Figure 7. Pilot n = 3 SkillCorner missingness across 16 phases and `const_vel` recovery ([`fig7_phase_missingness_and_const_vel.png`](../reports/figures/phase10/fig7_phase_missingness_and_const_vel.png))
- Figure 8. Temporally correlated AR(1) jitter and initialization-seed variance ([`fig8_correlated_noise_and_init_var.png`](../reports/figures/phase11/fig8_correlated_noise_and_init_var.png))
- Figure 9. Full n = 20 SkillCorner match-level 95% Student-t confidence intervals ([`fig9_skillcorner_20m_cis.png`](../reports/figures/phase13/fig9_skillcorner_20m_cis.png))
- Figure 10. Heteroscedastic masked temporal MLP vs. `const_vel` on gaps > 1.5 s ([`fig10_temporal_model_vs_const_vel.png`](../reports/figures/phase15/fig10_temporal_model_vs_const_vel.png))
- Figure 11. Four-frame homography and jersey-cluster overlay on `sample_clip.mp4` ([`fig11_phase16b_cv_overlay_check.png`](../reports/figures/phase16/fig11_phase16b_cv_overlay_check.png))
- Figure 12. Phase 16C end-to-end metrics, counts, and uncertainty traces ([`fig12_phase16c_cv_end_to_end.png`](../reports/figures/phase16/fig12_phase16c_cv_end_to_end.png))
- Figure 13. Phase 16D before-vs-after stitching, dead-ID guard, and ball detection ([`fig13_phase16d_before_after.png`](../reports/figures/phase16/fig13_phase16d_before_after.png))
- Figure 14. Phase 16E synthetic camera-cut, replay rejection, and re-anchoring timelines ([`fig14_phase16e_cut_stress_test.png`](../reports/figures/phase16/fig14_phase16e_cut_stress_test.png))

### List of Tables

- Table 1. Positioning of TactIQ relative to verified primary literature.
- Table 2. Metrica Sports sample-data audit and schema quirks across Games 1–3.
- Table 3. Frame-level GMM error-detection AUROC on unseen Metrica Game 3.
- Table 4. Temporal smoothing baseline (flicker rate and ARI) on Metrica Game 3.
- Table 5. Composite versus individual error-detection AUROC on Metrica Game 3.
- Table 6. Centroid bias and still-observed Hungarian role flips on Metrica Game 3.
- Table 7. Five-seed masking variance for team-state clustering and OOD diagnostics.
- Table 8. Five-seed masking variance for centroid distortion and role flips.
- Table 9. Real SkillCorner camera-polygon replay versus matched dropout on Game 3.
- Table 10. Centroid drift and role flips under real camera-polygon replay.
- Table 11. Imputation baselines under `rand_20`, `edge_18m`, and contiguous panning.
- Table 12. Zero-shot cluster-to-phase transfer on the n = 3 SkillCorner pilot.
- Table 13. Pilot n = 3 native missingness and shape bias across 16 phases of play.
- Table 14. Pilot n = 3 `detected_only` versus `const_vel` (1.5 s) recovery.
- Table 15. Comparison of pilot (n = 3) and full-corpus (n = 20) match-level findings.
- Table 16. Full n = 20 match-level missingness and shape bias across 16 phases.
- Table 17. Temporally correlated AR(1) jitter ablation (3 seeds).
- Table 18. Model-initialization variance across 5 training seeds.
- Table 19. Held-out `OBSERVED`-only RMSE decomposition for gaps > 1.5 s.
- Table 20. Downstream tactical and provenance comparison for gaps > 1.5 s.
- Table 21. Consolidated empirical findings matrix.
- Table A1. Reproducibility manifest for Phases 3–16E.
- Table B1. DEC-008 enumeration and `HomographyQualityFlag` bitmask definitions.
- Table B2. `BroadcastCVExtras` frozen sidecar array specification.
- Table C1. Phase 16D before-vs-after remediation summary on `sample_clip.mp4`.
- Table C2. Phase 16E synthetic camera-cut and replay stress-test audit.

---

## 1. Introduction

Football clubs and research groups increasingly rely on tracking data extracted from single-camera broadcast video rather than multi-camera optical installations. Broadcast feeds widen data access across leagues, yet they replace complete stadium coverage with a moving pan-tilt-zoom perspective frustum. Outfield players leave the field of view during high presses, wide build-ups, and counterattacks; camera cuts remove the tactical view entirely; and upstream vision pipelines inject tracking drift, fragmented identities, and unflagged position estimates.

When incomplete observations pass silently into tactical software as complete arrays, downstream analysis degrades along two independent axes. The first axis is geometric and semantic bias. Removing players near touchlines or the foreground sideline narrows estimated team width and length, displaces the team centroid away from the camera, flips centroid-relative role assignments for players who never left the frame, and leaves stretched game phases disproportionately under-observed relative to compact low blocks. The second axis is uncertainty blindness. Off-manifold feature shifts push probabilistic clusterers into low-entropy wrong regions, while unflagged imputation overwrites missingness counts and suppresses out-of-distribution (OOD) scores. In raw broadcast tracking, unguarded forward extrapolation compounds this failure by hallucinating trajectories for retired tracker identities after tracklet fragmentation.

This study addresses three explicit research questions:

- **RQ1 (Observability Bias):** How do structured dropout patterns, real broadcast perspective frustums, and native tactical-phase camera exits distort team-shape clustering, team centroids, and permutation-invariant role assignments relative to uniform random missingness?
- **RQ2 (Uncertainty and Error Detection):** Under what perturbation regimes do predictive entropy, minimum Mahalanobis distance, and missing-player count reliably detect frame-level tactical-state errors, and when do these signals invert or collapse?
- **RQ3 (Provenance-Preserving Reconstruction):** Can bounded extrapolation, lightweight masked temporal modeling, and cut-aware broadcast CV remediation recover tactical fidelity while preserving downstream uncertainty monitoring and preventing unguarded dead-identity hallucinations?

**Thesis statement.** *Tactical pattern discovery from incomplete football tracking is reliable only when observation provenance, estimation source, and camera-registration quality remain explicitly separated from raw coordinates throughout ingestion, imputation, and downstream modeling; unflagged imputation and naive uncertainty heuristics systematically mask bias across both curated tracking feeds and raw broadcast computer vision pipelines.*

The primary contributions of this work are fourfold:

1. We specify and implement DEC-008, a read-only multi-schema representation unifying legacy CSV (Metrica Games 1–2), FIFA EPTS (Metrica Game 3), 10 Hz broadcast JSONL (SkillCorner), and raw broadcast video adapters while strictly separating `ObservationStatus`, `ParticipationStatus`, and `EstimateSource`.
2. We build a cross-schema distortion benchmark across 23 tracking matches, quantifying edge-versus-random asymmetry, hidden world-frame lateral drift from 102,919 replayed SkillCorner camera polygons, Hungarian role flips, five-seed masking variance, initialization variance, and AR(1) temporally correlated noise.
3. We establish match-level 95% Student-*t* confidence intervals across all 20 SkillCorner A-League matches (118,794 1 Hz team-frames), documenting a 3.34x missingness spread across tactical phases, 19-of-20 near-side extrapolation asymmetry, and universal recovery under bounded constant-velocity extrapolation (1.5 s).
4. We connect an end-to-end broadcast CV pipeline (YOLO11n, ByteTrack, HSV jersey clustering, pitch-plane PyrLK homography, cut-gated Hungarian stitching, dead-ID boundary guarding, and 2x2 tiled ball detection) to the same DEC-008 contract, auditing a real 30.0 s Bundesliga clip and a 24.0 s synthetic cut/replay stress test.

---

## 2. Related Work

Existing sports analytics literature addresses role discovery, broadcast perception, calibration uncertainty, OOD detection, and multi-agent trajectory imputation largely as separate problems. Table 1 summarizes how the seven verified primary references in [`docs/literature_review.md`](literature_review.md) relate to TactIQ.

Role-based formation analysis on complete tracking was formalized by Bialkowski et al. [1], who resolved player-order ambiguity via a permutation matrix and minimum-entropy data partitioning. Their formulation assumes all outfield players are observed at each frame. By contrast, TactIQ examines how partial observability perturbs centroid-relative Hungarian role matching and flips assignments for players who remain visible.

Recent broadcast computer vision research centers on end-to-end perception. Somers et al. [2] introduced the SoccerNet Game State Reconstruction (GSR) benchmark and GS-HOTA metric, pairing athlete detection, re-identification, and pitch calibration into a unified minimap pipeline. For camera registration, Claasen and de Villiers [3] proposed Bayesian Homography Inference from Tracked Keypoints (BHITK), propagating keypoint uncertainty through a sequential Kalman filter, while Magera et al. [4] introduced BroadTrack to stabilize pan-tilt-zoom calibration via tripod dynamics. These studies optimize upstream perception and reprojection accuracy; TactIQ instead quantifies how residual drift, camera cuts, and frustum truncation alter unsupervised tactical states, role stability, and uncertainty signals downstream.

In predictive uncertainty and OOD detection, Lee et al. [5] showed that class-conditional Mahalanobis distance in feature space separates out-of-distribution inputs where softmax confidence becomes overconfident. Ovadia et al. [6] demonstrated empirically that post-hoc calibration deteriorates sharply under covariate shift. Our findings reproduce this failure mode in unsupervised sports tracking while revealing a clear regime split: Mahalanobis distance and missing-player count excel under structured edge dropout, whereas entropy remains superior under small on-manifold noise.

For multi-agent sports imputation, Choi et al. [7] proposed MIDAS, a permutation-equivariant Set Transformer that jointly predicts positions, velocities, and accelerations to minimize pointwise occlusion error. Pointwise accuracy alone does not guard against uncertainty blindness. TactIQ complements neural imputers by auditing provenance retention, comparing collective-translation linear baselines against a lightweight heteroscedastic MLP, and exposing dead-identity extrapolation on fragmented broadcast tracks.

Additional topics—including conformal prediction under covariate shift, heuristic off-screen player imputation benchmarks, full 3D calibration suites (`TVCalib`, `PnLCalib`, `ProCC`), and pitch-control bias under off-screen players—remain outside the verified set here and are recorded in [`docs/literature_review.md`](literature_review.md) as `[TODO: verify citation]` prior to journal submission.

**Table 1.** Positioning of TactIQ relative to verified primary literature.

| Research Area | Primary Reference | Core Contribution | Relation / Gap Addressed by TactIQ |
| --- | --- | --- | --- |
| Role discovery / formations | Bialkowski et al. (2014) [1] | Minimum-entropy role partitioning on complete tracking | Quantifies centroid drift and role flips under partial observability |
| Broadcast GSR | Somers et al. (2024) [2] | End-to-end broadcast CV, calibration, and GS-HOTA | Isolates downstream tactical bias and phase-dependent missingness |
| Homography uncertainty | Claasen & de Villiers (2024) [3]; Magera et al. (2025) [4] | Sequential Bayesian homography and PTZ tripod dynamics | Evaluates correlated AR(1) drift on kinematics and clusters |
| OOD and shift uncertainty | Lee et al. (2018) [5]; Ovadia et al. (2019) [6] | Mahalanobis OOD score; calibration degradation under shift | Maps regime split among entropy `H`, `dM_min`, and `missing_count` |
| Multi-agent imputation | Choi et al. (2024) [7] | Set-Transformer trajectory imputation for occluded sports | Exposes imputation-induced `dM_min` suppression and `AUC_post` blindness |

TactIQ does not claim novel perception backbones, OOD distance formulas, or neural imputation architectures. Its defensible contribution is an open, provenance-preserving cross-schema benchmark connecting partial-observability geometry, regime-dependent error detection, imputation blindness, and end-to-end broadcast CV failure modes.

---

## 3. Data, Provenance Contract, and Methodology

### 3.1 Datasets and Licensing

The tracking corpus comprises 23 matches across two providers and three file schemas, all verified via SHA-256 checksums against local `manifest.json` files and excluded from version control.

**Metrica Sports Sample Data (3 matches, 25 Hz, 105 × 68 m assumed).** Obtained from [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data) (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`). Games 1 and 2 use legacy wide CSV tracking with normalized top-left coordinates; Game 3 uses FIFA EPTS (`metadata.xml` and `tracking.txt`) with nested JSON events. Table 2 summarizes verified counts and export quirks preserved non-destructively. The Metrica repository ships without a formal license file; its README requests responsible use and attribution, leaving commercial and redistribution terms unspecified.

**Table 2.** Metrica Sports sample-data audit and schema quirks across Games 1–3.

| Match | Format | Frames | Slots | Ball Missing | 1-fr Overlaps (>11) | `y = ±0.05` Hits | Co-located (≤11) | `ACTIVE_ESTIMATED` | 1 Hz Rows |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| Game 1 | Legacy CSV | 145,006 | 28 | 39.14% (56,755) | 6 (3 H / 3 A) | 734 | 2,585 H / 820 A | 57.98% | 6,718 |
| Game 2 | Legacy CSV | 141,156 | 26 | 41.01% (57,884) | 4 (3 H / 1 A) | 1,023 | 2,417 H / 448 A | 58.39% | 6,587 |
| Game 3 | FIFA EPTS + JSON | 143,761 | 35 | 32.22% (46,325) | 0 | 0 (`y_min=-0.07787`) | 397 H / 1,360 A | 67.77% | 7,785 |

Metrica export quirks are retained explicitly rather than patched in place. Game 1 contains one zero `End Frame` sentinel (`KICK OFF`, row 0). Game 2 retains the raw label `'Player 26'` (internal space) and a retaken second-half kickoff (`KICK OFF-RETAKEN`, frame 67,992). Pre-kickoff Period 2 halftime transition jumps appear in Game 1 (`f=71279–71282`, 478.05 m/s) and Game 2 (`f=67960–67964`, 181.94 m/s), whereas Game 3 has no comparable jump (max = 47.47 m/s). Game 3 remaps 22 positional pairs per line across 11 dynamic `<DataFormatSpecification>` blocks and adds 1,395 `CARRY` events, raising its `ACTIVE_ESTIMATED` share alongside lower ball missingness.

**SkillCorner Open Data (20 matches, 10 Hz, JSONL + CSV).** Obtained from [SkillCorner/opendata](https://github.com/SkillCorner/opendata) (2024/2025 Australian A-League, commit `4340d274572876239c154c90bc507a9b3250a656`, MIT License). All 20 matches pass Git LFS SHA-256 verification and provide 118,794 finite 1 Hz camera-present team-frames across exact per-match pitch dimensions: 105 × 68 m (10 matches), 106 × 68 m (6 matches), and 104 × 68 m (4 matches). Each player entry supplies `is_detected ∈ {True, False}` and authoritative `playing_time` intervals, accompanied by `image_corners_projection` frustum polygons and 44-column `phases_of_play.csv` annotations (8 in-possession `TIP` and 8 out-of-possession `OTIP` labels).

**Broadcast Video Clips.** One real continuous 30.0 s (750-frame, 1920 × 1080, 25.0 fps) Bundesliga clip (`data/raw/video/sample_clip.mp4`, gitignored) anchors the end-to-end CV audit (Phases 16B–16D). Because no second real multi-cut broadcast clip was present locally, Phase 16E evaluates cut detection and cut-bounded stitching on a synthetic 24.0 s (600-frame) spliced clip constructed from `sample_clip.mp4` (`scripts/build_phase16e_synthetic_clip.py`).

### 3.2 The DEC-008 Provenance Contract

All tracking providers and video adapters map into a read-only dense NumPy representation (`TrackingData`) specified by DEC-008: player coordinates `[T, N, 2]` in `float32`, timestamps in `float64`, frame identifiers in `int32`, periods in `uint8`, status arrays in `uint8`, and anomaly bitmasks in `uint16`, paired with a separate events DataFrame. Raw files remain immutable, missing coordinates remain `NaN`, and out-of-bounds projections are never clipped.

Three orthogonal enumerations govern data trustworthiness (full definitions in Appendix B):

- **`ObservationStatus`:** `OBSERVED` (0), `MISSING` (1), or `PARTIAL_PAIR` (2). A missing entry is never conflated with an inactive player.
- **`ParticipationStatus`:** `UNKNOWN` (0), `CONFIRMED_ACTIVE` (1), or `CONFIRMED_INACTIVE` (2). SkillCorner maps authoritative `playing_time` intervals to confirmed states; Metrica and raw broadcast CV leave participation `UNKNOWN`.
- **`EstimateSource`:** `NONE` (0), `INTERPOLATED` (1), `EXTRAPOLATED` (2), or `MODEL_ESTIMATED` (3). Provider-estimated SkillCorner coordinates (`is_detected=False`) and CV tracker/interpolated positions are isolated inside read-only sidecars (`SkillCornerExtras` and `BroadcastCVExtras`), leaving `TrackingData.player_xy` strictly `OBSERVED` (`EstimateSource.NONE`) or `NaN` (`MISSING`).

Broadcast CV adapters additionally attach a per-frame `HomographyQualityFlag` bitmask (`NO_HOMOGRAPHY`, `DEGENERATE_DET`, `LOW_INLIERS`, `HIGH_REPROJ_ERROR`, `TEAM_UNRESOLVED`, `BALL_UNRESOLVED`) so invalid registrations never contaminate observed pitch coordinates.

### 3.3 Spatial Metrics, Quality Filtering, and LOMO Clustering

Coordinates are transformed in `float64` to `metric_center` (`x_m = (x - 0.5) L`, `y_m = (0.5 - y) W`, +x right, +y up). Per-team spatial metrics in `src/tactiq/metrics/` exclude `inferred_gk`, deduplicate exact-coordinate pairs solely when `raw_team_obs > 11` (avoiding false drops on normal co-located frames), and mask frames below `min_players`. Kinematics compute central finite differences strictly across contiguous same-period `OBSERVED` triples. Non-destructive quality flags (`src/tactiq/quality/`) mark player speeds > 12 m/s, ball speeds > 45 m/s, and pre-kickoff windows; a conservative event plus `ball_obs_status` state machine estimates `ACTIVE_ESTIMATED`, `STOPPAGE_ESTIMATED`, `PRE_KICKOFF`, and `UNKNOWN`.

Team-state feature tables (`src/tactiq/features/`) sample active, unflagged play at 1 Hz (`step=25` at 25 Hz; `step=10` at 10 Hz) using eight features: attacking-direction-oriented `centroid_x` and `centroid_y`, trimmed width and length (p5–p95), spread, convex hull area, `def_line_back4_mean`, and mean team speed. Three variants are compared: `full_raw` (8 features), `shape_only` (7 features, excluding speed), and `full_savgol` (8 features with Savitzky-Golay smoothing on `(vx, vy)`, `window=11` [0.44 s], `polyorder=2`). `StandardScaler`, K-Means, and full-covariance Gaussian Mixture Models (`k = 4`, `seed = 42`) are fitted strictly on training matches across three leave-one-match-out (LOMO) splits (`G1+G2→G3`, `G1+G3→G2`, `G2+G3→G1`).

Seeded degradation operators (`src/tactiq/experiments/`) perturb compact `{t-r..t+r}` neighborhoods of `G3` (`min_players_eval = 3`) under random dropout (`rand_0/10/20/30`), symmetric touchline dropout (`edge_26m/22m/18m`, `|y| > τ`), i.i.d. Gaussian noise (`0.5, 1.0, 2.0 m`), replayed real SkillCorner camera polygons, and AR(1) temporally correlated jitter. Frame-level error detection defines `is_error = (gmm_pred_degraded != gmm_pred_reference)` and compares AUROC across predictive entropy `H`, minimum GMM Mahalanobis distance `dM_min = min_c ||(x - μ_c) L_c||_2`, and `missing_count = max(0, 10 - n_observed)`.

### 3.4 Imputation Baselines and Masked Temporal Modeling

Three read-only classical imputers (`src/tactiq/imputation/baselines.py`) leave every `OBSERVED` cell untouched: `temporal_linear_interpolation` (internal same-period gaps ≤ 2.0 s, `INTERPOLATED`), `constant_velocity_extrapolation` (forward same-period gaps ≤ 1.5 s, velocity baseline ≤ 0.5 s, `EXTRAPOLATED`), and `role_template_fallback` (frozen `G1+G2` 10-role Hungarian offsets anchored at the observed centroid, `MODEL_ESTIMATED`). We distinguish `AUC_post` (computed after imputation overwrites missing counts) from `AUC_raw` (retaining `EstimateSource` provenance).

To address multi-second gaps (`1.5 < h ≤ 15.0 s`) left untouched by `const_vel`, `src/tactiq/imputation/temporal_model.py` implements a pure-NumPy heteroscedastic tanh MLP (`30-D → 64 → 64 → 4`, Adam, cosine learning-rate schedule, early stopping, lateral reflection augmentation, post-hoc validation variance calibration). Trained strictly on a deterministic 14/3/3 match-level SkillCorner split (`X_train = (70,000, 30)`, `X_val = (12,000, 30)`, zero `EXTRAPOLATED` inputs), it predicts oriented displacement `(μ_dx, μ_dy)` and uncertainty `(σ_x, σ_y)` conditioned on paired common-observed teammate and ball deltas (`S_{0,t}`) present at both anchor `t_0` and target `t`, eliminating camera-pan composition shifts. Every `≤ 1.5 s` fill retains `EXTRAPOLATED`, every `> 1.5 s` fill is tagged `MODEL_ESTIMATED`, and `CONFIRMED_INACTIVE` slots are excluded. Phase 15.5 ablates this model against a zero-parameter damped-velocity plus paired centroid translation baseline (`linear_damped + Δc_{0,t}`, `τ = 2.5 s`).

### 3.5 Broadcast Computer Vision Pipeline

The zero-CV-dependency adapter `src/tactiq/loading/broadcast_cv.py` ingests per-frame CV JSON outputs into read-only `TrackingData + BroadcastCVExtras` (Appendix B). On `sample_clip.mp4`, pretrained `yolo11n.pt` and built-in Ultralytics ByteTrack (`imgsz=1280`, `conf=0.20`) ran on Apple Silicon MPS (`torch 2.16.0`, `cv2 5.1.0`, `ultralytics 8.4.254`). Frame-0 registration (`H_0`) combines Huber white-line fitting with center-circle ellipse refinement, and frame-to-frame propagation uses pitch-plane Shi-Tomasi corners with forward-backward PyrLK (`FB < 1.5 px`, player boxes masked). Jersey clustering uses two-cluster CIELAB/HSV K-Means keyed on lowest HSV saturation `S` rather than lightness `L` to prevent swapping bright neon-lime and white kits, flagging referees, goalkeepers, and staff as `TEAM_UNRESOLVED`.

Phase 16D adds `src/tactiq/loading/cv_postprocess.py` (pure NumPy/SciPy) to remediate two raw-CV failure modes: offline Hungarian tracklet stitching (`stitch_tracklets`, enforcing strict non-overlap, team compatibility, sprint-speed gates, and CIELAB/HSV appearance similarity), an internal-gap-only boundary guard (`filter_imputation_to_internal_gaps`), and 2x2 overlapping tiled `yolo11n.pt` ball detection (`imgsz=1024`, `conf=0.14`) with cross-tile deduplication, size filtering, static false-positive rejection, and dynamic-programming kinematic linking (`≤ 42 m/s`, short internal `≤ 1.0 s` bridges isolated in `model_ball_xy`). Phase 16E extends `cv_postprocess.py` with pure-NumPy `detect_shot_boundaries` (HSV histogram correlation + luma delta), tactical-view classification, per-shot `H_0` re-anchoring, and `shot_ids` cut-gating inside `stitch_tracklets`.

---

## 4. Empirical Results

### 4.1 Controlled Metrica Cross-Schema Ablations

Across all three LOMO splits (`k = 4`, [`phase4_3match_results.json`](../reports/phase4_3match_results.json)), `full_raw` and `full_savgol` achieve stable K-Means silhouette scores from training to unseen test matches (`0.224→0.213` on `G1+G2→G3`, `0.222→0.233` on `G1+G3→G2`, and `0.219→0.219` on `G2+G3→G1`). `shape_only` maintains comparable K-Means silhouette (`0.234→0.235`, `0.226→0.205`, `0.232→0.213`) but records lower GMM silhouette on `G1+G2→G3` (`0.121→0.129` versus `0.181→0.200` for `full_raw`). Figure 3 illustrates this split-by-split stability.

![Figure 3. Leave-one-match-out silhouette stability across Metrica Games 1–3.](../reports/figures/phase4/fig3_lomo_stability.png)

On unseen FIFA EPTS Game 3 (`G1+G2 → degraded G3`, `seed = 42`), zero degradation (`rand_0`) yields exact identity (`ARI = 1.000`, `MAE = 0.00`, `dH = +0.000`, `ddM = +0.00`) across all three feature variants. Structured touchline truncation degrades clustering more sharply than higher-rate random dropout (hypothesis H4; Figure 1): `edge_22m` (22.0% drop: `KM ARI = 0.429`, `bias_W = -10.88 m`) falls below `rand_30` (30.1% drop: `KM ARI = 0.479`, `bias_W = -4.01 m`). At `edge_18m` (32.8% drop), `KM ARI` drops to `0.287–0.303`, `GMM ARI` to `0.061–0.139`, and `bias_W` to `-15.71 m`.

![Figure 1. Random versus symmetric touchline/edge dropout asymmetry on unseen Metrica Game 3.](../reports/figures/phase4/fig1_dropout_asymmetry.png)

Position noise reverses the feature ranking. Under i.i.d. Gaussian noise at `0.5 / 1.0 / 2.0 m`, finite-difference velocity amplification collapses `full_raw` (`KM ARI = -0.001 / 0.000 / 0.000`; `MAE_S = 8.91 / 19.81 / 41.81 m/s`). Vector Savitzky-Golay smoothing (`full_savgol`) lowers speed error roughly 4.3–6x (`1.46 / 4.04 / 9.77 m/s`), rescuing `noise_0.5m` (`KM ARI = 0.451`, `GMM ARI = 0.536`) before failing at `1.0–2.0 m`. Excluding velocity altogether (`shape_only`) preserves cluster geometry throughout (`KM ARI = 0.940 / 0.885 / 0.779`; `GMM ARI = 0.894 / 0.783 / 0.612`).

Uncertainty signals diverge strongly across these perturbations (hypothesis H6; Figure 2). On `edge_18m`, mean GMM predictive entropy decreases (`dH = -0.103` for `full_raw`/`full_savgol`; `-0.207` for `shape_only`) even as minimum Mahalanobis distance increases (`+2.88` to `+3.02`). Under `full_raw` noise, entropy collapses near zero (`0.000–0.001`, `dH ≈ -0.304`) while `dM_min` rises by `+5.53 / +15.89 / +37.42`.

![Figure 2. GMM predictive entropy change versus minimum Mahalanobis distance change.](../reports/figures/phase4/fig2_entropy_vs_mahalanobis.png)

Table 3 quantifies frame-level GMM error detection ([`reports/phase5_ood_auroc.json`](../reports/phase5_ood_auroc.json)). Under `edge_18m`, `AUROC(H)` drops to `0.502` (`full_raw`) and inverts to `0.364` (`shape_only`), whereas `dM_min` (`0.762–0.770`) and `missing_count` (`0.801–0.812`) separate errors cleanly. Conversely, when perturbations remain on-manifold (`shape_only` noise), `H` achieves `0.791–0.902` while `dM_min` remains near chance (`0.476–0.504`). Under severe uniform velocity shift (`full_raw` noise, 86.5–86.6% error), within-batch ranking fails for all three detectors.

**Table 3.** Frame-level GMM error-detection AUROC on unseen Metrica Game 3 (`G1+G2 → G3`).

| Condition | Variant | `n_eval` | Error % | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(missing_count)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rand_20` | `full_raw` | 7,773 | 29.3% | 0.676 | 0.675 | 0.736 |
| `edge_18m` | `full_raw` | 7,645 | 61.9% | 0.502 | 0.762 | 0.802 |
| `noise_0.5m` | `full_raw` | 7,785 | 86.5% | 0.503 | 0.422 | 0.500 |
| `noise_1.0m` | `full_raw` | 7,785 | 86.6% | 0.500 | 0.454 | 0.500 |
| `noise_2.0m` | `full_raw` | 7,785 | 86.6% | 0.500 | 0.475 | 0.500 |
| `rand_20` | `shape_only` | 7,779 | 29.9% | 0.592 | 0.615 | 0.690 |
| `edge_18m` | `shape_only` | 7,645 | 68.1% | 0.364 | 0.770 | 0.812 |
| `noise_0.5m` | `shape_only` | 7,785 | 4.1% | 0.902 | 0.504 | 0.500 |
| `noise_1.0m` | `shape_only` | 7,785 | 8.7% | 0.874 | 0.494 | 0.500 |
| `noise_2.0m` | `shape_only` | 7,785 | 16.9% | 0.791 | 0.476 | 0.500 |
| `rand_20` | `full_savgol` | 7,773 | 28.8% | 0.668 | 0.673 | 0.735 |
| `edge_18m` | `full_savgol` | 7,645 | 61.9% | 0.500 | 0.762 | 0.801 |
| `noise_0.5m` | `full_savgol` | 7,785 | 22.6% | 0.724 | 0.536 | 0.500 |
| `noise_1.0m` | `full_savgol` | 7,785 | 80.9% | 0.530 | 0.463 | 0.500 |
| `noise_2.0m` | `full_savgol` | 7,785 | 86.5% | 0.496 | 0.424 | 0.500 |

Tables 4 and 5 summarize Phase 5.5 temporal smoothing and composite error detection ([`reports/phase5_5_results.json`](../reports/phase5_5_results.json)). Transition matrices (Laplace `α = 1.0`) and composite detectors were fitted strictly on self-degraded `G1+G2` splits (`seed = 101/102`), breaking sequences across team, period, and gaps > 2.0 s. Majority voting (`maj_11`) halves clean flicker (`5.69 → 2.77 /min` for `full_raw`; `7.26 → 3.35 /min` for `shape_only`) and stabilizes uncorrelated `rand_20` dropout (`+0.187` and `+0.131` ARI), but leaves persistent `edge_18m` bias essentially unchanged (`0.052–0.061` and `0.139–0.156`).

**Table 4.** Temporal smoothing baseline (clean flicker rate and ARI) on unseen Metrica Game 3.

| Variant | Decoder | Clean Flicker (/min) | `rand_20` ARI (Agree %) | `edge_18m` ARI (Agree %) |
| --- | --- | ---: | ---: | ---: |
| `full_raw` | `raw` | 5.69 | 0.397 (70.7%) | 0.061 (38.1%) |
| `full_raw` | `maj_5` | 3.85 | 0.535 (78.5%) | 0.058 (37.3%) |
| `full_raw` | `maj_11` | 2.77 | 0.584 (81.1%) | 0.052 (34.6%) |
| `full_raw` | `viterbi` | 3.15 | 0.438 (73.2%) | 0.053 (35.9%) |
| `shape_only` | `raw` | 7.26 | 0.388 (70.1%) | 0.139 (31.9%) |
| `shape_only` | `maj_5` | 4.68 | 0.490 (75.1%) | 0.147 (30.6%) |
| `shape_only` | `maj_11` | 3.35 | 0.519 (76.4%) | 0.156 (30.1%) |
| `shape_only` | `viterbi` | 3.45 | 0.441 (72.1%) | 0.148 (30.7%) |

**Table 5.** Composite versus individual error-detection AUROC on unseen Metrica Game 3. Logistic weights `[H, dM, miss]` fit strictly on `G1+G2`: `full_raw = [-0.053, 0.824, 0.047]`, `shape_only = [0.842, -0.153, 1.904]`.

| Variant | Condition | Err % | `H` | `dM_min` | `miss` | `rank_avg` | `logreg` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `rand_20` | 29.3% | 0.676 | 0.675 | 0.736 | 0.801 | 0.565 |
| `full_raw` | `edge_18m` | 61.9% | 0.502 | 0.762 | 0.802 | 0.825 | 0.724 |
| `full_raw` | `noise_0.5m` | 86.5% | 0.503 | 0.422 | 0.500 | 0.409 | 0.422 |
| `full_raw` | `noise_2.0m` | 86.6% | 0.500 | 0.475 | 0.500 | 0.475 | 0.475 |
| `shape_only` | `rand_20` | 29.9% | 0.592 | 0.615 | 0.690 | 0.715 | 0.751 |
| `shape_only` | `edge_18m` | 68.1% | 0.364 | 0.770 | 0.812 | 0.708 | 0.790 |
| `shape_only` | `noise_0.5m` | 4.1% | 0.902 | 0.504 | 0.500 | 0.820 | 0.896 |
| `shape_only` | `noise_2.0m` | 16.9% | 0.791 | 0.476 | 0.500 | 0.721 | 0.789 |

### 4.2 Permutation-Invariant Hungarian Role Matching and Centroid Bias

A 10-role centroid-relative formation template (attacking-direction oriented, excluding `inferred_gk`, reusing the `raw_team_obs > 11` overlap deduplication rule) was fitted strictly on 13,324 complete 10-outfield `ACTIVE_ESTIMATED` team-frames from `G1+G2` via alternating Hungarian refinement (`scipy.optimize.linear_sum_assignment`; converged in 14 iterations to `0.0000 m` final shift). Partial frames (`k < 10`) are solved with rectangular `k × 10` assignment, leaving missing roles explicitly unassigned (`-1`/`NaN`). Table 6 and Figure 4 report results on 7,808 complete 1 Hz team-frames from unseen Game 3 ([`reports/phase6_role_bias_results.json`](../reports/phase6_role_bias_results.json)).

**Table 6.** Centroid bias and still-observed Hungarian role flips on unseen Metrica Game 3 (`seed = 42`).

| Condition | Drop % | Mean `n_obs` | `dx` bias (m) | `dy` bias (m) | `\|dx\|` (m) | `\|dy\|` (m) | `‖Δc‖₂` mean (m) | `‖Δc‖₂` p95 (m) | Role Flips (`n / total`) | Flip Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rand_0` | 0.0% | 10.00 | +0.00 | +0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 78,080 | 0.00% |
| `rand_10` | 10.0% | 9.00 | -0.02 | -0.00 | 0.83 | 1.04 | 1.48 | 4.23 | 7,653 / 70,300 | 10.89% |
| `rand_20` | 20.0% | 8.00 | -0.01 | +0.00 | 1.47 | 1.82 | 2.59 | 6.29 | 11,756 / 62,435 | 18.83% |
| `rand_30` | 30.1% | 6.99 | -0.03 | -0.00 | 2.04 | 2.49 | 3.58 | 8.15 | 13,818 / 54,610 | 25.30% |
| `edge_26m` (`\|y\|>26m`) | 12.8% | 8.72 | -0.31 | -0.06 | 0.69 | 2.14 | 2.35 | 7.20 | 12,768 / 68,087 | 18.75% |
| `edge_22m` (`\|y\|>22m`) | 22.0% | 7.80 | -0.42 | +0.03 | 1.12 | 3.57 | 3.89 | 10.32 | 17,155 / 60,881 | 28.18% |
| `edge_18m` (`\|y\|>18m`) | 32.8% | 6.72 | -0.46 | +0.01 | 1.56 | 4.99 | 5.46 | 12.49 | 19,896 / 52,452 | 37.93% |

![Figure 4. Centroid shift magnitude and still-observed Hungarian role flip rate under dropout.](../reports/figures/phase6/fig4_centroid_bias_and_role_flips.png)

Signed mean `dy` bias stays close to zero under symmetric edge dropout (`-0.06` to `+0.03 m`) only because left- and right-wing dropouts cancel across frames. Frame-level magnitudes reveal the underlying distortion: `|dy|` reaches `2.14–4.99 m`, mean `||Δc||₂` reaches `2.35–5.46 m` (roughly 1.5x matched random dropout), and the 95th percentile reaches `7.20–12.49 m`. Dropping wide players also produces a small backward `dx` bias (`-0.31` to `-0.46 m`). Because assignment operates on centroid-relative coordinates, centroid drift cascades into role swaps for visible players: `edge_26m` (12.8% drop: 18.75% flips) matches `rand_20` (20.0% drop: 18.83%), `edge_22m` (22.0% drop: 28.18%) exceeds `rand_30` (30.1% drop: 25.30%), and `edge_18m` flips 37.93% of still-observed player-frames.

### 4.3 Multi-Seed Degradation Variance

Five degradation seeds (`[42, 43, 44, 45, 46]`) were evaluated on the frozen `G1+G2` models and 10-role template ([`reports/phase7_multiseed_ci.json`](../reports/phase7_multiseed_ci.json)). Seed 42 reproduced prior phases identically (`max |diff| = 0.00e+00`). Deterministic touchline conditions carry zero seed variance (`det`).

**Table 7.** Five-seed masking variance for team-state clustering and OOD diagnostics (`mean ± std`).

| Variant | Condition | `KM ARI` | `GMM ARI` | `H_deg` | `dM_min` | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(miss)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `rand_10` | 0.772 ± 0.005 | 0.659 ± 0.008 | 0.312 ± 0.002 | 3.17 ± 0.01 | 0.746 ± 0.006 | 0.662 ± 0.006 | 0.774 ± 0.002 |
| `full_raw` | `rand_20` | 0.612 ± 0.005 | 0.392 ± 0.010 | 0.305 ± 0.004 | 4.11 ± 0.02 | 0.674 ± 0.007 | 0.670 ± 0.005 | 0.734 ± 0.006 |
| `full_raw` | `rand_30` | 0.488 ± 0.006 | 0.226 ± 0.007 | 0.270 ± 0.006 | 5.37 ± 0.02 | 0.613 ± 0.006 | 0.653 ± 0.004 | 0.708 ± 0.004 |
| `full_raw` | `noise_0.5m` | -0.000 ± 0.000 | -0.000 ± 0.000 | 0.001 ± 0.000 | 8.22 ± 0.02 | 0.504 ± 0.010 | 0.417 ± 0.010 | 0.500 ± 0.000 |
| `full_raw` | `noise_1.0m` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 18.60 ± 0.04 | 0.500 ± 0.001 | 0.453 ± 0.010 | 0.500 ± 0.000 |
| `full_raw` | `noise_2.0m` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 40.19 ± 0.08 | 0.500 ± 0.000 | 0.476 ± 0.010 | 0.500 ± 0.000 |
| `full_raw` | `edge_26m` (`det`) | 0.533 | 0.450 | 0.336 | 3.12 | 0.680 | 0.714 | 0.864 |
| `full_raw` | `edge_22m` (`det`) | 0.429 | 0.238 | 0.272 | 4.10 | 0.568 | 0.781 | 0.847 |
| `full_raw` | `edge_18m` (`det`) | 0.303 | 0.061 | 0.200 | 5.67 | 0.502 | 0.762 | 0.802 |
| `shape_only` | `rand_10` | 0.785 ± 0.004 | 0.591 ± 0.010 | 0.330 ± 0.004 | 2.98 ± 0.00 | 0.629 ± 0.010 | 0.616 ± 0.011 | 0.770 ± 0.006 |
| `shape_only` | `rand_20` | 0.618 ± 0.004 | 0.381 ± 0.009 | 0.274 ± 0.002 | 3.93 ± 0.02 | 0.590 ± 0.008 | 0.622 ± 0.008 | 0.693 ± 0.004 |
| `shape_only` | `rand_30` | 0.491 ± 0.006 | 0.261 ± 0.005 | 0.219 ± 0.004 | 5.26 ± 0.01 | 0.562 ± 0.004 | 0.613 ± 0.006 | 0.670 ± 0.005 |
| `shape_only` | `noise_0.5m` | 0.944 ± 0.003 | 0.894 ± 0.004 | 0.374 ± 0.000 | 2.50 ± 0.00 | 0.907 ± 0.005 | 0.484 ± 0.023 | 0.500 ± 0.000 |
| `shape_only` | `noise_1.0m` | 0.892 ± 0.004 | 0.789 ± 0.007 | 0.375 ± 0.001 | 2.52 ± 0.00 | 0.875 ± 0.003 | 0.480 ± 0.013 | 0.500 ± 0.000 |
| `shape_only` | `noise_2.0m` | 0.783 ± 0.005 | 0.615 ± 0.006 | 0.375 ± 0.001 | 2.62 ± 0.01 | 0.792 ± 0.002 | 0.477 ± 0.016 | 0.500 ± 0.000 |
| `shape_only` | `edge_26m` (`det`) | 0.520 | 0.315 | 0.401 | 2.92 | 0.487 | 0.717 | 0.854 |
| `shape_only` | `edge_22m` (`det`) | 0.416 | 0.171 | 0.287 | 3.82 | 0.389 | 0.775 | 0.843 |
| `shape_only` | `edge_18m` (`det`) | 0.287 | 0.139 | 0.168 | 5.35 | 0.364 | 0.770 | 0.812 |

**Table 8.** Five-seed masking variance for centroid distortion and role flips (`det` = deterministic).

| Condition | Drop % | `‖Δc‖₂` mean (m) | `‖Δc‖₂` p95 (m) | Role Flip Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| `rand_10` | 9.97 ± 0.10 | 1.49 ± 0.01 | 4.27 ± 0.05 | 10.76 ± 0.12 |
| `rand_20` | 20.03 ± 0.09 | 2.59 ± 0.01 | 6.26 ± 0.02 | 18.64 ± 0.11 |
| `rand_30` | 30.08 ± 0.12 | 3.55 ± 0.02 | 8.18 ± 0.08 | 25.17 ± 0.20 |
| `edge_26m` (`det`) | 12.80 | 2.35 | 7.20 | 18.75 |
| `edge_22m` (`det`) | 22.03 | 3.89 | 10.32 | 28.18 |
| `edge_18m` (`det`) | 32.82 | 5.46 | 12.49 | 37.93 |

Comparing `edge_22m` against the `rand_30` 95% Student-*t* interval (`df = 4`) confirms wide separation beyond seed noise for `KM ARI` (`full_raw`: `0.429` vs. `0.488 ± 0.006 [0.481, 0.495]`, `-10.1 SD`; `shape_only`: `0.416` vs. `0.491 ± 0.006 [0.484, 0.498]`, `-13.2 SD`), `shape_only` `GMM ARI` (`0.171` vs. `0.261 ± 0.005 [0.255, 0.268]`, `-17.1 SD`), role flips (`28.18%` vs. `25.17 ± 0.20% [24.93, 25.42]`, `+15.3 SD`), mean `||Δc||₂` (`3.89` vs. `3.55 ± 0.02 m`, `+15.3 SD`), and `p95` `||Δc||₂` (`10.32` vs. `8.18 ± 0.08 m`, `+25.3 SD`). One exception appears on `full_raw` GMM ARI, where `edge_22m` (`0.238`) sits slightly above `rand_30` (`0.226 ± 0.007`, `+1.9 SD`) before collapsing to `0.061` at `edge_18m`.

### 4.4 Real Broadcast Partial Observability and Camera-Polygon Replay

An initial audit of three MIT-licensed SkillCorner A-League matches (`1996435`: 105×68 m, `2015213`: 106×68 m, `2017461`: 105×68 m; [`reports/data_audit/skillcorner_audit.md`](../reports/data_audit/skillcorner_audit.md)) verified direct alignment with `metric_center` and identified three structural features of real broadcast tracking. First, 12.1%–18.3% of populated frames (5,270–8,869 per match) lack `image_corners_projection` and are 98.85%–99.97% extrapolated (camera cuts and replays), inflating naive extrapolation rates from 25.13%–38.69% to 34.20%–48.84%. Second, even inside `camera_present` frames, 74.1%–93.7% of team-frames observe fewer than 10 outfield players (mean 6.52–8.00; gap lengths median 3.3–4.1 s, p95 20.5–23.8 s, max 128.5–210.0 s), while the ball is 18.96%–30.88% missing, 14.59%–19.89% extrapolated, and 54.53%–61.14% detected. Third, the broadcast frustum is substantially narrower in the foreground (`bottom = 14.2–23.5 m`) than at the far touchline (`top = 63.6–70.6 m`), producing `+1.75` to `+2.95 pp` higher near-side (`y < 0`) extrapolation across all three matches.

Using `load_skillcorner_match(mode="detected_only")`, we replayed 102,919 real camera-present, ball-observed SkillCorner polygons (`1996435`: 34,692; `2015213`: 36,519; `2017461`: 31,708) ball-*x*-anchored across five seeds (`[42..46]`) onto unseen Metrica Game 3 ([`reports/phase8_camera_polygon_replay.json`](../reports/phase8_camera_polygon_replay.json)), matched against deterministic symmetric edge (`|y| > 14.902 m`) and uniform random dropout (`p = 0.4245`). Tables 9 and 10 and Figure 5 summarize the comparison.

**Table 9.** Real SkillCorner camera-polygon replay versus matched edge and random dropout on Game 3.

| Variant | Condition | Drop % | `KM ARI` | `GMM ARI` | `dH` | `dM_min` | `AUROC(H)` | `AUROC(dM_min)` | `AUROC(miss)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `camera_polygon` | 42.45 ± 0.40 | 0.226 ± 0.006 | 0.169 ± 0.003 | -0.063 ± 0.001 | 5.66 ± 0.04 | 0.569 ± 0.007 | 0.698 ± 0.005 | 0.748 ± 0.004 |
| `full_raw` | `edge_matched` (`det`) | 42.44 | 0.209 | 0.002 | -0.166 | 7.16 | 0.499 | 0.711 | 0.752 |
| `full_raw` | `random_matched` | 42.49 ± 0.07 | 0.380 ± 0.003 | 0.124 ± 0.004 | -0.093 ± 0.004 | 7.06 ± 0.04 | 0.586 ± 0.005 | 0.604 ± 0.006 | 0.662 ± 0.005 |
| `shape_only` | `camera_polygon` | 42.45 ± 0.40 | 0.173 ± 0.006 | 0.137 ± 0.002 | -0.138 ± 0.005 | 5.55 ± 0.04 | 0.477 ± 0.007 | 0.667 ± 0.004 | 0.710 ± 0.004 |
| `shape_only` | `edge_matched` (`det`) | 42.44 | 0.183 | 0.088 | -0.270 | 6.84 | 0.429 | 0.715 | 0.772 |
| `shape_only` | `random_matched` | 42.49 ± 0.07 | 0.370 ± 0.004 | 0.168 ± 0.003 | -0.211 ± 0.002 | 7.12 ± 0.03 | 0.547 ± 0.006 | 0.578 ± 0.007 | 0.645 ± 0.006 |

**Table 10.** Centroid drift and role flips under real camera-polygon replay (`G1+G2 → G3`).

| Condition | `dx` bias (m) | Oriented `dy` (m) | World `dy_world` (m) | `‖Δc‖₂` mean (m) | `‖Δc‖₂` p95 (m) | Role Flip Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `camera_polygon` | +0.85 ± 0.04 | -0.04 ± 0.05 | +3.26 ± 0.10 | 9.00 ± 0.09 | 20.80 ± 0.17 | 40.91 ± 0.51 |
| `edge_matched` (`det`) | -0.51 | -0.08 | +0.23 | 6.46 | 14.01 | 44.43 |
| `random_matched` | +0.03 ± 0.02 | -0.01 ± 0.03 | +0.03 ± 0.02 | 4.82 ± 0.02 | 11.04 ± 0.11 | 32.64 ± 0.45 |

![Figure 5. Replay of 102,919 real SkillCorner broadcast camera polygons onto unseen Metrica Game 3.](../reports/figures/phase8/fig5_real_camera_polygon_replay.png)

Real trapezoids replicate both H4 and H6: `KM ARI` (`0.226` / `0.173`) matches worst-case symmetric edge (`0.209` / `0.183`) and falls well below random (`0.380` / `0.370`), while entropy drops (`dH = -0.063` / `-0.138`) and `dM_min` (`0.698` / `0.667`) and `missing_count` (`0.748` / `0.710`) maintain error separation. Because the near sideline (`y < 0`) drops 52.02% of players versus 32.92% on the far sideline (`y ≥ 0`), the true centroid drifts `+3.26 ± 0.10 m` away from the camera in world coordinates. Attacking-direction normalization rotates Period 2 `-x` teams by 180°, completely hiding this systematic camera bias in oriented `dy` (`-0.04 ± 0.05 m`) while `p95` `||Δc||₂` climbs to `20.80 ± 0.17 m` (1.87x random, 1.39x symmetric edge). Uncoupled cross-match replay yields slightly higher dropout (42.45%) than SkillCorner's native camera-present rate (25.13%–38.69%) because random pairing omits operator panning anticipation (and 32% missing-ball frames in Game 3 fall back to team centroid *x*).

### 4.5 Non-Destructive Missing-Position Imputation Baselines

Table 11 and Figure 6 evaluate the three transparent imputation baselines on continuous 25 Hz Metrica Game 3 (`seed = 42`; [`reports/phase9_imputation_eval.json`](../reports/phase9_imputation_eval.json)) across `rand_20` (short ~0.05 s optical flickers), `edge_18m` (multi-second excursions), and a contiguous 10 Hz SkillCorner camera-polygon panning sequence (2.5-frame step). `role_template_fallback` receives an oracle clean-reference eligibility mask to avoid inventing bench players, representing an optimistic upper bound for template filling.

**Table 11.** Non-destructive imputation baselines on continuous Metrica Game 3 (`rand_20`, `edge_18m`, and contiguous `camera_polygon`).

| Regime (Drop %) | Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `dM_min` (`full / shape`) | `AUC_post / raw` (`full`) | `‖Δc‖₂` / `p95` (m) | `dy_world` (m) | Flip % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rand_20` (20.00%) | `unimputed` | 0.0 | 0.615 / 0.610 | 0.392 / 0.374 | 4.12 / 3.94 | 0.734 / 0.734 | 2.61 / 6.45 | -0.01 | 18.67 |
| `rand_20` (20.00%) | `linear_interp` | 100.0 | 0.998 / 1.000 | 0.999 / 1.000 | 2.67 / 2.49 | 0.500 / 0.850 | 0.00 / 0.00 | +0.00 | 0.00 |
| `rand_20` (20.00%) | `const_vel` | 100.0 | 0.997 / 1.000 | 0.998 / 1.000 | 2.67 / 2.49 | 0.500 / 0.559 | 0.00 / 0.00 | +0.00 | 0.01 |
| `rand_20` (20.00%) | `role_template` | 100.0 | -0.001 / 0.608 | -0.002 / 0.441 | 83.46 / 2.37 | 0.500 / 0.508 | 2.52 / 6.61 | -0.04 | 28.51 |
| `edge_18m` (32.64%) | `unimputed` | 0.0 | 0.303 / 0.287 | 0.061 / 0.139 | 5.67 / 5.35 | 0.802 / 0.802 | 5.46 / 12.48 | +0.26 | 37.91 |
| `edge_18m` (32.64%) | `linear_interp` | 0.7 | 0.306 / 0.290 | 0.064 / 0.139 | 5.64 / 5.32 | 0.803 / 0.800 | 5.42 / 12.42 | +0.26 | 37.76 |
| `edge_18m` (32.64%) | `const_vel` | 10.1 | 0.349 / 0.334 | 0.109 / 0.144 | 5.17 / 4.86 | 0.815 / 0.795 | 4.97 / 11.87 | +0.26 | 35.03 |
| `edge_18m` (32.64%) | `role_template` | 100.0 | 0.372 / 0.424 | 0.306 / 0.213 | 5.92 / 1.82 | 0.500 / 0.742 | 5.36 / 12.40 | +0.22 | 51.49 |
| `camera_polygon` (36.82%) | `unimputed` | 0.0 | 0.254 / 0.199 | 0.208 / 0.168 | 5.41 / 5.30 | 0.749 / 0.749 | 8.32 / 20.12 | +2.67 | 37.93 |
| `camera_polygon` (36.82%) | `linear_interp` | 7.8 | 0.283 / 0.229 | 0.220 / 0.187 | 5.22 / 5.11 | 0.761 / 0.748 | 7.81 / 19.51 | +2.56 | 35.64 |
| `camera_polygon` (36.82%) | `const_vel` | 25.2 | 0.357 / 0.315 | 0.284 / 0.246 | 4.76 / 4.62 | 0.792 / 0.734 | 6.52 / 17.66 | +2.11 | 29.44 |
| `camera_polygon` (36.82%) | `role_template` | 94.9 | 0.193 / 0.259 | 0.198 / 0.122 | 14.43 / 2.44 | 0.500 / 0.646 | 8.19 / 20.04 | +2.59 | 55.66 |

![Figure 6. Imputation recovery versus uncertainty-monitor blindness on edge_18m and contiguous camera_polygon.](../reports/figures/phase9/fig6_imputation_recovery_vs_provenance.png)

On contiguous broadcast panning, bounded `constant_velocity_extrapolation` fills 25.2% of dropped player-frames, improves `KM ARI` (`+0.103` `full_raw`, `+0.116` `shape_only`), reduces role flips (`-8.49 pp`), and preserves error monitoring (`AUC_post = 0.792` `full_raw`, `0.756` `shape_only`). Naive `role_template` filling corrupts kinematics through teleport spikes (`dM_min = 83.46` on `rand_20`, `14.43` on `camera_polygon`), suppresses `shape_only` `dM_min` (`5.35 → 1.82` on `edge_18m`, `5.30 → 2.44` on `camera_polygon`), collapses `AUC_post` to `0.500`, fails to reduce centroid drift, and raises Hungarian role flips by `+13.6` to `+17.7 pp`.

### 4.6 Native Tactical Phases and Twenty-Match Confidence Intervals

Each SkillCorner match includes `{id}_phases_of_play.csv` (44 columns) specifying non-overlapping `[frame_start, frame_end)` intervals pairing 8 in-possession (`TIP`) and 8 out-of-possession (`OTIP`) labels. On the initial 3-match pilot (`1996435`: 442 rows, `2015213`: 490, `2017461`: 433; 17,134 finite 1 Hz `camera_present` team-frames; [`reports/phase10_skillcorner_phases.json`](../reports/phase10_skillcorner_phases.json)), Tables 12–14 and Figure 7 evaluate zero-shot transfer from Metrica `G1+G2` (`25 Hz → 10 Hz`), native missingness relative to the provider's `EXTRAPOLATED` upper-bound reference, and bounded `const_vel` (1.5 s) recovery.

**Table 12.** Zero-shot cluster-to-phase transfer on the n = 3 SkillCorner pilot (`G1+G2` Metrica `k = 4`).

| Variant | Target | `n` | Labels | `NMI` (KM / GMM) | `ARI` (KM / GMM) | Purity (KM / GMM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `TIP` (8 phases) | 8,567 | 8 | 0.247 / 0.187 | 0.188 / 0.129 | 0.481 / 0.437 |
| `full_raw` | `OTIP` (8 phases) | 8,567 | 8 | 0.181 / 0.174 | 0.139 / 0.150 | 0.443 / 0.440 |
| `full_raw` | Combined `TIP+OTIP` | 17,134 | 15 | 0.245 / 0.221 | 0.144 / 0.131 | 0.328 / 0.316 |
| `full_raw` | `TIP` vs. `OTIP` | 17,134 | 2 | 0.135 / 0.141 | 0.115 / 0.120 | 0.707 / 0.692 |
| `shape_only` | `TIP` (8 phases) | 8,567 | 8 | 0.253 / 0.124 | 0.186 / 0.083 | 0.480 / 0.410 |
| `shape_only` | `OTIP` (8 phases) | 8,567 | 8 | 0.211 / 0.128 | 0.167 / 0.084 | 0.460 / 0.406 |
| `shape_only` | Combined `TIP+OTIP` | 17,134 | 15 | 0.259 / 0.179 | 0.151 / 0.084 | 0.335 / 0.292 |
| `shape_only` | `TIP` vs. `OTIP` | 17,134 | 2 | 0.139 / 0.149 | 0.127 / 0.092 | 0.699 / 0.679 |

**Table 13.** Pilot n = 3 native missingness and shape bias across 16 SkillCorner `TIP`/`OTIP` phases.

| Poss | Phase | `n` | Missing % | Cov % (≥3) | `b_W` (m) | `b_L` (m) | `‖Δc‖₂` (m) | `p95` (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TIP` | `transition` | 356 | 44.7 | 88.2 | -4.28 | -15.34 | 9.26 | 19.29 |
| `OTIP` | `high_block` | 1,511 | 41.0 | 97.5 | -5.58 | -14.39 | 9.12 | 16.63 |
| `TIP` | `quick_break` | 137 | 39.5 | 98.5 | -5.74 | -17.48 | 9.38 | 17.14 |
| `OTIP` | `defending_transition` | 356 | 35.4 | 98.9 | -4.90 | -17.52 | 8.03 | 18.59 |
| `TIP` | `build_up` | 1,511 | 33.4 | 99.3 | -5.29 | -14.40 | 7.93 | 15.55 |
| `TIP` | `finish` | 1,810 | 31.4 | 99.2 | -3.38 | -13.99 | 6.84 | 15.16 |
| `TIP` | `direct` | 341 | 30.3 | 96.5 | -5.11 | -9.71 | 6.24 | 15.32 |
| `TIP` | `set_play` | 363 | 28.8 | 99.2 | -3.89 | -11.72 | 5.03 | 10.81 |
| `OTIP` | `defending_quick_break` | 137 | 27.1 | 99.3 | -5.55 | -15.80 | 6.58 | 15.09 |
| `OTIP` | `chaotic` | 954 | 26.3 | 99.0 | -3.51 | -9.31 | 4.99 | 12.12 |
| `TIP` | `create` | 3,096 | 25.2 | 99.3 | -3.81 | -8.16 | 5.23 | 13.27 |
| `OTIP` | `defending_direct` | 341 | 25.0 | 98.5 | -2.71 | -9.11 | 5.25 | 13.96 |
| `TIP` | `chaotic` | 954 | 23.9 | 98.6 | -3.09 | -8.09 | 4.35 | 10.70 |
| `OTIP` | `medium_block` | 3,096 | 23.7 | 98.0 | -2.89 | -5.95 | 4.10 | 11.01 |
| `OTIP` | `defending_set_play` | 363 | 17.9 | 99.7 | -1.73 | -4.59 | 2.14 | 7.17 |
| `OTIP` | `low_block` | 1,810 | 17.0 | 99.6 | -2.24 | -7.80 | 3.51 | 11.19 |

**Table 14.** Pilot n = 3 `detected_only` versus bounded `const_vel` (1.5 s) relative to `EXTRAPOLATED`.

| Method | Fill % | Variant | Cov % | `KM ARI` | `GMM ARI` | `dM_min` | `AUC_post` | `AUC_raw` | `AUC_dM` | `‖Δc‖₂` (m) | `p95` (m) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `detected_only` | 0.0 | `full_raw` | 95.8 | 0.388 | 0.312 | 5.30 | 0.743 | 0.743 | 0.684 | 5.66 | 14.34 |
| `detected_only` | 0.0 | `shape_only` | 96.3 | 0.315 | 0.235 | 5.11 | 0.709 | 0.709 | 0.663 | 5.66 | 14.34 |
| `const_vel` (1.5 s) | 18.8 | `full_raw` | 97.5 | 0.474 | 0.379 | 4.85 | 0.772 | 0.738 | 0.704 | 4.86 | 13.47 |
| `const_vel` (1.5 s) | 18.8 | `shape_only` | 97.8 | 0.419 | 0.294 | 4.64 | 0.741 | 0.705 | 0.681 | 4.86 | 13.47 |

![Figure 7. Pilot n = 3 native camera-exit missingness across 16 tactical phases and const_vel recovery.](../reports/figures/phase10/fig7_phase_missingness_and_const_vel.png)

Scaling to all 20 verified SkillCorner matches (118,794 finite 1 Hz camera-present team-frames, zero matches skipped; [`reports/phase13_skillcorner_20m.json`](../reports/phase13_skillcorner_20m.json)) confirms every pilot pattern at match level (`df = 19` Student-*t* 95% CIs; Tables 15–16 and Figure 9). The camera-cut trap accounts for 15.07 ± 0.98% of populated frames (99.70 ± 0.14% extrapolated), and camera-present extrapolation averages 28.65 ± 2.31% (`SD = 4.94%`). Trapezoid widths average `top = 61.85 ± 4.61 m` and `bottom = 18.99 ± 1.54 m`. Near-side (`y < 0`) extrapolation exceeds far-side (`y ≥ 0`) by `+3.25 ± 0.85 pp` (30.20 ± 2.28% vs. 26.95 ± 2.44%), holding in 19 of 20 matches (single exception `2013725`: `-1.2 pp`).

**Table 15.** Comparison of pilot (n = 3) and full-corpus (n = 20) match-level 95% Student-*t* CIs.

| Metric | Phase 10 (n = 3) | Phase 13 (n = 20, 95% CI) | Status |
| --- | ---: | ---: | --- |
| Per-match `TIP transition / OTIP low_block` ratio | 2.6x (44.7 / 17.0%) | 2.60 ± 0.32x (39.9 / 16.4%) | Confirmed |
| Most-missing phase | `TIP transition` (44.7%) | `OTIP high_block` (45.4 ± 2.9%) | Re-ranked |
| Least-missing phase | `OTIP low_block` (17.0%) | `OTIP defending_set_play` (13.6 ± 2.7%) | Re-ranked |
| Zero-shot `TIP` vs. `OTIP` purity (`full_raw / shape`) | 0.707 / 0.699 | 0.730 ± 0.011 / 0.726 ± 0.010 | Strengthened |
| `const_vel` fill % (`max_gap_s = 1.5 s`) | 18.8% | 18.34 ± 0.64% | Stable |
| `full_raw` `KM ARI`: `det → cv` (`Δ`) | 0.388 → 0.474 (+0.086) | 0.375 → 0.461 (+0.086 ± 0.005, 20/20 up) | Universal |
| `shape_only` `KM ARI`: `det → cv` (`Δ`) | 0.315 → 0.419 (+0.104) | 0.298 → 0.398 (+0.100 ± 0.006, 20/20 up) | Universal |
| Mean `‖Δc‖₂` (m): `det → cv` (`Δ`) | 5.66 → 4.86 (-0.80) | 5.93 → 5.10 (-0.83 ± 0.05, 20/20 down) | Universal |
| `const_vel` `AUC_post / AUC_dM` (`full_raw`) | 0.772 / 0.704 | 0.771 ± 0.015 / 0.693 ± 0.013 | Confirmed |
| `const_vel` `AUC_post / AUC_dM` (`shape_only`) | 0.741 / 0.681 | 0.734 ± 0.018 / 0.665 ± 0.014 | Confirmed |

**Table 16.** Full n = 20 match-level missingness and shape bias across 16 phases (`mean ± 95% CI`).

| Poss | Phase | `n` Frames | Missing % | `b_L` (m) | `b_W` (m) | `‖Δc‖₂` (m) | `p95` (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OTIP` | `high_block` | 9,154 | 45.4 ± 2.9 | -15.48 ± 1.18 | -6.56 | 9.97 ± 0.63 | 17.07 |
| `TIP` | `transition` | 2,133 | 39.9 ± 2.8 | -15.60 ± 1.21 | -4.09 | 9.18 ± 0.62 | 19.41 |
| `TIP` | `quick_break` | 980 | 36.8 ± 2.2 | -16.41 ± 1.37 | -4.68 | 8.42 ± 0.59 | 16.07 |
| `TIP` | `build_up` | 9,154 | 35.0 ± 2.9 | -14.98 ± 1.10 | -6.24 | 8.43 ± 0.65 | 16.04 |
| `TIP` | `finish` | 13,571 | 32.9 ± 2.2 | -14.28 ± 0.80 | -4.11 | 7.23 ± 0.35 | 15.79 |
| `TIP` | `direct` | 2,179 | 32.5 ± 2.6 | -10.83 ± 0.98 | -5.20 | 6.83 ± 0.63 | 16.07 |
| `OTIP` | `defending_transition` | 2,133 | 31.9 ± 2.8 | -16.54 ± 1.41 | -4.47 | 7.53 ± 0.66 | 15.40 |
| `OTIP` | `chaotic` | 5,685 | 28.2 ± 2.1 | -10.53 ± 0.71 | -3.67 | 5.84 ± 0.42 | 14.86 |
| `OTIP` | `defending_direct` | 2,179 | 27.7 ± 2.3 | -10.17 ± 1.01 | -3.06 | 5.89 ± 0.55 | 14.67 |
| `OTIP` | `medium_block` | 23,345 | 26.9 ± 3.8 | -6.47 ± 0.95 | -3.49 | 4.73 ± 0.57 | 11.20 |
| `TIP` | `set_play` | 2,350 | 26.7 ± 2.7 | -10.12 ± 0.95 | -3.14 | 4.45 ± 0.46 | 9.90 |
| `TIP` | `create` | 23,345 | 26.6 ± 3.3 | -8.47 ± 1.10 | -4.54 | 5.70 ± 0.63 | 12.61 |
| `OTIP` | `defending_quick_break` | 980 | 24.8 ± 2.6 | -12.34 ± 1.32 | -4.97 | 5.63 ± 0.58 | 12.16 |
| `TIP` | `chaotic` | 5,685 | 24.6 ± 2.1 | -9.66 ± 0.76 | -3.07 | 4.95 ± 0.40 | 12.51 |
| `OTIP` | `low_block` | 13,571 | 16.4 ± 2.4 | -7.43 ± 0.92 | -2.22 | 3.41 ± 0.41 | 10.10 |
| `OTIP` | `defending_set_play` | 2,350 | 13.6 ± 2.7 | -2.65 ± 0.74 | -1.20 | 1.59 ± 0.36 | 6.12 |

![Figure 9. Full n = 20 SkillCorner match-level 95% Student-t confidence intervals.](../reports/figures/phase13/fig9_skillcorner_20m_cis.png)

### 4.7 Temporally Correlated Noise and Model-Initialization Variance

Tables 17–18 and Figure 8 evaluate temporally correlated AR(1) jitter ($e_t = \rho e_{t-1} + \sqrt{1 - \rho^2}\,\varepsilon_t$, $\varepsilon_t \sim \mathcal{N}(0,\sigma^2)$, reset across period and frame breaks, 3 seeds `[42–44]`) and model-initialization variance across 5 training seeds (`[42–46]`, fixed `mask_seed = 42`; [`reports/phase11_robustness_bundle.json`](../reports/phase11_robustness_bundle.json)).

**Table 17.** Temporally correlated AR(1) jitter ablation on unseen Metrica Game 3 (3 seeds).

| Variant | Condition | `KM ARI` | `GMM ARI` | `MAE_S` (m/s) | `H_deg` | `dM_min` | `AUROC(H)` | `AUROC(dM)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_raw` | `σ=0.5, ρ=0.00` (i.i.d.) | -0.000 ± 0.000 | -0.000 ± 0.000 | 8.97 ± 0.01 | 0.001 ± 0.000 | 8.26 ± 0.01 | 0.501 ± 0.006 | 0.424 ± 0.004 |
| `full_raw` | `σ=0.5, ρ=0.90` | 0.084 ± 0.005 | 0.014 ± 0.000 | 3.02 ± 0.01 | 0.261 ± 0.004 | 3.66 ± 0.00 | 0.464 ± 0.004 | 0.523 ± 0.010 |
| `full_raw` | `σ=0.5, ρ=0.98` | 0.678 ± 0.009 | 0.762 ± 0.006 | 0.91 ± 0.01 | 0.367 ± 0.001 | 2.80 ± 0.00 | 0.840 ± 0.006 | 0.529 ± 0.005 |
| `full_raw` | `σ=1.0, ρ=0.00` (i.i.d.) | 0.000 ± 0.000 | 0.000 ± 0.000 | 19.94 ± 0.02 | 0.000 ± 0.000 | 18.68 ± 0.02 | 0.500 ± 0.001 | 0.461 ± 0.007 |
| `full_raw` | `σ=1.0, ρ=0.90` | -0.002 ± 0.000 | -0.000 ± 0.000 | 7.57 ± 0.02 | 0.003 ± 0.000 | 7.02 ± 0.02 | 0.534 ± 0.006 | 0.412 ± 0.008 |
| `full_raw` | `σ=1.0, ρ=0.98` | 0.137 ± 0.002 | 0.057 ± 0.004 | 2.65 ± 0.01 | 0.319 ± 0.003 | 3.49 ± 0.00 | 0.486 ± 0.005 | 0.530 ± 0.009 |
| `full_savgol` | `σ=0.5, ρ=0.00` (i.i.d.) | 0.446 ± 0.004 | 0.529 ± 0.012 | 1.46 ± 0.00 | 0.407 ± 0.001 | 3.00 ± 0.00 | 0.717 ± 0.007 | 0.531 ± 0.004 |
| `full_savgol` | `σ=0.5, ρ=0.90` | 0.516 ± 0.005 | 0.608 ± 0.001 | 1.30 ± 0.00 | 0.398 ± 0.004 | 2.94 ± 0.00 | 0.758 ± 0.005 | 0.532 ± 0.006 |
| `full_savgol` | `σ=0.5, ρ=0.98` | 0.853 ± 0.005 | 0.889 ± 0.005 | 0.42 ± 0.00 | 0.328 ± 0.001 | 2.68 ± 0.00 | 0.909 ± 0.003 | 0.514 ± 0.009 |
| `full_savgol` | `σ=1.0, ρ=0.00` (i.i.d.) | 0.006 ± 0.000 | -0.011 ± 0.000 | 4.05 ± 0.01 | 0.112 ± 0.003 | 4.26 ± 0.00 | 0.519 ± 0.007 | 0.469 ± 0.008 |
| `full_savgol` | `σ=1.0, ρ=0.90` | 0.025 ± 0.001 | -0.011 ± 0.000 | 3.64 ± 0.01 | 0.162 ± 0.003 | 4.01 ± 0.00 | 0.487 ± 0.003 | 0.492 ± 0.011 |
| `full_savgol` | `σ=1.0, ρ=0.98` | 0.522 ± 0.011 | 0.598 ± 0.006 | 1.25 ± 0.00 | 0.398 ± 0.003 | 2.94 ± 0.00 | 0.766 ± 0.007 | 0.519 ± 0.003 |
| `shape_only` | `σ=0.5, ρ=0.00 / 0.90 / 0.98` | 0.945 / 0.947 / 0.946 | 0.893 / 0.897 / 0.894 | n/a | 0.373 | 2.50 | 0.907 / 0.906 / 0.907 | 0.470 / 0.489 / 0.486 |
| `shape_only` | `σ=1.0, ρ=0.00 / 0.90 / 0.98` | 0.890 / 0.893 / 0.892 | 0.797 / 0.795 / 0.796 | n/a | 0.373–0.374 | 2.52 | 0.869 / 0.875 / 0.871 | 0.483 / 0.485 / 0.484 |

**Table 18.** Model-initialization variance across 5 `G1+G2` training seeds (`[42–46]`).

| Variant | Clean `G3` Sil (`KM / GMM`) | `KM ARI`: `edge_22m` vs. `rand_30` (gap) | `GMM ARI`: `edge_22m` vs. `rand_30` (gap) |
| --- | --- | --- | --- |
| `full_raw` | 0.213 ± 0.000 / 0.200 ± 0.000 | 0.429 ± 0.000 vs. 0.479 ± 0.000 (-0.050, 5/5 edge<rand) | 0.242 ± 0.003 vs. 0.224 ± 0.001 (+0.018, 0/5 edge<rand) |
| `shape_only` | 0.234 ± 0.001 / 0.146 ± 0.039 | 0.415 ± 0.001 vs. 0.479 ± 0.002 (-0.064, 5/5 edge<rand) | 0.191 ± 0.046 vs. 0.258 ± 0.003 (-0.067 ± 0.043, 4/5 edge<rand) |

![Figure 8. AR(1) temporally correlated jitter and 5-seed model-initialization variance.](../reports/figures/phase11/fig8_correlated_noise_and_init_var.png)

Temporal correlation dampens finite-difference error roughly as $\sqrt{1-\rho^2}$: at `σ = 0.5 m` and `ρ = 0.98`, `full_raw` `MAE_S` drops nearly 10x (`8.97 → 0.91 m/s`) and `KM ARI` rises from `-0.000` to `0.678` (`full_savgol`: `0.853`). At `σ = 1.0 m`, however, even smooth `ρ = 0.98` drift leaves `full_raw` severely degraded (`KM ARI = 0.137`, `MAE_S = 2.65 m/s`). Across initialization seeds, `edge_22m < rand_30` holds for 5/5 seeds on K-Means for both variants (`SD ≤ 0.002`), while `shape_only` GMM exhibits modest EM sensitivity (`clean sil SD = 0.039`, 4/5 edge<rand).

### 4.8 Targeted Multi-Second Masked Temporal Modeling and Linear Ablation

Bounded `const_vel` (1.5 s) leaves roughly 82% of native SkillCorner gaps untouched. On the 14/3/3 match-level SkillCorner split (`best epoch = 41/45`, `val_nll = 3.460`, `cal_scale = 1.033`; [`reports/phase15_temporal_eval.json`](../reports/phase15_temporal_eval.json), [`reports/phase15_5_linear_ablation.json`](../reports/phase15_5_linear_ablation.json)), Tables 19–20 and Figure 10 compare the pure-NumPy heteroscedastic MLP against zero-anchor hold, damped velocity alone, paired common-observed centroid translation (`Δc_{0,t}`), and their naive sum (`linear_damped + Δc_{0,t}`).

**Table 19.** Held-out `OBSERVED`-only RMSE decomposition (`n = 12,000`, `1.5–15.0 s`).

| Model / Ablation | Overall RMSE (m) | `1.5–3.0 s` | `3.0–6.0 s` | `6.0–15.0 s` | Share of MLP Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zero_anchor` (`Δx = Δy = 0`) | 15.87 | 6.06 | 11.10 | 19.65 | 0.0% |
| `damped_vel_only` (`τ = 2.5 s`) | 14.37 | 3.37 | 8.54 | 18.34 | 16.3% |
| `delta_c_only` (`Δc_{0,t}` common teammates) | 8.22 | 3.83 | 6.53 | 9.88 | 83.8% |
| `linear_damped + Δc_{0,t}` (naive sum) | 9.41 | 4.43 | 7.68 | 11.25 | 70.7% |
| `const_vel + MLP` (30-D heteroscedastic) | 6.73 | 2.09 | 4.68 | 8.40 | 100.0% |

**Table 20.** Downstream tactical and provenance comparison on multi-second gaps (`gt_1p5s_frames`).

| Testbed | Method | Fill % | `KM ARI` (`full / shape`) | `GMM ARI` (`full / shape`) | `‖Δc‖₂` / `p95` (m) | `dy_world` (m) | Flip % | `AUC_post / raw / σ` (`full`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SkillCorner 3 test *(vs. `EXTRAPOLATED`)* | `unimputed` | 0.0 | 0.313 / 0.262 | 0.214 / 0.127 | 7.15 / 16.01 | +0.04 | 40.13 | 0.652 / 0.652 / n/a |
| SkillCorner 3 test | `const_vel` (1.5 s) | 17.8 | 0.371 / 0.339 | 0.241 / 0.147 | 6.37 / 14.89 | +0.16 | 36.33 | 0.664 / 0.641 / n/a |
| SkillCorner 3 test | `linear_damped + Δc` | 79.2 | 0.567 / 0.621 | 0.444 / 0.312 | 2.71 / 8.25 | +0.01 | 14.86 | 0.552 / 0.613 / 0.634 |
| SkillCorner 3 test | `const_vel + MLP` | 79.2 | 0.661 / 0.709 | 0.560 / 0.422 | 1.92 / 6.49 | +0.10 | 11.33 | 0.600 / 0.604 / 0.680 |
| G3 `camera_polygon` *(optical GT)* | `unimputed` | 0.0 | 0.142 / 0.091 | 0.119 / 0.096 | 10.15 / 21.01 | +3.68 | 50.38 | 0.662 / 0.662 / n/a |
| G3 `camera_polygon` | `const_vel` (1.5 s) | 24.4 | 0.199 / 0.160 | 0.146 / 0.128 | 8.52 / 18.97 | +3.05 | 43.42 | 0.674 / 0.635 / n/a |
| G3 `camera_polygon` | `linear_damped + Δc` | 88.0 | 0.424 / 0.497 | 0.336 / 0.327 | 3.00 / 8.52 | +0.55 | 16.92 | 0.598 / 0.610 / 0.635 |
| G3 `camera_polygon` | `const_vel + MLP` | 88.0 | 0.444 / 0.492 | 0.387 / 0.351 | 2.67 / 8.08 | +0.76 | 15.01 | 0.630 / 0.627 / 0.689 |
| G3 `edge_18m` *(optical GT)* | `unimputed` | 0.0 | 0.249 / 0.228 | 0.039 / 0.148 | 6.04 / 12.85 | +0.27 | 42.43 | 0.764 / 0.764 / n/a |
| G3 `edge_18m` | `const_vel` (1.5 s) | 10.1 | 0.293 / 0.272 | 0.073 / 0.150 | 5.53 / 12.42 | +0.26 | 39.71 | 0.777 / 0.758 / n/a |
| G3 `edge_18m` | `linear_damped + Δc` | 60.1 | 0.332 / 0.339 | 0.256 / 0.139 | 3.33 / 8.38 | +0.25 | 22.29 | 0.672 / 0.655 / 0.672 |
| G3 `edge_18m` | `const_vel + MLP` | 60.1 | 0.388 / 0.397 | 0.342 / 0.165 | 2.79 / 7.41 | +0.23 | 21.82 | 0.763 / 0.715 / 0.774 |

![Figure 10. Heteroscedastic masked temporal MLP versus const_vel on multi-second gaps > 1.5 s.](../reports/figures/phase15/fig10_temporal_model_vs_const_vel.png)

Two findings stand out. First, summing `linear_damped` and `Δc_{0,t}` (9.41 m RMSE) performs worse than `delta_c_only` (8.22 m) at every horizon because exit velocity correlates positively with collective team movement, double-counting translation. Second, paired `Δc_{0,t}` accounts for 83.8% of total RMSE reduction (67.6% of `full_raw` `KM ARI` gain on SkillCorner, 91.8% on G3 `camera_polygon`, and 41.1% on `edge_18m`). The MLP removes an additional 1.49 m over `delta_c_only` (2.68 m over `linear_damped + Δc_{0,t}`; zero-shot G3 RMSE `7.25` vs. `10.17 m` on `edge_18m`, `8.14` vs. `9.85 m` on `camera_polygon`), improves `GMM ARI` (`+0.116` SC, `+0.086` `edge_18m`, `+0.051` `camera_polygon`), and provides calibrated state-aware uncertainty (`r = 0.607`, `ρ = 0.673`, `cov68: 0.699→0.720`, `cov90: 0.881→0.894`, vs. horizon-only `sqrt(h)` `r = 0.431`, `ρ = 0.457`), lifting `AUC_σ` above linear by `+0.046` to `+0.102`.

### 4.9 End-to-End Broadcast Computer Vision Pipeline Audit

Running Phase 16B on `sample_clip.mp4` (30.0 s, 750 frames, 1920 × 1080, 25.0 fps; 53.4 s on MPS; [`reports/phase16b_cv_audit.json`](../reports/phase16b_cv_audit.json)) produced 750/750 valid homographies. Frame-0 `H_0` achieved 0.365 m center-circle radial RMSE (2,030 inliers), and pitch-plane PyrLK propagation (`inliers`: min 90, median 170, max 449) yielded a frame-to-frame median residual of 0.164 px (0.0071 m; p95 = 0.336 px / 0.0139 m across frames 1–749). Note that this metric captures frame-to-frame jitter rather than cumulative drift; visual overlays in Figure 11 confirm stable pitch alignment at `t = 0, 10, 20, 30 s`. Jersey clustering keyed on lowest HSV saturation `S` separated `team_white` (10.25/fr), `team_lime` (10.76/fr), and `unknown` referees, goalkeeper, and staff (2.45/fr; `TEAM_UNRESOLVED = 748/750`). All 17,588 player cells entered `TrackingData` as `OBSERVED` (`EstimateSource.NONE`, zero model-estimated or extrapolated cells).

![Figure 11. Four-frame homography and HSV-saturation jersey-cluster overlay on sample_clip.mp4.](../reports/figures/phase16/fig11_phase16b_cv_overlay_check.png)

In Phase 16C ([`reports/phase16c_cv_downstream.json`](../reports/phase16c_cv_downstream.json); Figure 12), downstream spatial metrics were valid on 750/750 frames (`team_white`: `W_trim = 45.47 m`, `L_trim = 33.58 m`, `spread = 18.10 m`, `convex_hull = 1,255.22 m²`; `team_lime`: `W_trim = 33.43 m`, `L_trim = 27.18 m`, `spread = 13.58 m`, `convex_hull = 769.88 m²`; attacking directions applied on an in-memory view labeled `inferred_gk`). Zero-shot projection onto the frozen Metrica `G1+G2` `k = 4` baseline occupied all four clusters (`full_raw`: 58/60 valid, `KM = {0:14, 1:10, 2:15, 3:19}`, `dM_min med = 3.21`, `p95 = 4.60`, `H = 0.418`; `shape_only`: 60/60 valid, `KM = {0:7, 1:18, 2:22, 3:13}`, `dM_min med = 3.12`, `p95 = 3.92`, `H = 0.283`). Auditing the 101 raw ByteTrack slots (0 internal gaps > 1.5 s, 62 trailing dead ends) revealed that unguarded `const_vel` placed 1,958 of 2,333 fills (83.9%) onto trailing dead IDs, while unguarded MLP placed 15,579 of 15,579 fills (100.0%) onto dead IDs. On a controlled 4.0 s mask of the longest continuous tracklet `trk_16` (`12.0–15.96 s`, zero CV training data), `const_vel` (≤ 1.5 s, 37 fr) achieved RMSE = 1.32 m and MLP (> 1.5 s, 63 fr) achieved 4.58 m versus zero-anchor 5.80 m (with mean `σ_cal = 1.74 m`).

![Figure 12. Phase 16C end-to-end team metrics, active player counts, PyrLK residual, and dM_min uncertainty.](../reports/figures/phase16/fig12_phase16c_cv_end_to_end.png)

Phase 16D ([`reports/phase16d_cv_audit.json`](../reports/phase16d_cv_audit.json), [`reports/phase16d_cv_downstream.json`](../reports/phase16d_cv_downstream.json); Figure 13 and Table C1) remediated fragmentation and ball coverage without altering `sample_clip.json`. Hungarian stitching reduced track slots from 101 to 55 (46 merges, 0 overlaps; `team_white 48→27`, `team_lime 35→18`, `unknown 18→10`), retaining 18 brief `< 1 s` fragments honestly. The dead-ID boundary guard eliminated all trailing fills (`const_vel`: `1,958 → 0`, keeping 900 internal fills; MLP: `15,579 → 0`, keeping 314 internal fills). Tiled 2x2 ball detection (removing 207 static painted-spot false positives; `med = 7.49 m/s`, `max = 35.19 m/s`) increased directly `OBSERVED` ball coverage from 33/750 (4.4%) to 487/750 (64.9%), with 234 sidecar `INTERPOLATED ≤ 1.0 s` bridges (96.1% combined coverage) and `BALL_UNRESOLVED` reduced from 717 to 263/750. Zero-shot `dM_min` medians remained identical (`3.21 / 3.12`).

![Figure 13. Phase 16D before-vs-after remediation on sample_clip.mp4.](../reports/figures/phase16/fig13_phase16d_before_after.png)

Phase 16E evaluated shot-boundary detection, replay rejection, per-shot `H_0` re-anchoring, and cut-gated stitching on a synthetic 24.0 s (600-frame) clip constructed via [`scripts/build_phase16e_synthetic_clip.py`](../scripts/build_phase16e_synthetic_clip.py) from `sample_clip.mp4`: three tactical segments (`0–149`, `225–374`, `450–599`; 450 fr) interleaved with a 4x warm-graded close-up crop (`150–224`) and a heavily blurred dark replay block (`375–449`; 150 fr), giving ground-truth cuts at `[150, 225, 375, 450]`. Running the cut-aware pipeline (77.13 s on MPS; [`reports/phase16e_cv_audit.json`](../reports/phase16e_cv_audit.json), [`reports/phase16e_cv_downstream.json`](../reports/phase16e_cv_downstream.json); Figure 14 and Table C2) detected all four cuts exactly (`P/R/F1 = 1.00 / 1.00 / 1.00`), classified tactical versus replay frames at 100.0% accuracy (`TP = 450`, `TN = 150`, `FP = 0`, `FN = 0`), stitched `146 → 131` slots (15 merges, 0 overlaps, zero slots spanning detected or ground-truth cuts), and reverted 2,994 trailing `const_vel` fills (362 internal kept). Per-shot `H_0` re-anchors fired at frames `[0, 279, 532]`, leaving 314/600 (52.3%) valid homographies (PyrLK median `0.0202 m`, `p95 = 0.0383 m`, `0.210 px`) and 286/600 `NO_HOMOGRAPHY` frames (150 replay frames plus 136 tactical frames—54 in shot 2 and 82 in shot 4—awaiting sufficient Hough pitch lines). Ball `OBSERVED` coverage reached 237/600 (39.5%; `BALL_UNRESOLVED = 363`, `TEAM_UNRESOLVED = 449`).

![Figure 14. Phase 16E synthetic camera-cut, replay rejection, and per-shot re-anchoring timelines.](../reports/figures/phase16/fig14_phase16e_cut_stress_test.png)

Table 21 consolidates the principal verified claims across Phases 3–16E.

**Table 21.** Consolidated empirical findings matrix.

| Core Claim | Verified Metric | Dataset / Split | Figure(s) |
| --- | --- | --- | --- |
| Structured edge dropout exceeds random dropout (H4) | `edge_22m` vs. `rand_30`: `KM ARI` 0.429 vs. 0.488 ± 0.006 (-10.1 SD, 5/5 init seeds); role flips 28.18% vs. 25.17 ± 0.20% (+15.3 SD) | `G1+G2` CSV → `G3` EPTS | `fig1`, `fig4`, `fig8` |
| Perspective trapezoid creates hidden `dy_world` drift | Near 52.0% vs. far 32.9% dropped; `dy_world = +3.26 ± 0.10 m` (oriented `dy = -0.04 m`); `p95 = 20.80 m` | 102,919 SkillCorner polys → `G3` | `fig5` |
| Native missingness is tactically non-random | `OTIP high_block` 45.4 ± 2.9% vs. `defending_set_play` 13.6 ± 2.7% (3.34x); `TIP transition / low_block = 2.60 ± 0.32x`; 19/20 near > far (+3.25 ± 0.85 pp) | 20 SkillCorner A-League matches | `fig7`, `fig9` |
| Entropy fails off-manifold; `dM_min` / `miss` hold (H6) | `edge_18m`: `AUROC(H) = 0.364–0.502`, `dM_min = 0.762–0.770`, `miss = 0.801–0.812`; `shape_only` noise 0.5 m: `H = 0.907` | `G1+G2` → `G3` EPTS | `fig2` |
| Bounded `const_vel` preserves monitoring; templates blind it | 20/20 matches improved (`ΔKM ARI +0.086 ± 0.005`, `AUC_post = 0.771`); `role_template` blinds `AUC_post` (0.500) | `G3` replay & 20 SkillCorner | `fig6`, `fig7`, `fig9` |
| Collective translation dominates multi-second recovery | `Δc_{0,t}` captures 83.8% RMSE gain (8.22 vs. 6.73 m MLP); naive sum double-counts (9.41 m) | 14/3/3 SkillCorner & `G3` | `fig10` |
| Raw ByteTrack triggers dead-ID extrapolation | 1,958/2,333 (83.9%) `const_vel` and 15,579/15,579 (100%) MLP fills on dead IDs; guard cuts both to 0 | `sample_clip.mp4` (Phase 16C/D) | `fig12`, `fig13` |
| Tiled detection & cut gating lift CV reliability | Ball `OBSERVED` 4.4% → 64.9% (96.1% w/ sidecar); synthetic cuts `P/R/F1 = 1.00`, 0 cross-cut slots | `sample_clip.mp4` & synthetic splice | `fig13`, `fig14` |

---

## 5. Discussion

Taken together, the results directly answer RQ1–RQ3 and substantiate the thesis statement.

On **RQ1 (Observability Bias)**, partial observability in football broadcast video is neither uniform nor benign. Symmetric edge truncation consistently inflicts larger clustering and role-assignment errors than higher-rate random dropout across masking seeds and initialization seeds. On real broadcast geometry, two effects compound this bias. First, the foreground perspective trapezoid cuts off far more of the near sideline than the far sideline (`+3.25 ± 0.85 pp` across 19/20 SkillCorner matches), producing `+3.26 ± 0.10 m` of world-frame centroid drift that standard attacking-direction rotation erases from diagnostic averages. Second, stretched tactical phases (`OTIP high_block`, `TIP transition`, `TIP quick_break`) suffer up to 3.34x more missingness than compact phases (`low_block`, `defending_set_play`). Any study aggregating event frequencies or team shapes from raw broadcast detections without phase-stratified missingness reporting will systematically under-sample transitions and high presses.

On **RQ2 (Uncertainty and Error Detection)**, no single scalar uncertainty score suffices across all shift regimes. Under off-manifold player dropout (`edge_18m`, real camera polygons, and native SkillCorner gaps), GMM predictive entropy decreases as error rates exceed 60%, making entropy unreliable or inverted. In those regimes, feature-space Mahalanobis distance (`dM_min`) and the trivial `missing_count` baseline remain effective because they directly measure displacement away from the complete-play training manifold. Conversely, when small isotropic noise leaves feature vectors on-manifold (`shape_only` noise), `dM_min` sits near chance while entropy detects boundary crossings accurately. Practical systems should therefore monitor multiple orthogonal signals—entropy, `dM_min`, explicit missingness, and heteroscedastic model uncertainty `σ`—rather than trusting in-distribution posterior confidence alone.

On **RQ3 (Provenance-Preserving Reconstruction)**, separating *how* a coordinate was obtained from *what* its numerical value happens to be matters as much as the imputer itself. Bounded `const_vel` (1.5 s) consistently improves all 20 SkillCorner matches while keeping downstream monitors informative. By contrast, template fallback (`role_template`) destroys kinematic features via teleport spikes, suppresses `shape_only` `dM_min`, worsens role flips by double digits, and reduces `AUC_post` to chance (0.500). For longer gaps (`> 1.5 s`), pairing common-observed teammate centroid translation (`Δc_{0,t}`) eliminates camera-pan composition shifts and accounts for most of the recoverable error; learned temporal models should be judged on residual accuracy beyond `Δc_{0,t}` and uncertainty calibration rather than raw improvement over a static anchor.

Translating these findings onto raw broadcast video exposed an engineering trap rarely visible in curated tracking benchmarks. Because raw ByteTrack outputs fragment continuously moving players into short IDs (101 slots across 30 s, zero internal gaps > 1.5 s, 62 trailing dead ends), applying unguarded forward imputation to raw tracker arrays produces pure artifact: 83.9% of `const_vel` fills and 100.0% of MLP fills propagated dead tracklet IDs after players had already been reassigned to new IDs. Offline cut-gated Hungarian stitching (`101 → 55` slots) paired with an explicit internal-gap boundary guard eliminates dead-ID extrapolation completely without erasing real detections. Equally consequential, standard full-frame COCO `yolo11n` detection observed the ball in only 4.4% of frames (`717/750` `BALL_UNRESOLVED`). Moving to 2x2 overlapping tiled inference with static false-positive removal and kinematic DP linking lifted directly observed ball coverage nearly fifteenfold to 64.9% (96.1% with isolated sidecar bridges), turning ball-contextual analytics from largely unusable to empirically viable on commodity Apple Silicon hardware.

---

## 6. Limitations and Threats to Validity

Several methodological and empirical limitations constrain the scope of our conclusions:

1. **Single league and limited real video sample.** All 20 SkillCorner matches come from one competition (2024/2025 Australian A-League), and Metrica provides three anonymized matches. Generalization to European top-flight leagues, variable broadcast camera heights, and denser press structures remains unverified. The raw broadcast CV audit rests on a single continuous 30.0 s Bundesliga clip (`sample_clip.mp4`) with an assumed 105 × 68 m pitch scale; `18` brief `< 1 s` flicker/duplicate tracklet fragments remain inside the 55 stitched slots.
2. **Synthetic camera-cut evaluation (Phase 16E).** Because no second multi-cut broadcast clip was present locally, Phase 16E used segments spliced synthetically from `sample_clip.mp4`. This validates abrupt histogram/luma cuts, replay rejection, per-shot re-anchoring, and cut-gated stitching, but does not test gradual dissolves, cross-fades, crowd cutaways, multi-camera score-bug transitions, or cross-match lighting variation. Moreover, the generic Hough `_auto_anchor_homography` fallback left 136 tactical frames unprojected (`NO_HOMOGRAPHY`) until sufficient field lines entered view.
3. **Unknown short-clip attacking direction.** On Phase 16E's short segmented clip, `load_broadcast_cv_clip` kept `inferred_attack_direction` unknown under DEC-008 rather than extrapolating a full-match heuristic. Consequently, `def_line_back4_mean` evaluated to `NaN` and `zeroshot_shape_only` remained `{}` honestly.
4. **Out-of-distribution uncertainty under-coverage.** On the controlled 4.0 s mask of `trk_16` in `sample_clip.mp4` (zero broadcast-CV training data), the SkillCorner-trained MLP improved RMSE over zero-anchor hold (`4.58` vs. `5.80 m`) but under-covered the error (`σ_cal = 1.74 m`, ~2.6x under-coverage). Single-tracklet OOD calibration requires real optical-ground-truth video clips to quantify systematically.
5. **Provider-derived references and heuristics.** SkillCorner's `EXTRAPOLATED` upper bound is model-estimated rather than optical ground truth, and `phases_of_play.csv` labels are Game Intelligence annotations. Metrica goalkeeper identities, attacking directions (`inferred_gk`), substitution boundaries, and `PlayState` labels (`ACTIVE_ESTIMATED`) are derived heuristics. Nonuniform ball missingness (32%–41%) in Metrica is not conclusively proven MNAR from raw CSVs alone, and legacy `y = ±0.05` clamping hits lack provider documentation.
6. **Simplified perturbation models.** Phase 11 AR(1) noise acts independently per player rather than representing shared camera-homography covariance across all players simultaneously. Phase 9 `role_template_fallback` received an oracle clean-reference eligibility mask, and uncoupled cross-match polygon replay omitted operator panning anticipation.

---

## 7. Conclusion and Future Work

This study introduced DEC-008, a provenance-preserving evaluation contract spanning curated tracking schemas and raw broadcast video, and benchmarked tactical pattern discovery, error detection, and imputation across 23 tracking matches, one real 30.0 s broadcast clip, and a synthetic camera-cut stress test. The empirical record shows that partial observability creates severe, tactically structured distortions—including a 3.34x phase-missingness spread, hidden world-frame lateral drift (`+3.26 ± 0.10 m`), role swaps among visible players, entropy miscalibration under edge truncation, and rampant dead-ID extrapolation on raw ByteTrack tracks. Preserving `ObservationStatus`, `EstimateSource`, and `HomographyQualityFlag` metadata throughout the pipeline enables practical remedies—bounded constant-velocity extrapolation, paired collective-translation modeling, cut-gated Hungarian stitching, internal-gap guarding, and 2x2 tiled ball detection—without disguising missingness or blinding uncertainty monitors.

Future work should proceed along four concrete tracks: (1) evaluate Phase 16E shot-boundary detection and a learned pitch-keypoint calibrator (e.g., BHITK/BroadTrack-style) on real multi-minute, multi-camera broadcast matches with optical ground truth; (2) replace isotropic AR(1) jitter with shared camera-homography covariance derived directly from calibration residuals; (3) expand the tracking corpus across additional competitions beyond the A-League to verify cross-league phase-missingness intervals; and (4) complete verification of the remaining `[TODO: verify citation]` literature items covering conformal shift prediction, 3D camera calibration suites, and pitch-control visibility bias before final journal submission.

---

## References

[1] A. Bialkowski, P. Lucey, P. Carr, Y. Yue, S. Sridharan, and I. Matthews, "Large-Scale Analysis of Soccer Matches Using Spatiotemporal Tracking Data," in *Proc. IEEE International Conference on Data Mining (ICDM)*, 2014.

[2] V. Somers, V. Joos, A. Cioppa, S. Giancola, et al., "SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap," in *Proc. IEEE/CVF CVPR Workshops (CVPRW)*, 2024. Available: [https://arxiv.org/abs/2404.11335](https://arxiv.org/abs/2404.11335).

[3] P. J. Claasen and J. P. de Villiers, "Video-based Sequential Bayesian Homography Estimation for Soccer Field Registration," *arXiv preprint arXiv:2311.10361*, submitted Nov. 2023, revised May 2024. Available: [https://arxiv.org/abs/2311.10361](https://arxiv.org/abs/2311.10361).

[4] F. Magera, T. Hoyoux, O. Barnich, and M. Van Droogenbroeck, "BroadTrack: Broadcast Camera Tracking for Soccer," in *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2025. Available: [https://arxiv.org/abs/2412.01721](https://arxiv.org/abs/2412.01721).

[5] K. Lee, K. Lee, H. Lee, and J. Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018. Available: [https://arxiv.org/abs/1807.03888](https://arxiv.org/abs/1807.03888).

[6] Y. Ovadia, E. Fertig, J. Ren, Z. Nado, D. Sculley, S. Nowozin, J. V. Dillon, B. Lakshminarayanan, and J. Snoek, "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019. Available: [https://arxiv.org/abs/1906.02530](https://arxiv.org/abs/1906.02530).

[7] H.-J. Choi, H. Kim, M. Lee, M. Jeong, C.-J. Kim, J. Yoon, and S.-K. Ko, "Trajectory Imputation in Multi-Agent Sports with Derivative-Accumulating Self-Ensemble," *arXiv preprint arXiv:2408.10878*, 2024. Available: [https://arxiv.org/abs/2408.10878](https://arxiv.org/abs/2408.10878).

---

## Appendix A. Reproducibility Table (Phases 3–16E)

All commands execute from the repository root with `.venv/bin/python`. Every referenced JSON artifact and PNG figure exists on disk and is non-empty (`2026-12-23`).

**Table A1.** Reproducibility manifest covering experimental phases 3 through 16E.

| Phase | Script Command | Seed(s) | Runtime (s) | Output JSON | Figure(s) |
| --- | --- | --- | ---: | --- | --- |
| 3 / 3.5 | `.venv/bin/python scripts/run_phase3_baseline.py` / `run_phase3_ablations.py` | 42 | stdout | *(printed tables)* | — |
| 4.5 | `.venv/bin/python scripts/run_phase4_3match_eval.py` + `plot_phase4_figures.py` | 42 | 253.87 | [`phase4_3match_results.json`](../reports/phase4_3match_results.json) | `fig1`, `fig2`, `fig3` |
| 5 | `.venv/bin/python scripts/run_phase5_ood_auroc.py` | 42 | 158.64 | [`phase5_ood_auroc.json`](../reports/phase5_ood_auroc.json) | — |
| 5.5 | `.venv/bin/python scripts/run_phase5_5_temporal_and_composite.py` | `train=101`, `test=42` | 80.67 | [`phase5_5_results.json`](../reports/phase5_5_results.json) | — |
| 6 / 6.5 | `.venv/bin/python scripts/run_phase6_roles.py` + `plot_phase6_figure.py` | 42 | 4.97 | [`phase6_role_bias_results.json`](../reports/phase6_role_bias_results.json) | `fig4` |
| 7 | `.venv/bin/python scripts/run_phase7_multiseed_ci.py` | `[42, 43, 44, 45, 46]` | 88.32 | [`phase7_multiseed_ci.json`](../reports/phase7_multiseed_ci.json) | — |
| 8.5 / 8.6 | `.venv/bin/python scripts/run_phase8_camera_polygon_replay.py` + `plot_phase8_figure.py` | `[42, 43, 44, 45, 46]` | 65.81 | [`phase8_camera_polygon_replay.json`](../reports/phase8_camera_polygon_replay.json) | `fig5` |
| 9 / 9.5 | `.venv/bin/python scripts/run_phase9_imputation_eval.py` + `plot_phase9_figure.py` | 42 | 244.38 | [`phase9_imputation_eval.json`](../reports/phase9_imputation_eval.json) | `fig6` |
| 10 / 10.5 | `.venv/bin/python scripts/run_phase10_skillcorner_phases.py` + `plot_phase10_figure.py` | 42 | 65.23 | [`phase10_skillcorner_phases.json`](../reports/phase10_skillcorner_phases.json) | `fig7` |
| 11 | `.venv/bin/python scripts/run_phase11_robustness_bundle.py` + `plot_phase11_figure.py` | noise `[42–44]`, init `[42–46]` | 140.80 | [`phase11_robustness_bundle.json`](../reports/phase11_robustness_bundle.json) | `fig8` |
| 13 | `.venv/bin/python scripts/run_phase13_skillcorner_20m.py` + `plot_phase13_figure.py` | 42 | 107.00 | [`phase13_skillcorner_20m.json`](../reports/phase13_skillcorner_20m.json) | `fig9` |
| 15 | `.venv/bin/python scripts/run_phase15_temporal_eval.py` + `plot_phase15_figure.py` | 42 | 183.60 | [`phase15_temporal_eval.json`](../reports/phase15_temporal_eval.json) | `fig10` |
| 15.5 | `PYTHONPATH=. .venv/bin/python scripts/run_phase15_5_linear_ablation.py` | 42 | 170.30 | [`phase15_5_linear_ablation.json`](../reports/phase15_5_linear_ablation.json) | — |
| 16A | `.venv/bin/python scripts/audit_broadcast_cv_clip.py --clip-json <json>` | — | CLI | *(contract + unit tests)* | — |
| 16B | `.venv/bin/python scripts/run_phase16b_cv_pipeline.py` + `audit_broadcast_cv_clip.py` | 42 | 53.40 | [`phase16b_cv_audit.json`](../reports/phase16b_cv_audit.json) | `fig11` |
| 16C | `.venv/bin/python scripts/run_phase16c_cv_downstream.py` + `plot_phase16c_figure.py` | 42 | 57.30 | [`phase16c_cv_downstream.json`](../reports/phase16c_cv_downstream.json) | `fig12` |
| 16D | `.venv/bin/python scripts/run_phase16d_cv_fixes.py` + `audit_broadcast_cv_clip.py` + `plot_phase16d_figure.py` | 42 | 86.78 | [`phase16d_cv_audit.json`](../reports/phase16d_cv_audit.json), [`phase16d_cv_downstream.json`](../reports/phase16d_cv_downstream.json) | `fig13` |
| 16E | `.venv/bin/python scripts/build_phase16e_synthetic_clip.py` + `run_phase16e_stress_test.py` + `plot_phase16e_figure.py` | 42 | 77.13 | [`phase16e_cv_audit.json`](../reports/phase16e_cv_audit.json), [`phase16e_cv_downstream.json`](../reports/phase16e_cv_downstream.json) | `fig14` |

---

## Appendix B. Schema and Provenance Flag Definitions

Definitions below match [`src/tactiq/tracking.py`](../src/tactiq/tracking.py) and [`src/tactiq/loading/broadcast_cv.py`](../src/tactiq/loading/broadcast_cv.py) verbatim.

**Table B1.** DEC-008 enumeration and `HomographyQualityFlag` bitmask values.

| Type | Member | Value | Meaning |
| --- | --- | --- | --- |
| `ObservationStatus` | `OBSERVED` | `0` | Directly observed finite `(x, y)` coordinate pair |
| `ObservationStatus` | `MISSING` | `1` | Absent coordinate (`NaN`); never implies inactivity |
| `ObservationStatus` | `PARTIAL_PAIR` | `2` | Exactly one of `(x, y)` is finite |
| `ParticipationStatus` | `UNKNOWN` | `0` | Default when no authoritative interval exists |
| `ParticipationStatus` | `CONFIRMED_ACTIVE` | `1` | Authoritative active interval (e.g., SkillCorner `playing_time`) |
| `ParticipationStatus` | `CONFIRMED_INACTIVE` | `2` | Authoritative inactive interval |
| `EstimateSource` | `NONE` | `0` | Unmodified raw observation |
| `EstimateSource` | `INTERPOLATED` | `1` | Bounded internal-gap interpolation (e.g., `≤ 2.0 s` players, `≤ 1.0 s` ball) |
| `EstimateSource` | `EXTRAPOLATED` | `2` | Short-horizon forward extrapolation (`≤ 1.5 s`) or provider extrapolation |
| `EstimateSource` | `MODEL_ESTIMATED` | `3` | Learned or template-imputed estimate (`> 1.5 s` MLP, `role_template`) |
| `HomographyQualityFlag` | `NONE` | `0` | No homography, team, or ball quality flag set |
| `HomographyQualityFlag` | `NO_HOMOGRAPHY` | `1 << 0` | Missing matrix or non-tactical / rejected frame |
| `HomographyQualityFlag` | `DEGENERATE_DET` | `1 << 1` | Singular or near-singular homography determinant |
| `HomographyQualityFlag` | `LOW_INLIERS` | `1 << 2` | Inlier count below configured threshold |
| `HomographyQualityFlag` | `HIGH_REPROJ_ERROR` | `1 << 3` | Reprojection residual above configured threshold |
| `HomographyQualityFlag` | `TEAM_UNRESOLVED` | `1 << 4` | At least one tracked person lacks resolved team label |
| `HomographyQualityFlag` | `BALL_UNRESOLVED` | `1 << 5` | Ball lacks directly observed pitch coordinate |

**Table B2.** `BroadcastCVExtras` frozen sidecar arrays (`15` read-only NumPy arrays).

| Field Name | Shape | Dtype | Contents |
| --- | --- | --- | --- |
| `homography_matrix` | `[T, 3, 3]` | `float64` | Pixel-to-`metric_center` projection matrix `H_t` |
| `homography_valid` | `[T]` | `bool` | Whether `H_t` passed all registration gates |
| `reproj_error_m` | `[T]` | `float64` | Registration residual in meters (`NaN` if unavailable) |
| `reproj_error_px` | `[T]` | `float64` | Registration residual in pixels (`NaN` if unavailable) |
| `homography_inliers` | `[T]` | `int32` | Inlier count (`-1` if unavailable) |
| `homography_flags` | `[T]` | `uint16` | Per-frame `HomographyQualityFlag` bitmask |
| `camera_present` | `[T]` | `bool` | Tactical wide-angle camera availability |
| `camera_polygon` | `[T, 4, 2]` | `float64` | `[TL, BL, BR, TR]` frustum corners in `metric_center` meters |
| `player_bbox_xyxy` | `[T, N, 4]` | `float32` | Image-space bounding boxes in pixels |
| `player_det_conf` | `[T, N]` | `float32` | Detector confidence scores |
| `model_player_xy` | `[T, N, 2]` | `float32/float64` | Tracker-predicted coordinates (`is_detected=False`) |
| `player_estimate_source` | `[T, N]` | `uint8` | `EstimateSource` tag for player sidecar |
| `ball_det_conf` | `[T]` | `float32` | Ball detector confidence score |
| `model_ball_xy` | `[T, 2]` | `float32/float64` | Sidecar ball coordinates (e.g., `≤ 1.0 s` bridges) |
| `ball_estimate_source` | `[T]` | `uint8` | `EstimateSource` tag for ball sidecar |

---

## Appendix C. Supplementary Broadcast CV Audit Tables

**Table C1.** Phase 16D before-vs-after remediation summary on `sample_clip.mp4` (`750` frames, `30.0 s`).

| Metric | Phase 16B/C (Raw ByteTrack) | Phase 16D (`sample_clip_v2.json`) |
| --- | ---: | ---: |
| Player track slots (`white / lime / unknown`) | 101 (48 / 35 / 18) | 55 (27 / 18 / 10; 46 merges, 0 overlaps) |
| `const_vel` trailing dead-ID fills *(internal kept)* | 1,958 *(375)* | 0 *(900)* |
| MLP trailing dead-ID fills *(internal kept)* | 15,579 *(0)* | 0 *(314)* |
| Ball `OBSERVED` (`EstimateSource.NONE`) | 33 / 750 (4.4%) | 487 / 750 (64.9%; med 7.49, max 35.19 m/s) |
| Ball sidecar `INTERPOLATED ≤ 1.0 s` (`model_ball_xy`) | 0 | 234 frames (96.1% combined coverage) |
| `BALL_UNRESOLVED` frames | 717 / 750 | 263 / 750 (-63.3%) |
| `TEAM_UNRESOLVED` frames | 748 / 750 | 748 / 750 *(refs/GK/staff present)* |
| Zero-shot Metrica `G1+G2` `dM_min` med (`full / shape`) | 3.21 / 3.12 | 3.21 / 3.12 |

**Table C2.** Phase 16E synthetic camera-cut and replay stress-test audit (`sample_clip_2_synthetic.mp4`, `600` frames, `24.0 s`).

| Metric | Verified Result |
| --- | --- |
| Ground-truth cuts vs. detected cuts | `[150, 225, 375, 450]` vs. `[150, 225, 375, 450]` (`TP = 4`, `FP = 0`, `FN = 0`) |
| Cut detection exact and `±2` frame `P / R / F1` | 1.00 / 1.00 / 1.00 |
| Tactical versus replay classification | `TP = 450`, `TN = 150`, `FP = 0`, `FN = 0` (100.0% accuracy) |
| Cut-bounded stitching | 146 → 131 slots (15 merges, 0 overlaps, 0 cross-cut slots) |
| Dead-ID guard (`const_vel` 1.5 s) | 2,994 trailing fills reverted; 362 internal kept |
| Per-shot `H_0` re-anchors | Frames `[0, 279, 532]` |
| Valid homographies / `NO_HOMOGRAPHY` | 314 / 600 (52.3%) valid; 286 / 600 (150 replay + 136 awaiting `H_0`) |
| PyrLK residual (`m` / `px`) | Median 0.0202 m (`p95 = 0.0383 m`) / 0.210 px (`p95 = 0.359 px`) |
| Ball `OBSERVED` / `BALL_UNRESOLVED` | 237 / 600 (39.5%) / 363 / 600 |
| `TEAM_UNRESOLVED` | 449 / 600 |
| `zeroshot_shape_only` | `{}` (`inferred_attack_direction` unknown on short clips; DEC-008) |
