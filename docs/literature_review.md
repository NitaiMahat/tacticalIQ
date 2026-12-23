# Primary Literature Review & Novelty Gap Analysis (Phase 12)

> **Integrity policy:** Every citation listed in Section 1–4 was verified directly against primary venue/arXiv search results (`2026-12-23`). Items without complete primary-source verification are explicitly placed in Section 5 as **`[PENDING EXTERNAL VERIFICATION]`** with exact search queries — no citations, authors, venues, or arXiv IDs are guessed.

## 1. Verified Seed Papers (Formation / Role Discovery & Broadcast GSR)

### Bialkowski et al. (2014) — Role-Based Formation Discovery
- **Citation:** A. Bialkowski, P. Lucey, P. Carr, Y. Yue, S. Sridharan, and I. Matthews, *"Large-Scale Analysis of Soccer Matches Using Spatiotemporal Tracking Data,"* IEEE International Conference on Data Mining (**ICDM**), 2014.
- **Core method:** Solves player-order/role-swap ambiguity by introducing a permutation matrix $r_t = P_t x_t$ and discovering team formations via **minimum-entropy data partitioning** directly from complete spatiotemporal tracking.
- **Relation & gap to TactIQ:** Assumes complete, full-pitch player observations. TactIQ evaluates how **partial observability** (uniform random, symmetric edge, and real broadcast trapezoid camera exits) perturbs centroid-relative **Hungarian role matching** — quantifying hidden `dy_world` perspective drift (`+3.26 ± 0.10 m`), `‖Δc‖₂` p95 distortion (`20.80 ± 0.17 m`), and still-observed role flips (`37.9%–40.9%`).

### Somers et al. (2024) — Broadcast Game State Reconstruction
- **Citation:** V. Somers, V. Joos, A. Cioppa, S. Giancola, et al., *"SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap,"* IEEE/CVF CVPR Workshops (**CVPRW**), 2024. [`arXiv:2404.11335`](https://arxiv.org/abs/2404.11335).
- **Core method:** Formalizes end-to-end **Game State Reconstruction (GSR)** from single-camera broadcast video (200 × 30 s clips, 9.37M line points, 2.36M athlete positions) and introduces **GS-HOTA** plus the `TrackLab` / `sn-gamestate` baseline.
- **Relation & gap to TactIQ:** Optimizes *upstream perception accuracy* (detection, calibration, Re-ID on minimap). TactIQ isolates the *downstream tactical-intelligence failure modes* under real broadcast FOV masks (`SkillCorner`) — measuring how native missingness concentrates non-randomly (`3.34×` max/min from `OTIP high_block 45.4 ± 2.9%` to `OTIP defending_set_play 13.6 ± 2.7%`; `TIP transition / OTIP low_block = 2.60 ± 0.32×` across all `20` matches) and how downstream uncertainty monitors behave.

---

## 2. Broadcast Homography & Camera-Calibration Uncertainty

### Claasen & de Villiers (2023/2024) — BHITK
- **Citation:** P. J. Claasen and J. P. de Villiers, *"Video-based Sequential Bayesian Homography Estimation for Soccer Field Registration,"* [`arXiv:2311.10361`](https://arxiv.org/abs/2311.10361) (submitted Nov 2023; revised May 2024).
- **Core method:** Introduces **BHITK** (*Bayesian Homography Inference from Tracked Keypoints*), modeling keypoint uncertainty probabilistically and linking frame-to-frame homographies via a two-stage Kalman filter.
- **Relation & gap to TactIQ:** Models *camera-registration uncertainty in the image/pitch projection*. TactIQ's Phase 11 AR(1) jitter experiments (`σ ∈ {0.5, 1.0} m`, `ρ ∈ {0.00, 0.90, 0.98}`) highlight why temporally correlated drift vs. high-frequency jitter matters dramatically for kinematic features (`MAE_S` drops nearly `10×` at `ρ = 0.98`). Connecting real BHITK covariance outputs to TactIQ's AR(1) parameters is a direct Stage 2 bridge.

### Magera et al. (2024/2025) — BroadTrack
- **Citation:** F. Magera, T. Hoyoux, O. Barnich, and M. Van Droogenbroeck, *"BroadTrack: Broadcast Camera Tracking for Soccer,"* IEEE/CVF **WACV 2025**, [`arXiv:2412.01721`](https://arxiv.org/abs/2412.01721) (arXiv Dec 2024).
- **Core method:** Couples open-source field detectors with Pan-Tilt-Zoom (PTZ) tripod dynamics to maintain temporally consistent broadcast camera calibration and reduce drift/reprojection jitter over long sequences.
- **Relation & gap to TactIQ:** Focuses on stabilizing calibration *error*, whereas TactIQ measures how residual correlated drift and dynamic frustum truncation (`image_corners_projection`) bias unsupervised tactical discovery and Hungarian role assignment.

---

## 3. Out-of-Distribution Detection & Predictive Uncertainty Under Shift

### Lee et al. (2018) — Mahalanobis OOD Confidence Score
- **Citation:** K. Lee, K. Lee, H. Lee, and J. Shin, *"A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks,"* **NeurIPS 2018**, [`arXiv:1807.03888`](https://arxiv.org/abs/1807.03888).
- **Core method:** Replaces overconfident softmax probabilities with class-conditional Gaussian **Mahalanobis distance** in feature space (Gaussian Discriminant Analysis perspective) to detect OOD and adversarial inputs.
- **Relation & gap to TactIQ:** Directly motivates TactIQ's lightweight `dM_min` GMM diagnostic. Crucially, TactIQ shows a **regime-dependent nuance** on tactical tracking data: under structured edge dropout (`edge_18m`), `dM_min` (`AUROC = 0.762–0.770`) and trivial `missing_count` (`0.801–0.812`) strongly outperform predictive entropy `H` (`0.364–0.502`, inverted on `shape_only`); yet under small *on-manifold* noise (`shape_only σ = 0.5 m`), `H` excels (`0.907`) while `dM_min` stays near chance (`0.484`).

### Ovadia et al. (2019) — Uncertainty Under Dataset Shift
- **Citation:** Y. Ovadia, E. Fertig, J. Ren, Z. Nado, D. Sculley, S. Nowozin, J. V. Dillon, B. Lakshminarayanan, and J. Snoek, *"Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift,"* **NeurIPS 2019**, [`arXiv:1906.02530`](https://arxiv.org/abs/1906.02530).
- **Core method:** Empirical benchmark demonstrating that standard calibration degrades sharply under covariate/dataset shift, motivating shift-aware uncertainty evaluation rather than relying solely on in-distribution confidence.
- **Relation & gap to TactIQ:** Mirrors TactIQ's `H6` finding in a completely different domain (unsupervised sports tracking): structured partial observability shifts feature vectors off-manifold, causing GMM predictive entropy `H` to *decrease* (become overconfident) while assignment error rates climb to `61.9%–68.1%`.

---

## 4. Multi-Agent Trajectory Imputation in Sports

### Choi et al. (2024) — MIDAS
- **Citation:** H.-J. Choi, H. Kim, M. Lee, M. Jeong, C.-J. Kim, J. Yoon, and S.-K. Ko, *"Trajectory Imputation in Multi-Agent Sports with Derivative-Accumulating Self-Ensemble,"* [`arXiv:2408.10878`](https://arxiv.org/abs/2408.10878) (2024).
- **Core method:** Introduces **MIDAS**, a permutation-equivariant Set Transformer jointly predicting player positions, velocities, and accelerations to impute occluded trajectories with physical plausibility.
- **Relation & gap to TactIQ:** Deep trajectory imputers target *pointwise positional accuracy* over occlusion windows. TactIQ Phase 9 establishes the prerequisite **classical provenance baseline**: showing that bounded `constant_velocity_extrapolation` (`1.5 s`) improves real broadcast-panning tactical recovery (`KM ARI +0.086 / +0.104` on native SkillCorner gaps) *without* blinding uncertainty monitors, whereas naive `role_template` filling destroys kinematics (`dM_min = 14.43`–`83.46`), artificially suppresses `shape_only dM_min` (`5.30 → 2.44`), and blinds `AUC_post` (`0.500`). Any Stage 2 learned imputer (e.g., MIDAS-style Set Transformer) must be evaluated with **`EstimateSource` provenance retained** rather than silently overwriting `OBSERVED` arrays.

---

## 5. Items Remaining `[PENDING EXTERNAL VERIFICATION]`

These specific sub-topics were **not** fully verified from primary metadata in this session and should be checked directly before citing in a submitted manuscript:

| Topic | Status | Exact Verification Query |
| --- | --- | --- |
| Conformal prediction / selective prediction under covariate shift (e.g., Tibshirani et al. 2019; Angelopoulos & Bates tutorial) | `[PENDING EXTERNAL VERIFICATION]` | `"Tibshirani" "Conformal Prediction Under Covariate Shift" NeurIPS 2019 arxiv` |
| Training-free / heuristic off-screen player imputation benchmark on Metrica (noticed in search snippet, metadata unverified) | `[PENDING EXTERNAL VERIFICATION]` | `"Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics"` |
| Full 3D camera calibration & universal benchmarks (`TVCalib`, `PnLCalib`, `ProCC`) | `[PENDING EXTERNAL VERIFICATION]` | `"TVCalib" soccer arxiv` / `"PnLCalib" soccer arxiv` / `"ProCC" sports camera calibration arxiv` |
| Domain-specific tactical phase classification / possession-value bias under missing players | `[PENDING EXTERNAL VERIFICATION]` | `soccer "pitch control" "off-screen" OR "broadcast" missing players error bias arxiv` |

---

## 6. TactIQ's Defensible Novelty Position (Post-Stage 2)

**What TactIQ does NOT claim:**
- It does **not** claim novel perception algorithms (covered by Somers et al. 2024, BHITK, BroadTrack), a new OOD scoring formula (Mahalanobis distance follows Lee et al. 2018), or superior trajectory imputation accuracy over neural Set Transformers (MIDAS).

**What TactIQ concretely contributes (defensible, empirically verified):**
1. **End-to-end provenance-preserving evaluation contract (`DEC-008`)** unifying legacy CSV (`Metrica G1–G2`), FIFA EPTS (`Metrica G3`), and all `20/20` broadcast `10 Hz` JSONL matches (`SkillCorner`) while separating `ObservationStatus`, `ParticipationStatus`, and `EstimateSource`.
2. **Quantification of real broadcast-geometry bias on unsupervised tactics & role matching:** Demonstrating that real perspective trapezoids (`102,919` SkillCorner polygons) produce a hidden `+3.26 ± 0.10 m` `dy_world` centroid drift (masked by Period 2's 180° orientation flip) and `20.80 m` `p95` centroid distortion, while across all `20/20` A-League matches `19/20` exhibit near-side > far-side extrapolation (`+3.25 ± 0.85 pp`) and native missingness spans **`3.34×`** (`OTIP high_block 45.4 ± 2.9%` vs. `OTIP defending_set_play 13.6 ± 2.7%`; `TIP transition / OTIP low_block = 2.60 ± 0.32×`).
3. **Empirical proof of imputation-induced uncertainty blindness:** Showing that naive template imputation suppresses `dM_min` (`5.30 → 2.44`) and collapses naive missingness monitors (`AUROC = 0.500`), whereas provenance-separated bounded `const_vel` (`1.5 s`) improves **`20/20`** native SkillCorner matches (`+0.086 ± 0.005` `full_raw` / `+0.100 ± 0.006` `shape_only` `KM ARI`, `-0.83 ± 0.05 m` `‖Δc‖₂`) while preserving uncertainty separation (`AUC_post = 0.771 / 0.734`, `AUC_dM = 0.693 / 0.665`).

**What remains open before camera-ready submission (Stage 3):**
- Cross-league expansion beyond the `23`-match corpus (`3` Metrica + `20` Australian A-League SkillCorner matches).
- Shared (non-independent) camera-homography drift parameterized directly from BHITK/BroadTrack outputs.
- Benchmarking conformal / density-ratio shift detectors and a permutation-equivariant neural imputer (e.g., MIDAS-style) **only on multi-second (`> 1.5 s`) headroom left by `const_vel`**, under the same `EstimateSource` provenance protocol.
