# Project status

Last updated 2026-12-23. **Stage 3 complete (`Phases 0–16E`, `14` verified 300-dpi figures `fig1–fig14`)** — Phase 16E synthetic cut/replay stress test is integrated into [`docs/paper_draft.md`](docs/paper_draft.md) (Section `4.9` & Section `9`). Real multi-cut broadcast clip `data/raw/video/sample_clip_2.mp4` remains optional future validation.

## Completed (Stage 3c — Paper Draft Wrap-Up for Phase 16E)

- Updated [`docs/paper_draft.md`](docs/paper_draft.md) header to **`Phases 0–16E (Stage 3 Broadcast CV Complete, 14 verified 300-dpi figures fig1–fig14)`**.
- Added **Phase 16E** synthetic cut/replay stress-test subsection in **Section `4.9`** (linking `build_phase16e_synthetic_clip.py`, `phase16e_cv_audit.json`, `phase16e_cv_downstream.json`, and `fig14_phase16e_cut_stress_test.png`) with explicit scope caveats (`single-clip synthetic splice`, `zeroshot_shape_only = {}`).
- Added the **Phase 16E** row to **Section `9` Reproducibility Table** (`Phases 3–16E`).

## Completed (Phase 16E — Synthetic Cut & Replay Stress Test)

- Built [`scripts/build_phase16e_synthetic_clip.py`](scripts/build_phase16e_synthetic_clip.py) → gitignored `data/derived/cv_clips/sample_clip_2_synthetic.mp4` (`37.13 MiB`, `600` fr, `24.0 s`) + `data/derived/cv_clips/sample_clip_2_synthetic_gt.json` without touching `sample_clip.mp4`, `sample_clip.json`, or `sample_clip_v2.json`:
  - `3` tactical wide-angle segments (`0–149`, `225–374`, `450–599`; `450` fr) interleaved with `2` synthetic non-tactical segments (`150–224` 4× warm-graded close-up crop + banner; `375–449` heavily blurred dark replay block; `150` fr).
- Pure-NumPy `detect_shot_boundaries` (`ShotBoundaryResult`) and cut-aware `stitch_tracklets(..., shot_ids=...)` in [`src/tactiq/loading/cv_postprocess.py`](src/tactiq/loading/cv_postprocess.py) (exported in `src/tactiq/loading/__init__.py`) + `test_shot_boundary_detection_and_cut_aware_stitching` in [`tests/test_broadcast_cv.py`](tests/test_broadcast_cv.py).
- Executed [`scripts/run_phase16e_stress_test.py`](scripts/run_phase16e_stress_test.py) (`77.13 s` on MPS, with optional `--gt-json` evaluation) → `data/derived/cv_clips/sample_clip_2.json`, [`reports/phase16e_cv_audit.json`](reports/phase16e_cv_audit.json), [`reports/phase16e_cv_downstream.json`](reports/phase16e_cv_downstream.json):
  - **Cut detection (exact & `±2` fr):** GT `[150, 225, 375, 450]` vs. detected `[150, 225, 375, 450]` (`TP=4, FP=0, FN=0`, `P=1.00, R=1.00, F1=1.00`).
  - **Tactical vs. replay classification:** `450` tactical / `150` rejected (`TP=450, TN=150, FP=0, FN=0`, `Acc=1.000`).
  - **Cut-bounded stitching & dead-ID guard:** `146 → 131` slots (`15` merges, `0` overlaps), **`0` slots spanning detected cuts**, **`0` slots spanning GT cuts**. Dead-ID guard reverted `2,994` trailing `const_vel` fills and kept `362` internal fills.
  - **Per-shot homography re-anchoring & honest `NO_HOMOGRAPHY`:** Re-anchored at frames `[0, 279, 532]`; generic Hough `_auto_anchor_homography` honestly flagged `54` frames (`225–278`) and `82` frames (`450–531`) awaiting `H₀` anchor (`NO_HOMOGRAPHY = 286/600` = `150` replay + `136` awaiting anchor; valid `H_t` = `314/600 = 52.3%`, PyrLK `reproj_error_m med = 0.0202 m`, `p95 = 0.0383 m`, `px med = 0.210`).
  - **Ball & team coverage / zero-shot caveat:** `ball_observed = 39.5%` (`237/600` overall; `BALL_UNRESOLVED = 363`), `TEAM_UNRESOLVED = 449`, `mean_observed_tracks = 26.7/valid fr`. `zeroshot_shape_only` remained `{}` honestly because `load_broadcast_cv_clip` leaves `inferred_attack_direction` unknown on short clips (`def_line_back4_mean = NaN`).
- Rendered and visually inspected [`scripts/plot_phase16e_figure.py`](scripts/plot_phase16e_figure.py) → [`reports/figures/phase16/fig14_phase16e_cut_stress_test.png`](reports/figures/phase16/fig14_phase16e_cut_stress_test.png) (`368.0 KiB`, `300 dpi`, left-aligned titles + right-aligned legends + gray awaiting-`H₀` bands, zero overlap).

## Completed (Stage 3b — Paper Draft Integration)

- Integrated **Section `4.9` (End-to-end broadcast computer vision pipeline & real-video audit)** into [`docs/paper_draft.md`](docs/paper_draft.md), updating the status header to `Phases 0–16D` (`13` verified 300-dpi figures `fig1–fig13`), linking `broadcast_cv.py`, `cv_postprocess.py`, `phase16b/16c/16d` JSONs, and `fig11–fig13`, and including the full Phase 16D before-vs-after table.
- Updated **Section `9` Reproducibility Table** to cover `Phases 3–16D`.

## Completed (Phase 16D)

- Added [`src/tactiq/loading/cv_postprocess.py`](src/tactiq/loading/cv_postprocess.py) (zero external CV deps, exported from `src/tactiq/loading/__init__.py`) with `stitch_tracklets` (optimal Hungarian non-overlapping matching, team compatibility, kinematic sprint gate, optional CIELAB/HSV appearance gate) and `filter_imputation_to_internal_gaps` (strict dead-ID boundary guard).
- Extended [`tests/test_broadcast_cv.py`](tests/test_broadcast_cv.py) with non-overlapping merge, incompatible-team rejection, appearance-gate rejection, and dead-ID trailing/leading reversion tests.
- Created [`scripts/run_phase16d_cv_fixes.py`](scripts/run_phase16d_cv_fixes.py) (`86.8 s` on MPS) → `data/derived/cv_clips/sample_clip_v2.json` (`2,890.7 KiB`, preserving `sample_clip.json` untouched), [`reports/phase16d_cv_audit.json`](reports/phase16d_cv_audit.json), [`reports/phase16d_cv_downstream.json`](reports/phase16d_cv_downstream.json), and [`scripts/plot_phase16d_figure.py`](scripts/plot_phase16d_figure.py) → [`reports/figures/phase16/fig13_phase16d_before_after.png`](reports/figures/phase16/fig13_phase16d_before_after.png) (`300 dpi`, visually inspected).
- **Before vs. after (`sample_clip.mp4`, `750` frames, `30.0 s`):**
  - Track slots: **`101 → 55`** (`46` merges, `0` overlaps; `team_white 48→27`, `team_lime 35→18`, `unknown 18→10`; core `≥ 4 s` tracks: `15` white, `14` lime, `4` unknown; `18` tiny `< 1 s` fragments retained honestly).
  - Dead-ID trailing fills: `const_vel` **`1,958 → 0`** (internal kept: `375 → 900`), `MLP` **`15,579 → 0`** (internal kept: `0 → 314`).
  - Ball `OBSERVED`: **`33 (4.4%) → 487 (64.9%)`** (`207` static FPs removed, `max step speed = 35.2 m/s`, `med = 7.49 m/s`) + **`234`** `INTERPOLATED ≤ 1.0 s` sidecar bridges (`96.1%` combined); `BALL_UNRESOLVED`: **`717 → 263 / 750`**.
  - Zero-shot Metrica `G1+G2` `k=4` preserved verbatim (`dM_min med: 3.21 full / 3.12 shape`).

## Completed (Phase 16C)

- Created [`scripts/run_phase16c_cv_downstream.py`](scripts/run_phase16c_cv_downstream.py) → [`reports/phase16c_cv_downstream.json`](reports/phase16c_cv_downstream.json) (`57.3 s`) and [`scripts/plot_phase16c_figure.py`](scripts/plot_phase16c_figure.py) → [`reports/figures/phase16/fig12_phase16c_cv_end_to_end.png`](reports/figures/phase16/fig12_phase16c_cv_end_to_end.png) (`300 dpi`, Okabe-Ito, visually verified).
- **Spatial metrics (`750/750` valid at `25 Hz`, `30/30` per team at `1 Hz`; clip-level visual direction `team_white=+x`, `team_lime=-x`):**
  - `team_white`: `W_trim = 45.5 m`, `L_trim = 33.6 m`, `spread = 18.1 m`, `convex_hull = 1,255 m²` (`count 7/10/13`).
  - `team_lime`: `W_trim = 33.4 m`, `L_trim = 27.2 m`, `spread = 13.6 m`, `convex_hull = 770 m²` (`count 8/11/13`).
- **Zero-shot Metrica `G1+G2` `k=4` transfer (all 4 clusters occupied!):**
  - `full_raw`: `58/60` valid, `KM = {0:14, 1:10, 2:15, 3:19}`, **`dM_min med = 3.21`** (`p95 = 4.60`), `H = 0.418`.
  - `shape_only`: `60/60` valid, `KM = {0:7, 1:18, 2:22, 3:13}`, **`dM_min med = 3.12`** (`p95 = 3.92`), `H = 0.283`.
- **Imputation & ByteTrack fragmentation audit:**
  - *Raw un-stitched `101` slots:* `0` internal gaps `> 1.5 s`, `131` short internal gaps, `62` trailing dead ends → unguarded `const_vel` puts `1,958 / 2,333` (`83.9%`) fills on trailing dead IDs and `MLP` puts `15,579 / 15,579` (`100%`) on trailing dead IDs. Proves Re-ID stitching must precede unguarded forward extrapolation on raw ByteTrack outputs.
  - *Controlled `4.0 s` real-CV mask on `trk_16` (`12–16 s`, zero CV training data):* `const_vel (≤1.5 s, 37 fr)` RMSE = **`1.32 m`**; `MLP (>1.5 s, 63 fr)` RMSE = **`4.58 m`** vs. zero-anchor **`5.80 m`** (`σ_cal = 1.74 m`, noting `2.6×` under-coverage on this single out-of-distribution sprint).
- **Homography & flag summary:** `H₀ circle RMSE = 0.365 m`; frames `1–749` PyrLK median **`0.71 cm`** (`p95 = 1.39 cm`, inliers `min/med/max` recorded in JSON); `TEAM_UNRESOLVED = 748/750`, `BALL_UNRESOLVED = 717/750`.

## Completed (Phase 16B)

- **Clip & CV stack verified:** `data/raw/video/sample_clip.mp4` (`1920×1080`, `25.00 fps`, `750` frames, `30.00 s`, gitignored — `git ls-files data/raw/video/` empty); `cv2 5.1.0`, `ultralytics 8.4.254` (auto-installed `lap 0.5.14` for ByteTrack), `supervision 0.34.2` (note: `ByteTrack` moved out of `supervision 0.34.2`, so built-in Ultralytics ByteTrack was used), `torch 2.16.0` (`mps=True`), `yolo11n.pt` (`5.4 MB`, gitignored).
- Created [`scripts/run_phase16b_cv_pipeline.py`](scripts/run_phase16b_cv_pipeline.py) (`53.4 s` total on MPS) → `data/derived/cv_clips/sample_clip.json` (`2,761.0 KiB`) + visually inspected 4-frame overlay [`reports/figures/phase16/fig11_phase16b_cv_overlay_check.png`](reports/figures/phase16/fig11_phase16b_cv_overlay_check.png).
  - Frame-0 automated anchor `H_0` (`105×68 m` assumed): center-circle radial RMSE **`0.365 m`** (`2,030` inliers).
  - Chained pitch-plane PyrLK homography (`player boxes masked`, `FB < 1.5 px`): `750/750` valid, frame-to-frame median residual **`0.164 px` (`0.0071 m`)**, `p95 = 0.336 px` (`0.0141 m`). *(Visual overlay confirms minimal cumulative drift across left penalty box at `10 s`, right box at `20 s`, and `30 s` — note reported residual is frame-to-frame, not cumulative absolute drift.)*
  - Jersey K-Means (caught & fixed brightness→saturation label swap: `argmin` HSV `S` separates `team_white` `10.25/fr` vs `team_lime` `10.76/fr` cleanly; refs/GK/staff `2.45/fr` flagged `TEAM_UNRESOLVED`).
- Audited via `scripts/audit_broadcast_cv_clip.py` → [`reports/phase16b_cv_audit.json`](reports/phase16b_cv_audit.json):
  - `player_xy (750, 101, 2) float32 readonly=True`; `OBSERVED = 17,588` (all `EstimateSource.NONE`), `MODEL_ESTIMATED = 0`, `EXTRAPOLATED = 0`, `ParticipationStatus.UNKNOWN` throughout, `off_pitch_filtered = 3,079`.
  - **Honest real-CV gaps surfaced:** `ball_observed_pct = 4.4%` (`33/750`, standard COCO `yolo11n` misses small fast ball), `n_track_slots = 101` (`~4.3×` ID fragmentation in `30 s`), `TEAM_UNRESOLVED = 748/750` frames (refs/GK/staff present), `BALL_UNRESOLVED = 717/750`.

## Completed (Phase 16A)

- **CV environment audit (`macOS-26.7.3-arm64`, Python `3.12.16`):** Only `PIL 13.0.0` is installed alongside core scientific packages; `cv2`, `ultralytics`, `supervision`, `torch`, `torchvision`, `onnxruntime`, `timm`, and `ffmpeg` are **not** installed. Zero local video clips or model weights found under `data/` or `reports/`.
- Created [`src/tactiq/loading/broadcast_cv.py`](src/tactiq/loading/broadcast_cv.py) (zero external CV deps, exported from `src/tactiq/loading/__init__.py`) mirroring `SkillCornerExtras`:
  - `BroadcastCVExtras` (all `15` arrays frozen read-only), `HomographyQualityFlag` (`NO_HOMOGRAPHY`, `DEGENERATE_DET`, `LOW_INLIERS`, `HIGH_REPROJ_ERROR`, `TEAM_UNRESOLVED`, `BALL_UNRESOLVED`), `project_pixel_points`, `compute_camera_polygon`, `load_broadcast_cv_clip`, and `summarize_cv_clip_audit`.
  - Strict `DEC-008` provenance: only directly detected (`is_detected=True`) observations on `homography_valid=True` frames enter `TrackingData.player_xy` (`OBSERVED`, `NONE`); tracker predictions (`is_detected=False`) stay `NaN`/`MISSING` in `TrackingData` and live in `BroadcastCVExtras.model_player_xy` (`MODEL_ESTIMATED`/`EXTRAPOLATED`); `ParticipationStatus` remains `UNKNOWN`; OOB projections stay unclipped.
- Created [`scripts/audit_broadcast_cv_clip.py`](scripts/audit_broadcast_cv_clip.py) and [`tests/test_broadcast_cv.py`](tests/test_broadcast_cv.py) (immutability of all 15 arrays, homography validation, vanishing/singular `NaN` guards, OOB unclipped preservation, provenance separation, JSON-serializable audit summary).

## Completed (Phase 15.5)

- Created [`scripts/run_phase15_5_linear_ablation.py`](scripts/run_phase15_5_linear_ablation.py) → [`reports/phase15_5_linear_ablation.json`](reports/phase15_5_linear_ablation.json) (`170.3 s`, exact Phase 15 `14/3/3` split and Metrica G3 alignment verified to `< 1e-9`).
- **RMSE decomposition (`OBSERVED`-only `n = 12,000`, `1.5–15.0 s`):** `zero_anchor` `15.87 m` → `damped_vel_only` `14.37 m` (`16.3%`) → **`delta_c_only` `8.22 m` (`83.8%`!)** → `linear_damped + Δc_{0,t}` `9.41 m` (`70.7%`, *double-counts collective team motion!*) → **`const_vel + MLP` `6.73 m`**.
- **Downstream `gt_1p5s_frames` split (collective translation vs. MLP nonlinearity):**
  - SkillCorner 3-test (`full_raw` `KM ARI`): `0.313 → 0.371 → 0.567 (67.6% of gain) → 0.661` (`GMM`: `0.444 → 0.560`, `AUC_σ`: `0.634 → 0.680`).
  - G3 `camera_polygon` (`optical GT`): `0.142 → 0.199 → 0.424 (91.8% of gain) → 0.444` (`shape`: `0.497` vs `0.492`; `dy_world`: `+0.55 m` vs `+0.76 m`; `AUC_σ`: `0.635 → 0.689`).
  - G3 `edge_18m` (`optical GT`): `0.249 → 0.293 → 0.332 (41.1% of gain) → 0.388` (`GMM`: `0.256 → 0.342`, `AUC_σ`: `0.672 → 0.774`).
- **Uncertainty calibration:** MLP heteroscedastic `σ` (`r=0.607`, `ρ=0.673`) substantially outperforms horizon-only `sqrt(h)` (`r=0.431`, `ρ=0.457`).
- Integrated **Section `4.8`** (both Phase 15 & Phase 15.5 tables, `fig10` link, double-counting insight) and updated Section `9` (`Phases 3–15.5`) in [`docs/paper_draft.md`](docs/paper_draft.md).

## Completed (Phase 15)

- Implemented [`src/tactiq/imputation/temporal_model.py`](src/tactiq/imputation/temporal_model.py) (exported from `src/tactiq/imputation/__init__.py`) — pure NumPy heteroscedastic tanh MLP (`30-D → 64 → 64 → 4`, Adam + cosine LR + early stopping + lateral reflection augmentation + post-hoc validation variance calibration; `torch` absent in `.venv`). Uses strictly `OBSERVED` frames and **paired common-observed teammate/ball deltas (`S_{0,t}`)** immune to camera-pan composition shift; tags `> 1.5 s` fills strictly `EstimateSource.MODEL_ESTIMATED`, preserves `≤ 1.5 s` `const_vel` as `EXTRAPOLATED`, leaves `OBSERVED` untouched (`NONE`), and guards `CONFIRMED_INACTIVE` slots.
- Added [`tests/test_temporal_model.py`](tests/test_temporal_model.py) verifying analytical backprop gradients vs. finite differences, deterministic training, non-mutation of `OBSERVED`, `EXTRAPOLATED` vs. `MODEL_ESTIMATED` separation, `CONFIRMED_INACTIVE` guard, and read-only output flags.
- Created [`scripts/run_phase15_temporal_eval.py`](scripts/run_phase15_temporal_eval.py) → [`reports/phase15_temporal_eval.json`](reports/phase15_temporal_eval.json) (`183.6 s`, `seed=42`, deterministic `14/3/3` SkillCorner match split; `X_train=(70000, 30)`, `X_val=(12000, 30)`, best epoch `41/45`, `val_nll=3.460`, `cal_scale=1.033`).
- Created [`scripts/plot_phase15_figure.py`](scripts/plot_phase15_figure.py) → [`reports/figures/phase15/fig10_temporal_model_vs_const_vel.png`](reports/figures/phase15/fig10_temporal_model_vs_const_vel.png) (`496.7 KiB`, 300 dpi, 4-panel Okabe-Ito, visually inspected — zero overlap).
- **Verified key findings (`h ∈ (1.5, 15.0] s`):**
  - Held-out `OBSERVED`-only test (`n = 12,000`): RMSE **`6.73 m`** (`MAE = 5.10 m`) vs. zero-anchor hold **`15.87 m`**; Pearson **`r = 0.607`**, Spearman **`ρ = 0.673`**; `cov68: 0.699 → 0.720`, `cov90: 0.881 → 0.894`.
  - Zero-shot `10 Hz → 25 Hz` Metrica G3 optical ground truth: `edge_18m` RMSE **`7.25 m`** (`r = 0.574`), `camera_polygon` RMSE **`8.14 m`** (`r = 0.637`).
  - `> 1.5 s` frames (`full_raw` / `shape_only` `KM ARI`, role flips, `‖Δc‖₂` mean):
    - SkillCorner 3-test (`vs EXTRAPOLATED`): `KM ARI` `0.313 → 0.371 → 0.661` (`shape`: `0.262 → 0.339 → 0.709`), flips `40.1 → 36.3 → 11.3%`, `‖Δc‖₂` `7.15 → 6.37 → 1.92 m`.
    - G3 `camera_polygon` (`vs optical GT`): `KM ARI` `0.142 → 0.199 → 0.444` (`shape`: `0.091 → 0.160 → 0.492`), flips `50.4 → 43.4 → 15.0%`, `‖Δc‖₂` `10.15 → 8.52 → 2.67 m`, hidden **`dy_world`: `+3.68 → +3.05 → +0.76 m`** (`-79%`).
    - G3 `edge_18m` (`vs optical GT`): `KM ARI` `0.249 → 0.293 → 0.388` (`shape`: `0.228 → 0.272 → 0.397`), flips `42.4 → 39.7 → 21.8%`, `‖Δc‖₂` `6.04 → 5.53 → 2.79 m`.
  - **Provenance monitoring:** Filling `79.2%–88.0%` drops naive `AUC_post` (e.g., SC `overall` `0.813 → 0.673`), while combining residual missingness with calibrated `σ` (`AUC_σ = miss + σ/10`) recovers and exceeds `const_vel` on `gt_1p5s_frames` (SC `0.680 / 0.714`, G3 `camera_polygon` `0.689 / 0.671`).

## Completed (Phase 14)

- Polished [`docs/paper_draft.md`](docs/paper_draft.md) into a cohesive submission-ready manuscript (`Phases 0–14 — Stage 2 Release Ready`):
  - Replaced Metrica-only abstract with a crisp ~200-word Abstract spanning all `23` matches / `3` schemas, `3.34×` phase-missingness spread (`OTIP high_block` `45.4 ± 2.9%` vs. `defending_set_play` `13.6 ± 2.7%`; `TIP transition / OTIP low_block = 2.60 ± 0.32×`), `+3.26 ± 0.10 m` `dy_world` replay drift (`19/20` native SkillCorner near > far `+3.25 ± 0.85 pp`), `const_vel (1.5 s)` `20/20` recovery (`+0.086 ± 0.005` `full_raw` `KM ARI`, `-0.83 ± 0.05 m` `‖Δc‖₂`), and `role_template` provenance failure (`AUC_post = 0.500`).
  - Tightened Section 1 (Introduction) with silent-missingness problem framing and `4` concrete bulleted contributions.
  - Streamlined Section 4 (Results) flow: controlled Metrica ablations (`4.1`, `fig1–fig3`) → Hungarian role matching (`4.2`, `fig4`) → 5-seed CIs (`4.3`) → real SkillCorner camera-polygon replay (`4.4`, `fig5`) → imputation vs. provenance (`4.5`, `fig6`) → native tactical phases & 20-match CIs (`4.6`, `fig7`, `fig9`) → AR(1) noise & init variance (`4.7`, `fig8`). All verified tables and numbers kept verbatim.
  - Cleaned stale references in Sections 6, 7 (`[PENDING EXTERNAL VERIFICATION]`), replaced Section 8 with concise **Conclusion & Future Work** (Stage 3 masked temporal modeling only on `> 1.5 s` headroom beyond `const_vel`, shared homography drift, cross-league expansion, broadcast CV), and updated Section 9 header to `Phases 3–13`.
- Synchronized [`docs/literature_review.md`](docs/literature_review.md) Section 1 & Section 6 (`Post-Stage 2`, `23` matches, `3.34×` / `2.60 ± 0.32×`, `19/20` near > far, `20/20` `const_vel`; all `7` verified citations intact, open items labeled `[PENDING EXTERNAL VERIFICATION]`), [`README.md`](README.md), and [`docs/development_log.md`](docs/development_log.md).

## Completed (Phase 13)

- Downloaded and LFS SHA-256 verified remaining `17/17` SkillCorner matches (`20/20` total in gitignored `data/raw/skillcorner/`, `0` tracked in Git). Pitch dimensions span `105×68 m` (`10`), `106×68 m` (`6`), and **`104×68 m` (`4`)**.
- Created `scripts/run_phase13_skillcorner_20m.py` → `reports/phase13_skillcorner_20m.json` (`107.0 s`, **`118,794`** finite `1 Hz` camera-present team-frames, `0` skipped).
- Created `scripts/plot_phase13_figure.py` (Okabe-Ito 300 dpi) → `reports/figures/phase13/fig9_skillcorner_20m_cis.png` (visually inspected with white-bbox mean labels).
- **Match-level 95% Student-*t* CI highlights (`df = 19`, `n = 20`):**
  - Camera-cut trap: `15.07 ± 0.98%` (`99.70%` extrapolated); trapezoid `top = 61.85 m`, `bot = 18.99 m`; near-side (`y<0`) minus far-side (`y≥0`): **`+3.25 ± 0.85 pp`** (**`19/20`** near>far; outlier `2013725`: `-1.2 pp`).
  - Phase spread confirmed: `OTIP high_block` **`45.4 ± 2.9%`** vs `OTIP low_block` **`16.4 ± 2.4%`** vs `OTIP defending_set_play` **`13.6 ± 2.7%`** (`3.34×` max/min; per-match `TIP transition / low_block` = **`2.60 ± 0.32×`**).
  - Zero-shot `TIP vs OTIP` purity: **`0.730 ± 0.011`** (`full_raw`) / **`0.726 ± 0.010`** (`shape_only`).
  - Bounded `const_vel (1.5 s)` (`18.34 ± 0.64%` fill): **`20/20` matches improved** for both `KM ARI` (`full_raw +0.086 ± 0.005`, `shape_only +0.100 ± 0.006`) and `GMM ARI` (`+0.059`, `+0.051`); `||Δc||₂` `-0.83 ± 0.05 m`; `AUC_post = 0.771 / 0.734`, `AUC_dM = 0.693 / 0.665`.
- Updated `docs/paper_draft.md` (Section `4.11`, Findings Matrix, Limitations, Section 9 Reproducibility Table), `README.md`, and `docs/development_log.md`.

## Completed (Phase 12)

- Created [`docs/literature_review.md`](docs/literature_review.md) with 7 verified primary citations (`Bialkowski et al. 2014`, `Somers et al. 2024 arXiv:2404.11335`, `Claasen & de Villiers 2023/2024 arXiv:2311.10361`, `Magera et al. 2024/2025 arXiv:2412.01721`, `Lee et al. 2018 arXiv:1807.03888`, `Ovadia et al. 2019 arXiv:1906.02530`, `Choi et al. 2024 arXiv:2408.10878`) plus explicit `[PENDING EXTERNAL VERIFICATION]` checklist with exact search queries and a defensible novelty statement.
- Updated [`docs/paper_draft.md`](docs/paper_draft.md) (status `Phases 0–12`, resolved Section 6 novelty gap matrix linking `literature_review.md`, added Section 9 Reproducibility Table for Phases 3–11). Verified all `18` report/figure links (`fig1–fig8`, `phase4–phase11` JSONs, `skillcorner_audit.md`) exist and are non-empty (`Missing/empty count: 0`).
- Updated [`README.md`](README.md) to reflect completed Phases 0–12 (`6` matches, `3` schemas, `8` figures, `51` tests, `DEC-008` provenance rules, MIT SkillCorner / Metrica licensing caveats).

## Completed (Phase 11)

- Created `scripts/run_phase11_robustness_bundle.py` → `reports/phase11_robustness_bundle.json` (`140.8 s`, fast vectorized `savgol_coeffs` exact central-diff + 11-tap FIR dot product on full continuous `25 Hz` AR(1) noise timeline).
- Created `scripts/plot_phase11_figure.py` (Okabe-Ito 300 dpi) → `reports/figures/phase11/fig8_correlated_noise_and_init_var.png` (visually verified after legend & endpoint label polish).
- **Part A — AR(1) temporally correlated jitter (`n=3` seeds `[42–44]`, `σ ∈ {0.5, 1.0} m`, `ρ ∈ {0.0, 0.90, 0.98}`):**
  - `σ=0.5 m`: `full_raw` `MAE_S` drops `8.97 → 3.02 → 0.91 m/s` (`KM ARI`: `-0.000 → 0.084 → 0.678 ± 0.009`, `GMM ARI → 0.762 ± 0.006`); `full_savgol` `MAE_S` `1.46 → 1.30 → 0.42 m/s` (`KM ARI 0.446 → 0.516 → 0.853 ± 0.005`); `shape_only` invariant (`0.945–0.947`).
  - `σ=1.0 m`: even smooth `ρ=0.98` leaves `full_raw` degraded (`MAE_S=2.65 m/s`, `KM ARI=0.137 ± 0.002`) vs `full_savgol` (`0.522 ± 0.011`) and `shape_only` (`0.892 ± 0.002`).
- **Part B — Model-initialization variance (`5` train seeds `[42–46]`, fixed `mask_seed=42`):**
  - `KM ARI` `edge_22m < rand_30` holds **`5/5`** on both `full_raw` (`0.429` vs `0.479`, `gap=-0.050 ± 0.000`) and `shape_only` (`0.415` vs `0.479`, `gap=-0.064 ± 0.001`).
  - `shape_only` GMM shows EM init variance (`clean sil 0.146 ± 0.039`, `edge_22m 0.191 ± 0.046` vs `rand_30 0.258 ± 0.003`, `4/5` edge<rand); `full_raw` GMM matches Phase 7 nuance (`0.242` vs `0.224`, `0/5` edge<rand; collapses at `edge_18m`).
- Consolidated `docs/paper_draft.md` (`Phases 0–11 Stage 1 Benchmark Complete`, Section `4.10`, Consolidated Findings Matrix, Related Work & `[TO REVIEW]` Gap Matrix, tightened Limitations & Threats to Validity).

## Completed (Phase 10.5)

- Created `scripts/plot_phase10_figure.py` (Okabe-Ito palette matching `fig1–fig6`, 300 dpi) and generated `reports/figures/phase10/fig7_phase_missingness_and_const_vel.png` (`451.0 KiB`): Panel A (16-phase horizontal bar chart colored by `TIP`/`OTIP`, annotated with `b_L`, highlighting `2.6×` spread from `44.7%` to `17.0%`) and Panel B (`B1`/`B2` `detected_only` vs `const_vel 1.5 s` across `KM ARI`, `GMM ARI`, `AUC_post`, `AUC_dM`). Visually inspected via `read_file` — crisp labels, zero overlap.
- Updated `docs/paper_draft.md` (status `Phases 0–10.5`, new **Section `4.9`**) with schema summary, zero-shot alignment table, 16-phase native missingness/bias table, `detected_only` vs `const_vel` vs `EXTRAPOLATED` table, `fig7` link, and explicit provider-estimate caveats.

## Completed (Phase 10)

- Created `scripts/run_phase10_skillcorner_phases.py` and saved `reports/phase10_skillcorner_phases.json` (`65.2 s`, `17,134` finite 1 Hz `camera_present` team-frames across `1996435` [`105×68 m`], `2015213` [`106×68 m`], `2017461` [`105×68 m`]). Zero-shot transfer from frozen Metrica `G1+G2` `k=4` models (`25 Hz → 10 Hz`) with explicit separation of `detected_only`, `const_vel` (`max_gap_s=1.5 s`), and provider `EXTRAPOLATED` upper-bound reference.
- **Cluster-to-phase alignment (zero-shot Metrica → SkillCorner):**
  - `TIP` vs `OTIP` purity: **`0.707`** (`full_raw` KM) / **`0.699`** (`shape_only` KM); `NMI = 0.135 / 0.139`.
  - `TIP` (8 phases): `NMI = 0.247 / 0.253`, `ARI = 0.188 / 0.186`, `purity = 0.481 / 0.480`.
  - `OTIP` (8 phases): `NMI = 0.181 / 0.211`, `ARI = 0.139 / 0.167`, `purity = 0.443 / 0.460`.
  - Combined 15 active labels: `NMI = 0.245 / 0.259`, `ARI = 0.144 / 0.151`, `purity = 0.328 / 0.335`.
- **Native camera-exit missingness is strongly tactically non-random (`2.6×` spread):**
  - Highest missingness (stretched/fast phases): `TIP transition` (`44.7%`, `||Δc||=9.26 m`, `b_L=-15.34 m`, `cov=88.2%`), `OTIP high_block` (`41.0%`, `9.12 m`, `b_L=-14.39 m`), `TIP quick_break` (`39.5%`, `9.38 m`, `b_L=-17.48 m`), `OTIP defending_transition` (`35.4%`, `8.03 m`, `b_L=-17.52 m`), `TIP build_up` (`33.4%`, `7.93 m`, `b_L=-14.40 m`).
  - Lowest missingness (compact phases): `OTIP low_block` (`17.0%`, `3.51 m`, `b_L=-7.80 m`), `OTIP defending_set_play` (`17.9%`, `2.14 m`, `b_L=-4.59 m`), `OTIP medium_block` (`23.7%`, `4.10 m`, `b_L=-5.95 m`).
- **Native `const_vel` recovery confirmed (`18.8%` filled vs. `EXTRAPOLATED` ref):**
  - `full_raw`: `KM ARI 0.388 → 0.474` (`+0.086`), `GMM ARI 0.312 → 0.379`, `cov 95.8% → 97.5%`, `||Δc|| 5.66 → 4.86 m` (`p95 14.34 → 13.47 m`), `AUC_post 0.743 → 0.772`, `AUC_dM 0.684 → 0.704`.
  - `shape_only`: `KM ARI 0.315 → 0.419` (`+0.104`), `GMM ARI 0.235 → 0.294`, `cov 96.3% → 97.8%`, `AUC_post 0.709 → 0.741`, `AUC_dM 0.663 → 0.681`.

## Completed (Phase 9.5)

- Created `scripts/plot_phase9_figure.py` (Okabe-Ito palette matching `fig1–fig5`, 300 dpi) and generated `reports/figures/phase9/fig6_imputation_recovery_vs_provenance.png` (2×3 panel: `KM ARI` vs `Fill %`, Hungarian role flip rate %, and `AUC_post` vs `AUC_raw` across `edge_18m` & contiguous 10 Hz `camera_polygon`). Visually inspected and raised Panel C `ylim` to clear the `0.815` label from the legend.
- Updated `docs/paper_draft.md` (status `Phases 0–9.5`, new **Section `4.8`**) with all 3 comparison tables (`rand_20`, `edge_18m`, contiguous `camera_polygon`), the `role_template` oracle-eligibility caveat, link to `fig6`, and core `DEC-008` provenance takeaway.

## Completed (Phase 9)

- Created `src/tactiq/imputation/` (`__init__.py`, `baselines.py`) implementing three read-only, non-destructive baselines preserving every `OBSERVED` coordinate untouched and tagging fills via `EstimateSource`:
  - `temporal_linear_interpolation` (`max_gap_s=2.0 s`, strictly internal same-period, `INTERPOLATED`).
  - `constant_velocity_extrapolation` (`max_gap_s=1.5 s`, forward same-period, `max_vel_baseline_gap_s=0.5 s`, `EXTRAPOLATED`).
  - `role_template_fallback` (frozen `G1+G2` 10-role Hungarian offsets around observed `c_obs`, `MODEL_ESTIMATED`).
- Added `tests/test_imputation.py` (gap caps, period isolation, zero mutation of `OBSERVED`, `EstimateSource` tagging, Period 2 rotation).
- Created `scripts/run_phase9_imputation_eval.py` → `reports/phase9_imputation_eval.json` (`244.4 s`, full continuous 25 Hz `G3`, `seed=42`) across `rand_20` (`20.00%`), `edge_18m` (`32.64%`), and contiguous 10 Hz SkillCorner `camera_polygon` (`36.82%`).
- **Key findings:**
  - `rand_20` (short ~0.05 s optical flickers): `linear_interp` & `const_vel` recover `KM ARI = 0.997–1.000`, `||Δc|| = 0.00 m`, `flip ≤ 0.01%`; `role_template` collapses `full_raw` (`KM ARI = -0.001`, `dM_min = 83.46`) via velocity-teleport spikes.
  - **Contiguous SkillCorner `camera_polygon` (`36.82%` drop):** `const_vel` (`25.2%` filled) is the clear honest winner — `KM ARI 0.254 → 0.357` (`full_raw`), `0.199 → 0.315` (`shape_only`), `||Δc|| 8.32 → 6.52 m`, `dy_world +2.67 → +2.11 m`, flips `37.93% → 29.44%`, while keeping `AUROC(miss_post) = 0.792 / 0.756`. `linear_interp` (`7.8%` filled) lifts `KM ARI` modestly (`0.283 / 0.229`).
  - **Dangerous silent-failure proof (`role_template`):** On `edge_18m` (`100%` filled) and `camera_polygon` (`94.9%` filled), `role_template` destroys `full_raw` (`dM_min = 14.43` on `camera_polygon`), **artificially suppresses `shape_only` `dM_min` (`5.35 → 1.82` on `edge_18m`, `5.30 → 2.44` on `camera_polygon`)**, blinds `AUROC(miss_post)` (`0.500`), leaves `||Δc||` broken (`5.36 / 8.19 m`), and worsens role flips (`37.9 → 51.5% / 55.7%`).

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

- **Deferred to Stage 3b / 4:** Broadcast CV / raw video pipeline, MP4 encoding (`ffmpeg` absent), persistent derived caches, cross-league expansion beyond A-League, shared BHITK/BroadTrack homography drift, and PyTorch sequence architectures (e.g., Set Transformer / GRU) if multi-second `> 1.5 s` gaps justify installing PyTorch.
- **Open literature items:** Complete `[PENDING EXTERNAL VERIFICATION]` checks listed in [`docs/literature_review.md`](docs/literature_review.md) before camera-ready submission.
- **Immediate next step:** Drop a second real broadcast clip (with camera cuts/replays) at `data/raw/video/sample_clip_2.mp4` (gitignored), then run `scripts/run_phase16e_stress_test.py` and `scripts/plot_phase16e_figure.py`.
