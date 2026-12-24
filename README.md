# TactIQ — Uncertainty-Aware Football Tactical Intelligence

A provenance-preserving Python research framework and broadcast computer vision pipeline for analyzing team-level tactical patterns from spatiotemporal football tracking data and single-camera broadcast video under partial observability.

## Status (Phases 0–16E Complete)

- **23 tracking matches across 3 schemas:** Metrica Sports Sample Games 1–2 (legacy CSV, `25 Hz`), Metrica Game 3 (FIFA EPTS XML/TXT/JSON, `25 Hz`), and all `20/20` MIT-licensed SkillCorner Open Data A-League matches (`104×68`, `105×68`, `106×68 m`, `10 Hz` JSONL with native `is_detected` and `camera_polygon`; `118,794` camera-present `1 Hz` team-frames).
- **Provenance-safe core (`DEC-008`):** Read-only dense NumPy `TrackingData` separating `ObservationStatus`, `ParticipationStatus`, and `EstimateSource` (`NONE`, `INTERPOLATED`, `EXTRAPOLATED`, `MODEL_ESTIMATED`), with sidecar isolation via `SkillCornerExtras` and `BroadcastCVExtras`.
- **Empirical benchmark & manuscript:** Leave-one-match-out clustering (`k = 4`), Hungarian role matching, Mahalanobis vs. entropy OOD diagnostics, bounded imputation baselines, pure-NumPy heteroscedastic masked temporal MLP (`> 1.5 s` gaps), AR(1) correlated-noise and 5-seed robustness checks, **14 verified 300-dpi figures** (`fig1`–`fig14`), full monochrome academic paper ([`docs/paper_draft.md`](docs/paper_draft.md), [`docs/TactIQ_Paper.pdf`](docs/TactIQ_Paper.pdf), [`docs/TactIQ_Paper.html`](docs/TactIQ_Paper.html)), and [`docs/literature_review.md`](docs/literature_review.md) (`7` verified primary citations).
- **End-to-end broadcast CV pipeline & demo:** `yolo11n.pt` + ByteTrack, HSV saturation jersey clustering, pitch-plane PyrLK homography, cut-gated Hungarian tracklet stitching, dead-ID boundary guarding, `2×2` tiled ball detection (`4.4% → 64.9%` directly `OBSERVED`; `96.1%` w/ sidecar bridges), synthetic camera-cut stress test (`P/R/F1 = 1.00`, `0` cross-cut slots), and an interactive Streamlit web app (`demo/app.py`) with browser-playable H.264 preview encoding.
- **Validation:** `57/57` automated pytest tests passing; Ruff lint and format clean. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for full phase history.

## Key Verified Findings

- **Tactically non-random missingness (`20/20` SkillCorner matches):** `3.34×` spread from `OTIP high_block` (`45.4 ± 2.9%`) to `OTIP defending_set_play` (`13.6 ± 2.7%`); `19/20` matches show near-side > far-side dropout (`+3.25 ± 0.85 pp`).
- **Hidden perspective drift:** Replaying `102,919` real SkillCorner camera polygons onto unseen Metrica Game 3 induces `+3.26 ± 0.10 m` `dy_world` centroid drift (`p95 = 20.80 m`) masked by Period 2 orientation flipping.
- **Regime-dependent uncertainty & provenance:** Predictive entropy fails under edge truncation (`AUROC = 0.364–0.502`), whereas Mahalanobis distance (`0.762–0.770`) and `missing_count` (`0.801–0.812`) detect errors. Bounded `const_vel (1.5 s)` improves `20/20` matches (`+0.086 ± 0.005` `full_raw` KM ARI, `AUC_post = 0.771`), whereas naive `role_template` filling blinds `AUC_post` (`0.500`).
- **Multi-second modeling (`> 1.5 s`):** Pure-NumPy heteroscedastic MLP cuts held-out `OBSERVED`-only RMSE from `15.87 m` to `6.73 m` (with paired teammate translation `Δc_{0,t}` capturing `83.8%` of the gain).
- **Real broadcast CV remediation (`sample_clip.mp4`, `30.0 s`, `1080p`):** Track slots `101 → 55`, trailing dead-ID fills `17,537 → 0`, ball `OBSERVED` `4.4% → 64.9%` (`717 → 263` `BALL_UNRESOLVED`).

## Quickstart

### 1. Environment & Tests
Follow [docs/setup.md](docs/setup.md), then verify the local environment:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest -v
```

### 2. Interactive Streamlit Demo
Launch the read-only showcase / live `.mp4` upload app (optional dependencies listed in [`demo/requirements_demo.txt`](demo/requirements_demo.txt)):

```bash
.venv/bin/streamlit run demo/app.py
```

### 3. Export the Paper (HTML & PDF)
Regenerate the monochrome academic manuscript with all 14 color figures embedded offline (requires Google Chrome locally):

```bash
.venv/bin/python scripts/export_paper.py
```

## Data & Licensing

- **Metrica Sports Sample Data (Games 1–3):** Anonymized tracking and events from [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data) (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`). Contains **no formal `LICENSE` file**; README requests attribution and responsible use. Redistribution and commercial terms remain unspecified.
- **SkillCorner Open Data (20/20 matches):** 2024/2025 Australian A-League `10 Hz` broadcast tracking from [SkillCorner/opendata](https://github.com/SkillCorner/opendata) (commit `4340d274572876239c154c90bc507a9b3250a656`), **MIT License** (copyright notice and attribution required; tracking `.jsonl` hosted via Git LFS).
- **Local media & derived caches:** All raw datasets (`data/raw/`), generated CV/demo outputs (`data/derived/`), videos (`*.mp4`), and model weights (`*.pt`) are gitignored. Raw datasets are SHA-256 verified against per-match `manifest.json` files.

## Repository Structure

- `src/tactiq/` — core package (`tracking`, `coordinates`, `loading/{metrica,metrica_epts,skillcorner,broadcast_cv,cv_postprocess}`, `metrics`, `quality`, `features`, `discovery`, `experiments`, `roles`, `imputation/{baselines,temporal_model}`, `visualization`)
- `demo/` — Streamlit interactive product demo (`app.py`, `pipeline_runner.py`, `requirements_demo.txt`)
- `scripts/` — dataset acquisition, Phase 3–16E experiments, plotting (`fig1`–`fig14`), and paper exporter (`export_paper.py`)
- `tests/` — offline unit and real-data integration suite (`57` pytest tests)
- `reports/` — JSON experiment artifacts, data audits, and 300-dpi figures (`fig1`–`fig14`)
- `docs/` — architecture, setup, paper manuscript (`paper_draft.md`, `TactIQ_Paper.pdf`, `TactIQ_Paper.html`), literature review, and development log
- `research/` — living research questions, decisions (`DEC-001`–`DEC-008`), hypotheses, and limitations
- `notebooks/` — interactive exploration (`01_data_exploration.ipynb`)

See [ROADMAP.md](ROADMAP.md), [PROJECT_STATUS.md](PROJECT_STATUS.md), and [research/limitations.md](research/limitations.md) for constraints and open items.
