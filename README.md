# TactIQ — AI Football Tactical Intelligence

A research framework for discovering observable team-level tactical patterns from spatiotemporal football tracking data and eventually ordinary broadcast footage.

Broadcast observations are incomplete and noisy. Our candidate question asks which recurring patterns can be discovered and how reliably they can be recovered under partial observation. Classical baselines, measurable robustness and interpretable evidence guide the research.

## Status

**Phases 0–14 complete — Ready for Stage 2 Commit (23-Match Corpus + Submission-Ready Paper Draft):**
- **23 verified matches across 3 schemas:** Metrica Sports Sample Games 1–2 (legacy CSV, `25 Hz`), Metrica Game 3 (FIFA EPTS XML/TXT/JSON, `25 Hz`), and **all `20/20` SkillCorner Open Data A-League matches** (`104×68`, `105×68`, `106×68 m`, `10 Hz` JSONL with native `is_detected` & `camera_polygon`; `118,794` camera-present `1 Hz` team-frames).
- **Provenance-safe core (`DEC-008`):** Read-only dense NumPy `TrackingData` separating `ObservationStatus`, `ParticipationStatus`, and `EstimateSource` (`NONE`, `INTERPOLATED`, `EXTRAPOLATED`, `MODEL_ESTIMATED`); SkillCorner extras kept separate in `SkillCornerExtras`.
- **Benchmarks, figures & manuscript:** Spatial metrics, kinematics, quality flags, conservative `PlayState`, K-Means/GMM LOMO & masking benchmarks, Hungarian role matching, `const_vel`/`linear_interp`/`role_template` imputation baselines, 20-match SkillCorner `phases_of_play` validation with match-level 95% Student-*t* CIs, AR(1) jitter + 5-seed init variance, **9 publication-ready 300-dpi figures** (`fig1–fig9`), **`51/51` pytest tests**, Ruff clean, polished [`docs/paper_draft.md`](docs/paper_draft.md) (Abstract, Intro, streamlined Results, Conclusion & Future Work, Phases 3–13 Reproducibility Table), and [`docs/literature_review.md`](docs/literature_review.md) (`7` verified primary citations).
- See [PROJECT_STATUS.md](PROJECT_STATUS.md) for detailed phase history. Deep learning and broadcast CV remain deferred to Stage 3.

## Planned architecture

```mermaid
flowchart TD
    A[Broadcast footage] --> B[Detection and tracking]
    B --> C[Camera calibration and pitch reconstruction]
    C --> D[Standardized positional data]
    T[Existing tracking datasets] --> D
    D --> E[Spatial and temporal feature extraction]
    E --> F[Tactical pattern discovery]
    F --> G[Uncertainty-aware inference]
    G --> H[Scouting intelligence]
```

## Reproduce

Follow [environment setup](docs/setup.md), then run the download and audit commands there. Open [the exploration notebook](notebooks/01_data_exploration.ipynb).

## Data & Licensing

- **Metrica Sports Sample Data (Games 1–3):** Anonymized tracking & events from [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data) (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`). Contains **no formal `LICENSE` file**; README requests attribution and responsible use. Redistribution and commercial terms remain unspecified.
- **SkillCorner Open Data (all `20` matches):** 2024/2025 Australian A-League `10 Hz` broadcast tracking from [SkillCorner/opendata](https://github.com/SkillCorner/opendata) (commit `4340d274572876239c154c90bc507a9b3250a656`), **MIT License** (copyright notice & attribution required; tracking `.jsonl` hosted via Git LFS).
- All raw datasets remain gitignored under `data/raw/` and SHA-256 verified against per-match `manifest.json` files.

## Repository

- `src/tactiq` package (`tracking`, `coordinates`, `loading/{metrica,metrica_epts,skillcorner}`, `metrics`, `quality`, `features`, `discovery`, `experiments`, `roles`, `imputation`, `visualization`)
- `scripts` dataset acquisition, audits, Phase 3–13 experiments & `fig1–fig9` plotting
- `data` gitignored raw source datasets (`metrica`, `skillcorner`) and derived outputs
- `notebooks` interactive exploration (`01_data_exploration.ipynb`)
- `tests` offline unit & real-data integration suite (`51` pytest tests)
- `reports` audit reports, JSON experiment results & 300-dpi figures (`fig1–fig9`)
- `research` living methodology, decisions (`DEC-001`–`DEC-008`), hypotheses & limitations
- `docs` setup, architecture, paper draft (`paper_draft.md`), literature review (`literature_review.md`) & dev log

See [roadmap](ROADMAP.md), [research questions](research/research_questions.md), [decisions](research/decisions.md), [hypotheses](research/hypotheses.md), [limitations](research/limitations.md) and [architecture](docs/architecture.md). Limited matches, uncertain labels and camera-dependent missingness constrain generalization.
