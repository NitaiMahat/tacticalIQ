# TactIQ — AI Football Tactical Intelligence

A research framework for discovering observable team-level tactical patterns from spatiotemporal football tracking data and eventually ordinary broadcast footage.

Broadcast observations are incomplete and noisy. Our candidate question asks which recurring patterns can be discovered and how reliably they can be recovered under partial observation. Classical baselines, measurable robustness and interpretable evidence guide the research.

## Status

Phase 0 initializes local Python, data acquisition, preliminary CSV inspection and research records. See [actual progress](PROJECT_STATUS.md). Tactical algorithms, video reconstruction and scouting are planned.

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

Initial data is anonymized Game 1 tracking and events from [Metrica Sports](https://github.com/metrica-sports/sample-data). Credit Metrica for public uses. Redistribution and commercial permissions require further verification.

## Repository

- `src/tactiq` package foundation
- `scripts` acquisition and factual audit
- `data` ignored source and derived data
- `notebooks` interactive research
- `tests` initialization checks
- `reports` measured audit outputs and future figures
- `research` living methodology and experiment records
- `docs` setup, architecture, dataset catalog and log

See [roadmap](ROADMAP.md), [research questions](research/research_questions.md), [decisions](research/decisions.md), [hypotheses](research/hypotheses.md), [limitations](research/limitations.md) and [architecture](docs/architecture.md). Limited matches, uncertain labels and camera-dependent missingness constrain generalization.
