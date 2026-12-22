# Dataset catalog

Provider documentation reviewed 2026-12-21. Metrica Games 1, 2, and 3 acquired locally (commit `e706dd506b360d69d9d123d5b8026e7c0236bcd8`).

| Source | Modalities and coordinates | Access, limitations, role |
|---|---|---|
| [Metrica Sports sample data](https://github.com/metrica-sports/sample-data) | **Games 1 & 2:** 3 CSVs (25 Hz normalized tracking, top-left origin, documented 105 × 68 m pitch, aligned CSV events). **Game 3:** FIFA EPTS (`metadata.xml` + `tracking.txt`, 25 Hz normalized, 35 players) + nested `events.json` (includes `CARRY`). No video supplied. | Public repo; **no formal LICENSE file** in root — README requests responsible use and public attribution. Redistribution and commercial permissions remain unspecified. Reference tracking baseline (Games 1 & 2 ingested; Game 3 inspected structurally, adapter deferred). |
| [SkillCorner Open Data](https://github.com/SkillCorner/opendata) | Broadcast-derived tracking at 10 Hz, metric center-origin axes, detected/extrapolated flags, dynamic events and phases. | Public repo with MIT license; credit SkillCorner. Investigate dataset-specific terms and video access. Useful for realistic observability and extrapolation comparisons. |
| [SoccerNet](https://www.soccer-net.org/) | Broadcast video and task-specific annotations for tracking, camera calibration, re-identification and action spotting. Frequency and coordinate conventions depend on task. | Verify task access agreements, rights and annotations before use. Potential CV benchmark. Continuous all-player ground truth is task dependent. |
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | JSON events, lineups and selected 360 event freeze frames. Sampling is event-based. Coordinate convention requires spec review. | Public research access; provider requires attribution and logo for public work. Inspect license before redistribution or commercial use. Potential event context. |

Provider-level descriptions verified, full task-specific specifications and licenses pending. Tracking time series differ from sparse events, event freeze frames, video, image annotations and extrapolated positions.
