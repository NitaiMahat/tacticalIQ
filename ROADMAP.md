# Provisional roadmap

Phases have no fixed deadlines.

## Phase 0 — Research and data foundations

- Objective: Research and data foundations.

- Deliverables: Repository initialization; literature review; data acquisition; structure, quality and coordinate investigation; initial visualization; hypotheses.

- Evaluation criteria: Verified inputs, reproducible audit and initial visualization.

- Dependencies: None.

- Status: Completed (initial foundation + Game 1/2/3 acquisition, cross-match audit, notebook execution, and initial pitch reconstruction completed; deeper literature review remains ongoing).

- Open question: Confirm downstream Phase 2 handling of 1-frame overlaps and whether to add a Game 3 EPTS adapter before Phase 2.

## Phase 1 — Tracking data pipeline

- Objective: Tracking data pipeline.

- Deliverables: Reusable ingestion; standardized representation; coordinate conversion; identity management; event synchronization; missingness; replay and visualization; data tests.

- Evaluation criteria: Source-aligned validated representation and replay.

- Dependencies: Phase 0.

- Status: In progress (core complete for Metrica CSV Games 1 & 2: `tracking.py`, `coordinates.py`, `loading/metrica.py`, `visualization/pitch.py`, `visualization/animation.py`, unit & integration tests, executed notebook, Game 1 hero + diagnostic figures + 10 s GIF). Deferred: Metrica Game 3 EPTS adapter, persistent derived caches, and full-match replay.

- Open question: Should Game 3 EPTS (`metadata.xml` + `tracking.txt` + JSON events) be ingested via a custom adapter or `kloppy`?

## Phase 2 — Spatial mathematical modeling

- Objective: Spatial mathematical modeling.

- Deliverables: Centroids; width; length; compactness; convex hull; pairwise distances; defensive line height; occupation; velocity; acceleration.

- Evaluation criteria: Mathematically checked metrics with synthetic cases.

- Dependencies: Phase 1.

- Status: Planned.

- Open question: Which metrics are robust to incomplete observations?.

## Phase 3 — Formation and role discovery

- Objective: Formation and role discovery.

- Deliverables: Formation representation; role assignment; clustering baselines; identification; dynamic changes; annotated examples; stability.

- Evaluation criteria: Grouped evaluation and annotation/stability evidence.

- Dependencies: Phases 1–2.

- Status: Planned.

- Open question: What constitutes a formation change?.

## Phase 4 — Temporal tactical discovery

- Objective: Temporal tactical discovery.

- Deliverables: Possession segmentation; sequence representations; movement patterns; time-series similarity; recurrent structures; passing sequences; transitions; unsupervised discovery.

- Evaluation criteria: Reproducible sequence baselines and stability.

- Dependencies: Phases 1–3.

- Status: Planned.

- Open question: What temporal window is informative?.

## Phase 5 — Partial observability research

- Objective: Partial observability research.

- Deliverables: Missing observations; synthetic masks; broadcast visibility; noise; estimation; uncertainty; robustness; ablations; baseline comparisons.

- Evaluation criteria: Recovery curves, calibration and controlled comparisons.

- Dependencies: Phases 1–4.

- Status: Planned.

- Open question: Which patterns remain identifiable?.

## Phase 6 — Computer vision

- Objective: Computer vision.

- Deliverables: Player and ball detection; tracking; team classification; pitch registration; homography; camera movement; identities; broadcast reconstruction.

- Evaluation criteria: Validated reconstruction and tracking errors.

- Dependencies: Reference pipeline and robustness baseline.

- Status: Planned.

- Open question: How do camera cuts affect reconstruction?.

## Phase 7 — Integrated evaluation

- Objective: Integrated evaluation.

- Deliverables: End-to-end testing; error propagation; cross-match and cross-team generalization; performance; reproducibility.

- Evaluation criteria: Independent evaluation and measured compute costs.

- Dependencies: Phases 1–6.

- Status: Planned.

- Open question: How does perception error propagate?.

## Phase 8 — Product and research presentation

- Objective: Product and research presentation.

- Deliverables: Interactive visualization; evidence-based scouting; demo; paper; documentation; portfolio.

- Evaluation criteria: Reproducible evidence-linked research and demo.

- Dependencies: Phase 7.

- Status: Planned.

- Open question: What evidence supports scouting interpretations?.
