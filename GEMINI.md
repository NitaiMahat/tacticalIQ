# TactIQ — Gemini Session Instructions

TactIQ — AI Football Tactical Intelligence is a Python research framework for observable tactical pattern discovery from spatiotemporal tracking data (and eventually broadcast footage).

Before substantial work, read [`AGENTS.md`](AGENTS.md) (primary shared rules) and [`PROJECT_STATUS.md`](PROJECT_STATUS.md) (current handoff state). Follow [`ROADMAP.md`](ROADMAP.md), [`research/decisions.md`](research/decisions.md), and [`docs/architecture.md`](docs/architecture.md) as needed.

## Core rules

- **Source of truth:** Treat the repository contents, tests, and verified local datasets as authoritative over prior chat summaries. Do not re-initialize existing structure or overwrite user changes.
- **Collaboration:** Work as a senior ML/research partner. Challenge weak assumptions, leakage, and premature complexity. Favor classical measurable baselines before advanced models. Implement routine scaffolding, diagnostics, docs, and tests independently; discuss and confirm significant mathematical algorithms or research decisions before implementing them. Avoid classroom lectures or quizzes.
- **Token efficiency:** Inspect files directly instead of asking the user to paste them. Prefer targeted edits, concise summaries, and focused test runs. Never dump large CSVs, full edited source files, or verbose logs into chat. Use repository docs as persistent memory.
- **Research integrity:** Clearly separate measured observations, derived metrics, inferences, estimates, interpretations, and unobservable intentions. Record proposed, implemented, tested, experimentally validated, and rejected work distinctly. Never fabricate citations, metrics, test outputs, or statistics.
- **Data integrity:** Keep raw datasets immutable and checksum-verified. Do not silently drop anomalies, interpolate missing values, clip coordinates, or invent participation intervals. Avoid random frame-level train/test splits; fit learned transforms on training data only.
- **Documentation:** After meaningful work, update `PROJECT_STATUS.md`, `docs/development_log.md`, and relevant records under `research/` or `docs/` without duplicating unchanged content.
- **Scope control:** Stay strictly within the authorized phase/sprint scope. Defer unapproved pipeline modules, algorithms, CV, neural networks, UI, and database work.
- **Validation & Git:** Run relevant `pytest` tests and `ruff` lint/format checks after code changes. Keep raw data, credentials, environments, and large generated artifacts out of Git. Never commit or push without explicit user authorization.
