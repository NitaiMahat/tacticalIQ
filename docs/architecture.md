# Architecture

TactIQ implements the approved **DEC-008** refined hybrid tracking pipeline under `src/tactiq`:

- `src/tactiq/tracking.py` — provider-independent `TrackingData` container (read-only dense NumPy core, `CoordinateSpec`, `TeamMetadata`, `PlayerMetadata`, `InferredSubstitutionSpan`, `ObservationStatus`, `ParticipationStatus`, `EstimateSource`, `FrameFlag`, zero-copy slicing, and lazy `to_long_dataframe` / `to_wide_dataframe`).
- `src/tactiq/coordinates.py` — explicit, invertible `float64`-computed coordinate transformations (`normalized_top_left`, `metric_top_left`, `metric_bottom_left`, `metric_center`) preserving `NaN`s and out-of-bounds values without mutating source arrays.
- `src/tactiq/loading/metrica.py` — reusable `load_metrica_match` adapter for Metrica CSV format (Games 1 & 2), validating SHA-256 manifests, Home/Away temporal alignment, and ball-array agreement before deduplication. (Metrica Game 3 EPTS XML/txt + JSON adapter deferred.)
- `src/tactiq/visualization/pitch.py` & `animation.py` — true-aspect `mplsoccer` pitch reconstruction (`plot_frame`) and timestamp-paced short-clip animation (`animate_interval`) reusing static pitch geometry and splitting trails across missing frames and period breaks.

Future perception components recover tracking from video, with `TrackingData` as the boundary to tactical intelligence. Existing tracking datasets enter that boundary directly. Raw files remain immutable under `data/raw/`; notebooks (`notebooks/01_data_exploration.ipynb`) consume `src/tactiq` without duplicating production logic. Match-group evaluation and train-only learned transformations minimize leakage.
