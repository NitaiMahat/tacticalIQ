# Limitations

Broadcast framing, camera angles, cuts and occlusion introduce missing-not-at-random data and identity uncertainty. Incomplete tracking may reflect inactive players, missing detections or extrapolation. Tactical shapes are ambiguous without context, and unobserved coaching intentions cannot be recovered directly.

Sample matches are few and anonymized (currently Metrica Games 1–3; Games 1 & 2 CSV-loaded, Game 3 EPTS inspected structurally), limiting representativeness, cross-team/generalization tests and stable estimates. Ground-truth tactical labels and annotation consistency are uncertain. Unsupervised clusters may reflect nuisance variables, match context or sampling rather than meaningful tactics. Metrica's official sample-data repository contains **no formal LICENSE file** (README requests responsible use and public attribution); explicit redistribution and commercial permissions remain unverified.

## Evidence and interpretation distinctions (verified in Sprint 3)

- **Structured, nonuniform ball missingness vs confirmed MNAR:** Observed ball gaps in Game 1 (`39.14%`) and Game 2 (`41.01%`) cluster heavily around stoppages, but the exact underlying missingness mechanism (MNAR vs MAR conditional on unlogged camera/operator state) is not conclusively established from CSVs alone.
- **Complete recorded player observations vs ground truth:** Zero within-span NaN player gaps in Games 1 & 2 reflect *recorded provider outputs* (which may include optical smoothing, tracking interpolation, or operator corrections), not independently verified positional ground truth.
- **Suspected substitution export artifacts vs confirmed provider behavior:** Single-frame, bit-for-bit identical-coordinate 12-player overlaps appear at inferred substitution boundaries in both Game 1 (6) and Game 2 (4), consistent with an inclusive export handoff artifact, but not confirmed by provider documentation.
- **Possible coordinate clamping vs documented specification:** Exact player hits at `y = -0.05` / `1.05` occur in Game 1 (`734`) and Game 2 (`1,023`; Game 2 also hits `x = 1.05000`), suggesting possible provider clamping, though Metrica's README does not specify a clamping bound.
- **Event-tracking coordinate discrepancies vs confirmed tagging errors:** Non-zero distances between event `(X, Y)` and tracking ball `(x, y)` (median `~0.39 m`*, max `~82.99 m`* in Game 1) indicate cross-source discrepancies (potentially timing offsets, different definitions of event location, or manual tagging noise) rather than conclusively proven tagging errors.
