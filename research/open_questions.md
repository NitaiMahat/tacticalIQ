# Open questions

## Before reusable ingestion

1. ~~What exact header conventions, player IDs and missing-value tokens occur?~~ Answered for Metrica Game 1 in [`metrica_game_1_detailed_audit.md`](../reports/data_audit/metrica_game_1_detailed_audit.md) (3-row headers, `Player1`–`Player28`, `NaN` pairs, no partial pairs). Still unverified for Metrica Games 2/3 and SkillCorner.
2. ~~Are time and frame keys consistent across periods, teams and events?~~ Answered for Game 1: exact 25 Hz match across Home, Away, and Events; one sentinel `End Frame = 0` on `KICK OFF` row 0; halftime clock jump removed; Event-vs-Ball `Start X/Y` median error 0.39 m* with outliers up to 82.99 m*.
3. How should player participation, missing observations, 1-frame substitution overlaps, and ball records be encoded? Proposed in [`docs/tracking_representation.md`](../docs/tracking_representation.md) (`DEC-008`, awaiting approval).
4. What coordinate and orientation conventions must the standardized schema preserve? Raw unclipped coordinates + explicit `CoordinateSpec` + separate inferred attacking direction proposed in `DEC-008`; confirm before implementing `schema.py`.
5. Should Metrica Games 2 & 3 be acquired to test schema assumptions (exact `y = ±0.05` clamping, 1-frame overlaps, red cards) before freezing Phase 1 ingestion?

## Later

- How should tactical labels and meaningful baselines be defined?
- How can formation comparisons preserve translation or permutation invariance where appropriate?
- Which independent matches can support generalization and leakage-resistant splits?
- Which broadcast visibility patterns and uncertainty metrics are realistic?
- What usage permissions apply to public reports and future commercial work?
