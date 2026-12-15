# Pilot follow-up: separate result snapshot

[Findings and limitations](../../docs/PILOT_FINDINGS.md) · [Detailed results](research_report.md) · [Full 2,880-row table](pilot_tables.csv)

This single-seed follow-up adds matched 2D/7D continuations, the bounded P1 L64 correction, validation-selected SVGD schedules, a point-regression physics control, public no-signal fallback and OOD audits. It is separate from the earlier frozen P0–P2 snapshot used by the current paper; in particular the ZnO/blind refinement schedule differs.

The JSON files preserve validation decisions, method locks, gradient diagnostics, fallback results, point-cloud ridge diagnostics and new checkpoint hashes. Machine-specific storage prefixes were replaced by `archive/`; weights, all predictions, numerical-reference samples and operational logs are not bundled. Re-running the full audit requires those inputs or retraining; see [execution notes](../../docs/PILOT_EXECUTION.md).

Main data generation, main_physics128, three-seed training and scaling curves were cancelled. All intervals are conditional on one training seed; the follow-up remains exploratory despite Holm-adjusted comparisons. The raw i.i.d. and correlated-particle boards use different ES estimators and are reported separately.
