# Pilot follow-up, 2026-12-04

The user's latest instruction cancels main generation, main_physics128, three-seed main training, and scaling curves. `pilot_scope_override.json` supersedes the corresponding sections of the original immutable `confirmation_plan.json`. No main job was submitted. Earlier main-only implementation drafts are archived outside the active source.

1. `examples.run_confirmation_pilot_train`: two matched Blind 2D continuations and exactly four L64 corrections, then val128 selection. The completed earlier 7D no-physics/L16 continuations are reused with hash checks. P1 receives no further tuning if fewer than three paired ES confidence intervals improve.
2. `examples.calibrate_confirmation_svgd`: preregistered kernels, step schedules and step counts on val128. Final settings must use ten steps and 256 particles. Failure to reach 89–91% coverage is reported explicitly.
3. `examples.audit_confirmation_pilot`: freezes selections before new Pilot test audits. Exports full 512-structure native/fallback iid outputs; audits public-budget particle methods and point refinement on physics128. The wrapper distinguishes empty masks from informative observed zeros.
4. `examples.summarize_confirmation_pilot`: stratified reliability/rank plots, reference-selected ridge cases, empirical energy distances, paired OOD effects, fallback results, and a clearly exploratory Holm family. The numerical reference's certification status is retained per observation.

This is a single-training-seed Pilot study, not an independent confirmatory experiment. No seed standard deviation is available. Structure-bootstrap confidence intervals quantify test-structure uncertainty conditional on the trained weights. Earlier Pilot results were already inspected, so multiplicity adjustments cannot turn these follow-up analyses into preregistered confirmatory evidence.

The raw iid table uses the benchmark independent-pair ES. The refinement table uses all-pairs empirical V-statistic ES. Particle ranks are descriptive and are not tested against the iid SBC null. The 2,560-forward budget counts likelihood evaluations; any proposal encoder physics calls are separately disclosed. OOD numerical references are nominal-model posteriors, not a guarantee that the physical model matches the data.

Merlin workers use immutable source archives. Each submission is dry-run and prechecked, carries the returned precheck SID, has notifications disabled, and has a four-hour hard runtime cap. The original B2 queue entry was stopped before submitting the B4 fallback; there is no duplicate fit job.
