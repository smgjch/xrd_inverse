# Frozen P0–P2 inputs for the stage paper

These inputs reproduce the numbers and figures in [the paper](../../paper_initial/README.md). They are the earlier P0–P2 snapshot, not the later validation-calibrated follow-up.

- `matrix.csv`: 108 result rows for training variants, refinement modes and numerical references.
- `paired_comparisons.json`: structure-paired bootstrap differences.
- `baseline_tables.tex`: unchanged excerpts of the fair-baseline and observation-window tables from the historical progress report.
- `reference_comparison/paired.json`: numerical-reference distance comparisons, including certification sensitivity.
- Eight small `reference_comparison/*.npz` files: per-observation geometry diagnostics for raw cVAE and SVGD10; these are analysis inputs, not training datasets or checkpoints.
- `reference_comparison/ridge_zno_calibrated_q50.pdf`: the reference-selected illustration used by the paper.
- `p2_frozen_plan.json`: the original fixed refinement budget and settings.

Machine-specific archive prefixes in CSV/JSON metadata were replaced by `archive/`; numeric values and geometry files were preserved. Those archive paths are provenance identifiers, not additional files supplied by this repository. The public data are available on [Hugging Face](https://huggingface.co/datasets/smgjch/PXRD-LatticeBench). Full predictions and weights remain outside Git.

See [the complete analysis](../../docs/cvae_physics_results_20261204.md) for coverage failures, certification limits and compute accounting. Intervals describe test-structure variation conditional on a single training seed.
