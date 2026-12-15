# Physics-Guided Generative Inference from Partial Powder Diffraction

[Read the paper](report.pdf) · [Main source](report.tex) · [Appendix](appendix.tex)

This stage-closing draft has 12 pages: 6 main-text pages, 1 reference page and 5 appendix pages. It uses the frozen P0–P2 Pilot snapshot (seed 0). The later Pilot follow-up is reported separately in [reports/pilot_followup](../reports/pilot_followup/README.md); no main dataset, three-seed study or scaling experiment was completed.

## Compile

From this directory, with a TeX distribution containing pdfLaTeX, BibTeX and latexmk:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

All necessary tables, PDF figures, bibliography and conference style files are included. Compilation needs neither Python nor model weights. For Overleaf, upload this directory, choose `report.tex` as the main file, and select pdfLaTeX. The conference template is a formatting choice, not a publication or acceptance claim.

## Regenerate and verify

From the repository root:

```bash
python -m pip install numpy==1.26.4 matplotlib==3.9.4 PyMuPDF==1.26.5
python paper_initial/build_paper_assets.py
cd paper_initial
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
python review/verify_paper.py
```

The minimal frozen inputs are included in `../reports/physics_pilot/`. The builder performs no training. The verifier needs the `.aux` and `.log` files produced by compilation. PDF bytes may vary with library/TeX versions; checks compare reported values, structure and layout.

`review/verification.json` records the original reviewed PDF. `before_method_revision_20261204/style_hashes.json` contains only the style-integrity hashes required by the verifier; historical draft backups and preview images have been removed. The original report text, bibliography, tables, PDF figures and compiled PDF are preserved in this publication.
