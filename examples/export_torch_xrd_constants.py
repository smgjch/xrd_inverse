"""Offline-only crystallographic constant export; no pymatgen at torch runtime."""
import json
from pathlib import Path
from xrdbench.bayes_posterior import FastXRD

for task in ("rutile", "zno"):
    op = FastXRD(task)
    keys = ("zs", "coeffs", "qa", "qc", "A", "B", "D", "lower", "upper")
    data = {k: getattr(op, k).tolist() for k in keys}
    data.update(task=task, min_r=op.min_r, max_r=op.max_r,
                tol_tt=op.tol_tt, tol_int=op.tol_int,
                source="FastXRD shell enumeration; fixed fractional coordinates; pymatgen scattering coefficients")
    path = Path("xrdbench/assets") / f"{task}_shells.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(task, len(op.qa), path)
