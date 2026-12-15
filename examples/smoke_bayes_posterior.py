import numpy as np
from pathlib import Path
from xrdbench.io import iter_observations, load_targets, concatenate
from xrdbench.bayes_posterior import FastXRD, solve_calibrated_observation, solve_blind_observation

data_root = Path("/tmp/xrd_p128_test")
for track, fn in (("calibrated", solve_calibrated_observation), ("blind", solve_blind_observation)):
    pub = data_root / "rutile" / track / "v0.1+v0.2" / "public"
    priv = data_root / "rutile" / track / "v0.1+v0.2" / "private"
    obs_all = concatenate(iter_observations(pub, "test", "physics128"))
    lbl_all = load_targets(pub, "test", priv)
    sel = np.isin(lbl_all["ids"], obs_all["ids"])
    lbl_all = {k: v[sel] for k, v in lbl_all.items()}
    fx = FastXRD("rutile")
    for cond in ("full_high", "hard_mixed_e100", "hard_paired_e300", "window26_30_stress", "no_signal_stress"):
        idx = int(np.flatnonzero(lbl_all["condition"] == cond)[0])
        obs = {k: obs_all[k][idx] for k in obs_all}
        truth = lbl_all["theta"][idx]
        res = fn(fx, obs, seed=42 + idx)
        med = np.median(res["samples"], axis=0)
        mre = float(np.mean(np.abs(med - truth) / truth) * 100)
        d = res["diagnostics"]
        ws, fc, cv = d["wall_seconds"], d["forward_calls"], d["certified_converged"]
        dm, de, nm = d["mean_shift_pct_prior"], d["endpoint_shift_pct_prior"], d["n_modes_ge_0.01"]
        if track == "blind":
            extra = f"rhat={d.get('rhat_max', 0):.3f} esc={d.get('escalated', False)} dom={d['inferred_prior_domain']}"
        else:
            extra = (
                f"lvl={d['final_level']} g65Err={d.get('grid65_vs_final_mean_diff_pct', 0):.3f}% "
                f"mapDiff={d.get('map_ref_nll_abs_diff', 0):.2e}"
            )
        print(
            f"{track:10s} {cond:20s} MRE={mre:.4f}% sec={ws:.3f} fcalls={fc:6d} "
            f"conv={cv} dMean={dm:.4f}% dEnd={de:.4f}% modes={nm} {extra}",
            flush=True,
        )
