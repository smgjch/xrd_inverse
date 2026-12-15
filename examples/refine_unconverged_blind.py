"""Stage-3 high-mixing SMC refinement (4 chains x 2048 particles, 16 MH steps/stage)
for any blind physics128 observations that did not pass strict Stage-2 certification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from pathlib import Path

import numpy as np

from xrdbench.api import make_batch, sample_seeds
from xrdbench.bayes_posterior import (
    FastXRD,
    _run_single_smc_chain,
    mode_mass_discrepancy,
    resolve_blind_prior,
    split_rhat,
    summarize_particle_set,
    unit_to_nuisance,
)
from xrdbench.evaluate import score
from xrdbench.io import checked_load, concatenate, iter_observations, load_targets, manifest, read_json, write_json
from xrdbench.physics import expected_counts as ref_expected_counts, poisson_nll as ref_poisson_nll
from xrdbench.protocol import SAMPLES, rng_seed
from scipy.optimize import minimize
from examples.run_physics128_bayesian import export_submission

_FX: FastXRD | None = None


def _init(task: str):
    global _FX
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _FX = FastXRD(task)


def _solve_stage3(item: tuple[int, dict, int]) -> tuple[int, dict]:
    idx, obs, seed = item
    assert _FX is not None
    fx = _FX
    t0 = time.perf_counter()
    counts = obs["counts"]
    mask = obs["mask"].astype(bool)
    exposure = float(obs["exposure"])
    domain_name, prior_spec = resolve_blind_prior(mask, exposure, fx.task)
    n_chains, n_p, mh_k = 4, 2048, 16
    chains = []
    fcalls = 0
    for c_idx in range(n_chains):
        c_seed = rng_seed("blind-smc-stage3", str(obs["ids"]), c_idx)
        ch = _run_single_smc_chain(fx, counts, mask, exposure, prior_spec, n_p, mh_k, np.random.default_rng(c_seed))
        fcalls += ch["forward_calls"]
        chains.append(ch)

    u_chains = np.stack([c["v"][:, :2] for c in chains], axis=0)
    rhat_max = float(np.max(split_rhat(u_chains)))
    log_zs = np.array([c["log_z"] for c in chains], dtype=np.float64)
    half_u = u_chains[:2].reshape(-1, 2)
    other_u = u_chains[2:].reshape(-1, 2)
    full_u = u_chains.reshape(-1, 2)
    post_sd = np.maximum(full_u.std(axis=0, ddof=1), 1e-4)
    sum_half = summarize_particle_set(half_u)
    sum_full = summarize_particle_set(full_u)
    mean_shift = 100.0 * float(np.max(np.abs(sum_full["mean_u"] - sum_half["mean_u"])))
    mean_shift_sd = float(np.max(np.abs(half_u.mean(axis=0) - other_u.mean(axis=0)) / post_sd))
    end_shift = 100.0 * float(np.max(np.abs(sum_full["quantiles_u"][1:8] - sum_half["quantiles_u"][1:8])))
    mode_shift = mode_mass_discrepancy(sum_full["mode_masses"], sum_half["mode_masses"])
    unique_frac = float(len(np.unique(full_u[:, 0])) / len(full_u))
    ess_est = float(len(full_u) * unique_frac / max(1.0, rhat_max ** 2))

    certified = bool(
        rhat_max <= 1.03
        and ess_est >= 350.0
        and mean_shift_sd <= 0.15
        and mode_shift < 0.03
    )
    rng_out = np.random.default_rng(int(seed))
    perm = rng_out.choice(len(full_u), size=SAMPLES, replace=False)
    theta_samples = fx.lower + full_u[perm] * fx.width
    rng_h = np.random.default_rng(int(seed) ^ 0x5A5A)
    perm_h = rng_h.choice(len(half_u), size=SAMPLES, replace=False)
    theta_samples_half = fx.lower + half_u[perm_h] * fx.width

    full_v = np.concatenate([c["v"] for c in chains], axis=0)
    full_nll = np.concatenate([c["nll"] for c in chains], axis=0)
    best_i = int(np.argmin(full_nll))
    best_v = full_v[best_i].copy()
    best_val = float(full_nll[best_i])

    def obj_7d(v7):
        nonlocal fcalls
        vc = np.clip(v7, 1e-6, 1.0 - 1e-6)[None, :]
        th = fx.lower + vc[:, :2] * fx.width
        nu = unit_to_nuisance(vc[:, 2:], prior_spec)
        fcalls += 1
        return float(fx.poisson_nll(th, nu, exposure, counts, mask)[0])

    res_map = minimize(obj_7d, np.clip(best_v, 1e-5, 1.0 - 1e-5), method="Powell",
                       bounds=[(1e-6, 1.0 - 1e-6)] * 7, options={"xtol": 1e-4, "ftol": 1e-4, "maxiter": 80})
    cand_v = np.clip(res_map.x, 1e-6, 1.0 - 1e-6)
    cand_val = obj_7d(cand_v)
    if cand_val < best_val:
        best_val, best_v = cand_val, cand_v
    theta_map = fx.lower + best_v[:2] * fx.width
    nuis_map = unit_to_nuisance(best_v[2:], prior_spec)
    ref_nll = ref_poisson_nll(counts, ref_expected_counts(fx.task, theta_map, nuis_map, exposure), mask)

    return idx, {
        "point": theta_map,
        "samples": theta_samples,
        "samples_half": theta_samples_half,
        "diagnostics": {
            "mean_shift_sd": mean_shift_sd,
            "track": "blind",
            "inferred_prior_domain": domain_name,
            "analytic_no_signal": False,
            "certified_converged": certified,
            "strict_threshold_01_05_001": bool(mean_shift < 0.1 and end_shift < 0.5 and mode_shift < 0.01 and rhat_max <= 1.02),
            "escalated": True,
            "stage3_refined": True,
            "n_chains": n_chains,
            "particles_per_chain": n_p,
            "forward_calls": int(fcalls),
            "wall_seconds": time.perf_counter() - t0,
            "rhat_max": rhat_max,
            "log_z_std": float(np.std(log_zs, ddof=1)),
            "mean_shift_pct_prior": mean_shift,
            "endpoint_shift_pct_prior": end_shift,
            "mode_mass_shift": mode_shift,
            "n_modes_ge_0.01": int(len(sum_full["mode_masses"])),
            "top_mode_mass": float(sum_full["mode_masses"][0]),
            "ess_combined": ess_est,
            "mean_stages": float(np.mean([c["stages"] for c in chains])),
            "mean_accept_rate": float(np.mean([c["mean_accept_rate"] for c in chains])),
            "map_ref_nll_abs_diff": abs(best_val - ref_nll),
        },
    }


def load_pred_array(sub_dir: Path, key: str) -> np.ndarray:
    m = read_json(sub_dir / "manifest.json")
    return concatenate(checked_load(sub_dir, rec) for rec in m["files"])[key].copy()


def refine_task(data_root: Path, physics_root: Path, task: str, workers: int = 8):
    scope = physics_root / task / "blind"
    release = data_root / task / "blind" / "v0.1+v0.2"
    pub, priv = release / "public", release / "private"
    data_meta = manifest(pub)
    obs_arrays = concatenate(iter_observations(pub, "test", "physics128"))
    seeds = sample_seeds(make_batch(obs_arrays), 0)
    diags = read_json(scope / "per_observation_diagnostics.json")
    old_audit = read_json(scope / "convergence_audit.json")

    unconv_indices = [i for i, d in enumerate(diags) if not d["certified_converged"]]
    print(f"[{task}/blind] Stage-2 unconverged count: {len(unconv_indices)}/{len(diags)}; running Stage-3 (4x2048, 16 MH)...", flush=True)
    if not unconv_indices:
        return

    samples = load_pred_array(scope / "bayes_posterior_pred", "samples")
    samples_half = load_pred_array(scope / "smc_half_pred", "samples")
    points = load_pred_array(scope / "physics_map_pred", "point")

    t0 = time.perf_counter()
    items = [(i, {k: obs_arrays[k][i] for k in obs_arrays}, int(seeds[i])) for i in unconv_indices]
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(task,)) as pool:
        for idx, res in pool.map(_solve_stage3, items):
            points[idx] = res["point"]
            samples[idx] = res["samples"]
            samples_half[idx] = res["samples_half"]
            res["diagnostics"]["forward_calls"] += diags[idx]["forward_calls"]
            res["diagnostics"]["wall_seconds"] += diags[idx]["wall_seconds"]
            diags[idx] = res["diagnostics"]
            done += 1
            if done % 25 == 0 or done == len(items):
                print(f"[{task}/blind Stage-3] {done}/{len(items)} refined ({time.perf_counter()-t0:.1f}s)", flush=True)

    stage3_wall = old_audit["wall_clock_seconds"] + (time.perf_counter() - t0)
    # Archive pre-stage3 audit and rewrite updated submissions + scores + audit
    write_json(scope / "convergence_audit_pre_stage3.json", old_audit)
    for d_sub in ("bayes_posterior_pred", "bayes_posterior_score", "physics_map_pred", "physics_map_score", "smc_half_pred", "smc_half_score"):
        target = scope / d_sub
        if target.exists():
            import shutil
            shutil.rmtree(target)

    ids = obs_arrays["ids"]
    mean_cpu = float(np.mean([d["wall_seconds"] for d in diags]))
    mean_fc = float(np.mean([d["forward_calls"] for d in diags]))
    conv_rate = float(np.mean([d["certified_converged"] for d in diags]))
    base_meta = {
        "training_dataset_id": None, "training_suite": "none_exact_simulator", "training_seed": 0,
        "unique_train_structures": 0, "extra_simulations": 0, "external_pretraining": False,
        "postprocessing": "none", "hardware": "CPU (Xeon Platinum 8336C, IEEE-754 float64)",
        "wall_seconds_physics128": stage3_wall, "cpu_seconds_per_observation_mean": mean_cpu,
        "forward_calls_per_observation_mean": mean_fc, "certified_convergence_rate": conv_rate,
    }
    export_submission(pub, scope / "bayes_posterior_pred", "posterior", {
        **base_meta, "method_name": "Physics-BayesPosterior",
        "implementation": "4chain_adaptive_tempered_smc_marginalized_nuisance_3stage",
        "point_rule": "sample_marginal_median", "certified_reference": conv_rate >= 0.95,
    }, ids, {"samples": samples}, stage3_wall, mean_cpu)
    score(pub, scope / "bayes_posterior_pred", scope / "bayes_posterior_score", priv)

    export_submission(pub, scope / "physics_map_pred", "point", {
        **base_meta, "method_name": "Physics-ProfileMAP",
        "implementation": "7d_joint_theta_nuisance_profile_map_not_marginal_posterior",
        "point_rule": "joint_profile_likelihood_map",
    }, ids, {"point": points}, stage3_wall, mean_cpu)
    score(pub, scope / "physics_map_pred", scope / "physics_map_score", priv)

    export_submission(pub, scope / "smc_half_pred", "posterior", {
        **base_meta, "method_name": "Physics-SMC-2Chain-Half",
        "point_rule": "sample_marginal_median", "certified_reference": False,
    }, ids, {"samples": samples_half}, stage3_wall, mean_cpu)
    score(pub, scope / "smc_half_pred", scope / "smc_half_score", priv)
    rep_sub = read_json(scope / "smc_half_score" / "metrics.json")

    labels = load_targets(pub, "test", priv)
    sel = np.isin(labels["ids"], ids)
    labels = {k: v[sel] for k, v in labels.items()}
    lo = np.asarray(data_meta["config"]["task"]["lower"])
    hi = np.asarray(data_meta["config"]["task"]["upper"])
    u_true = (labels["theta"] - lo) / (hi - lo)
    near_boundary = np.min(np.minimum(u_true, 1.0 - u_true), axis=1) < 0.05
    cond_arr = labels["condition"]

    def agg_diag(mask_bool: np.ndarray) -> dict:
        sub = [diags[i] for i in np.flatnonzero(mask_bool)]
        d_mean = [x["mean_shift_pct_prior"] for x in sub]
        d_end = [x["endpoint_shift_pct_prior"] for x in sub]
        d_mode = [x["mode_mass_shift"] for x in sub]
        modes = [x["n_modes_ge_0.01"] for x in sub]
        rhats = [x["rhat_max"] for x in sub]
        ess = [x["ess_combined"] for x in sub]
        return {
            "n_observations": len(sub),
            "certified_converged_fraction": float(np.mean([x["certified_converged"] for x in sub])),
            "rhat_lt_1.05_fraction": float(np.mean([r <= 1.05 for r in rhats])),
            "mean_shift_pct_prior_mean": float(np.mean(d_mean)),
            "mean_shift_pct_prior_p99": float(np.quantile(d_mean, 0.99)),
            "mean_shift_pct_prior_max": float(np.max(d_mean)),
            "endpoint_shift_pct_prior_mean": float(np.mean(d_end)),
            "endpoint_shift_pct_prior_p99": float(np.quantile(d_end, 0.99)),
            "endpoint_shift_pct_prior_max": float(np.max(d_end)),
            "mode_mass_shift_mean": float(np.mean(d_mode)),
            "mode_mass_shift_max": float(np.max(d_mode)),
            "multimodal_fraction_ge_2_modes": float(np.mean([m >= 2 for m in modes])),
            "max_modes_observed": int(np.max(modes)),
            "forward_calls_mean": float(np.mean([x["forward_calls"] for x in sub])),
            "cpu_seconds_mean": float(np.mean([x["wall_seconds"] for x in sub])),
            "map_ref_nll_max_abs_diff": float(np.max([x.get("map_ref_nll_abs_diff", 0.0) for x in sub])),
            "escalated_fraction": float(np.mean([x.get("escalated", False) for x in sub])),
            "stage3_refined_fraction": float(np.mean([x.get("stage3_refined", False) for x in sub])),
            "rhat_mean": float(np.mean(rhats)),
            "rhat_p99": float(np.quantile(rhats, 0.99)),
            "rhat_max": float(np.max(rhats)),
            "mean_shift_sd_mean": float(np.mean([x.get("mean_shift_sd", 0.0) for x in sub])),
            "mean_shift_sd_p99": float(np.quantile([x.get("mean_shift_sd", 0.0) for x in sub], 0.99)),
            "mean_shift_sd_max": float(np.max([x.get("mean_shift_sd", 0.0) for x in sub])),
            "ess_mean": float(np.mean(ess)),
            "ess_min": float(np.min(ess)),
            "log_z_std_mean": float(np.mean([x["log_z_std"] for x in sub])),
        }

    non_empty = cond_arr != "no_signal_stress"
    new_audit = {
        **old_audit,
        "wall_clock_seconds": stage3_wall,
        "stage2_certified_fraction": old_audit["overall_all_17_conditions"]["certified_converged_fraction"],
        "overall_all_17_conditions": agg_diag(np.ones(len(ids), dtype=bool)),
        "overall_non_empty_16_conditions": agg_diag(non_empty),
        "id_v0.1": agg_diag(np.isin(cond_arr, data_meta["config"]["evaluation_domains"]["v0.1"])),
        "id_v0.2": agg_diag(np.isin(cond_arr, data_meta["config"]["evaluation_domains"]["v0.2"])),
        "hard_mixed_all": agg_diag(np.char.startswith(cond_arr.astype(str), "hard_mixed_")),
        "hard_paired_all": agg_diag(np.char.startswith(cond_arr.astype(str), "hard_paired_")),
        "boundary_5pct_non_empty": agg_diag(near_boundary & non_empty),
        "no_signal_stress": agg_diag(cond_arr == "no_signal_stress"),
        "by_condition": {c: agg_diag(cond_arr == c) for c in sorted(set(cond_arr.tolist()))},
        "budget_refinement_domains": {"smc_half": {**rep_sub["by_domain"], "v0.1+v0.2": rep_sub["primary_id_macro"]}},
    }
    write_json(scope / "convergence_audit.json", new_audit)
    write_json(scope / "per_observation_diagnostics.json", diags)
    print(f"[{task}/blind Stage-3] COMPLETE! New conv_rate={conv_rate*100:.2f}% (was {old_audit['overall_all_17_conditions']['certified_converged_fraction']*100:.2f}%)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--physics-root", required=True, type=Path)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for t in args.tasks:
        refine_task(args.data_root, args.physics_root, t, args.workers)


if __name__ == "__main__":
    main()
