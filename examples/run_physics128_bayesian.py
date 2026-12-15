"""Parallel physics128 numerical Bayesian posterior, MAP, and convergence audit runner."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from xrdbench.api import make_batch, sample_seeds
from xrdbench.bayes_posterior import (
    FastXRD,
    solve_blind_observation,
    solve_calibrated_observation,
    summarize_cell_posterior,
)
from xrdbench.evaluate import compare, score
from xrdbench.io import concatenate, iter_observations, load_targets, manifest, write_json
from xrdbench.protocol import SAMPLES
from xrdbench.submission import SubmissionWriter, validate_submission

_WORKER_FX: FastXRD | None = None
_WORKER_TRACK: str = ""


def _init_worker(task: str, track: str):
    global _WORKER_FX, _WORKER_TRACK
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_FX = FastXRD(task)
    _WORKER_TRACK = track
    if track == "calibrated":
        for pts in (33, 65, 129):
            _WORKER_FX.global_grid(pts)


def _solve_one_calibrated_with_levels(obs: dict, seed: int) -> dict:
    assert _WORKER_FX is not None
    fx = _WORKER_FX
    res = solve_calibrated_observation(fx, obs, seed)
    # Also draw 256 iid samples from coarse grid65 and grid129 to check ES/C90 convergence across levels
    mask = obs["mask"].astype(bool)
    rng65 = np.random.default_rng(int(seed) ^ 0x6565)
    rng129 = np.random.default_rng(int(seed) ^ 0x1291)
    if not mask.any():
        res["samples_grid65"] = fx.lower + rng65.random((SAMPLES, 2)) * fx.width
        res["samples_grid129"] = fx.lower + rng129.random((SAMPLES, 2)) * fx.width
    else:
        nuisance = np.asarray(obs["nuisance"], dtype=np.float64)
        exposure = float(obs["exposure"])
        counts = obs["counts"]
        for pts, key, r_gen in ((65, "samples_grid65", rng65), (129, "samples_grid129", rng129)):
            u_g, tt_g, sc_g = fx.global_grid(pts)
            nll_g = fx.poisson_nll_from_peaks(tt_g, sc_g, nuisance, exposure, counts, mask)
            w_g = np.full_like(u_g, 1.0 / pts)
            s_g = summarize_cell_posterior(u_g, w_g, nll_g)
            idx = r_gen.choice(len(u_g), size=SAMPLES, p=s_g["weights"])
            u_draw = np.clip(u_g[idx] + (r_gen.random((SAMPLES, 2)) - 0.5) * w_g[idx], 0.0, 1.0)
            res[key] = fx.lower + u_draw * fx.width
    return res


def _solve_chunk(items: list[tuple[int, dict, int]]) -> list[tuple[int, dict]]:
    assert _WORKER_FX is not None
    out = []
    for idx, obs, seed in items:
        if _WORKER_TRACK == "calibrated":
            r = _solve_one_calibrated_with_levels(obs, seed)
        else:
            r = solve_blind_observation(_WORKER_FX, obs, seed)
        out.append((idx, r))
    return out


def export_submission(public: Path, out_dir: Path, kind: str, metadata: dict,
                      ids: np.ndarray, payload: dict, total_wall: float, per_obs_sec: float):
    data = manifest(public)
    writer = SubmissionWriter(out_dir, data, "test", kind, metadata, view="physics128")
    writer.add(ids, payload)
    timing = {
        "source": "parallel_cpu_bayesian_solver",
        "verified_by_runner": True,
        "host_platform": platform.platform(),
        "wall_clock_total_seconds": total_wall,
        "cpu_core_seconds_per_observation_mean": per_obs_sec,
        "n_observations": int(len(ids)),
    }
    writer.finish(timing)
    val_res, _, _ = validate_submission(public, out_dir)
    if not val_res["passed"]:
        raise RuntimeError(f"Validation failed for {out_dir}")


def run_task_track(data_root: Path, out_root: Path, task: str, track: str, workers: int, inference_seed: int = 0):
    release = data_root / task / track / "v0.1+v0.2"
    public, private = release / "public", release / "private"
    data_meta = manifest(public)
    obs_arrays = concatenate(iter_observations(public, "test", "physics128"))
    batch_all = make_batch(obs_arrays)
    seeds = sample_seeds(batch_all, inference_seed)
    n_obs = len(obs_arrays["ids"])
    print(f"[{task}/{track}] Loaded {n_obs} physics128 observations; launching {workers} workers...", flush=True)

    items = [
        (i, {k: obs_arrays[k][i] for k in obs_arrays}, int(seeds[i]))
        for i in range(n_obs)
    ]
    # Interleave indices across chunks to balance full_high vs narrow windows across workers
    n_chunks = min(len(items), workers * 16); chunks = [items[c::n_chunks] for c in range(n_chunks) if items[c::n_chunks]]

    t_start = time.perf_counter()
    results: list[dict | None] = [None] * n_obs
    completed = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(task, track)) as pool:
        for chunk_out in pool.map(_solve_chunk, chunks):
            for idx, r in chunk_out:
                results[idx] = r
            completed += len(chunk_out)
            if completed % max(1, len(items) // 8) < len(chunk_out) or completed == n_obs:
                print(f"[{task}/{track}] {completed}/{n_obs} solved ({time.perf_counter() - t_start:.1f}s)", flush=True)
    total_wall = time.perf_counter() - t_start

    points = np.stack([r["point"] for r in results], axis=0)
    samples = np.stack([r["samples"] for r in results], axis=0)
    diags = [r["diagnostics"] for r in results]

    scope = out_root / task / track
    scope.mkdir(parents=True, exist_ok=True)
    ids = obs_arrays["ids"]
    mean_cpu_sec = float(np.mean([d["wall_seconds"] for d in diags]))
    mean_fcalls = float(np.mean([d["forward_calls"] for d in diags]))
    conv_rate = float(np.mean([d["certified_converged"] for d in diags]))

    base_meta = {
        "training_dataset_id": None,
        "training_suite": "none_exact_simulator",
        "training_seed": 0,
        "unique_train_structures": 0,
        "extra_simulations": 0,
        "external_pretraining": False,
        "postprocessing": "none",
        "hardware": f"CPU ({workers} workers, Xeon Platinum 8336C)",
        "wall_seconds_physics128": total_wall,
        "cpu_seconds_per_observation_mean": mean_cpu_sec,
        "forward_calls_per_observation_mean": mean_fcalls,
        "certified_convergence_rate": conv_rate,
    }

    # 1. Export & score Physics-BayesPosterior
    post_meta = {
        **base_meta,
        "method_name": "Physics-BayesPosterior",
        "implementation": (
            "adaptive_hierarchical_quadrature_exact_poisson"
            if track == "calibrated"
            else "4chain_adaptive_tempered_smc_marginalized_nuisance"
        ),
        "point_rule": "sample_marginal_median",
        "certified_reference": conv_rate >= 0.99,
    }
    export_submission(public, scope / "bayes_posterior_pred", "posterior", post_meta,
                      ids, {"samples": samples}, total_wall, mean_cpu_sec)
    score(public, scope / "bayes_posterior_pred", scope / "bayes_posterior_score", private)

    # 2. Export & score Physics-MAP / Physics-ProfileMAP
    map_name = "Physics-MAP" if track == "calibrated" else "Physics-ProfileMAP"
    map_meta = {
        **base_meta,
        "method_name": map_name,
        "implementation": (
            "multistart_2d_exact_poisson_map"
            if track == "calibrated"
            else "7d_joint_theta_nuisance_profile_map_not_marginal_posterior"
        ),
        "point_rule": "maximum_a_posteriori" if track == "calibrated" else "joint_profile_likelihood_map",
    }
    export_submission(public, scope / "physics_map_pred", "point", map_meta,
                      ids, {"point": points}, total_wall, mean_cpu_sec)
    score(public, scope / "physics_map_pred", scope / "physics_map_score", private)

    # 3. Also score intermediate resolution / half-chain budget to verify ES/C90 stability!
    level_scores = {}
    if track == "calibrated":
        sub_variants = [("grid65", "samples_grid65", "Physics-Grid65-Coarse"), ("grid129", "samples_grid129", "Physics-Grid129")]
    else:
        sub_variants = [("smc_half", "samples_half", "Physics-SMC-2Chain-Half")]
    for tag, key, mname in sub_variants:
        arr = np.stack([r[key] for r in results], axis=0)
        m_lvl = {**base_meta, "method_name": mname, "point_rule": "sample_marginal_median", "certified_reference": False}
        export_submission(public, scope / f"{tag}_pred", "posterior", m_lvl, ids, {"samples": arr}, total_wall, mean_cpu_sec)
        score(public, scope / f"{tag}_pred", scope / f"{tag}_score", private)
        rep_sub = json.loads((scope / f"{tag}_score" / "metrics.json").read_text())
        level_scores[tag] = {**rep_sub["by_domain"], "v0.1+v0.2": rep_sub["primary_id_macro"]}

    # 4. Summarize convergence & multimodality by condition and boundary subset
    labels = load_targets(public, "test", private)
    sel = np.isin(labels["ids"], ids)
    labels = {k: v[sel] for k, v in labels.items()}
    assert np.array_equal(labels["ids"], ids)
    lo = np.asarray(data_meta["config"]["task"]["lower"])
    hi = np.asarray(data_meta["config"]["task"]["upper"])
    u_true = (labels["theta"] - lo) / (hi - lo)
    near_boundary = np.min(np.minimum(u_true, 1.0 - u_true), axis=1) < 0.05

    def agg_diag(mask_bool: np.ndarray) -> dict:
        idxs = np.flatnonzero(mask_bool)
        sub = [diags[i] for i in idxs]
        if not sub:
            return {}
        d_mean = [x["mean_shift_pct_prior"] for x in sub]
        d_end = [x["endpoint_shift_pct_prior"] for x in sub]
        d_mode = [x["mode_mass_shift"] for x in sub]
        modes = [x["n_modes_ge_0.01"] for x in sub]
        fcalls = [x["forward_calls"] for x in sub]
        wsec = [x["wall_seconds"] for x in sub]
        out = {
            "n_observations": len(sub),
            "certified_converged_fraction": float(np.mean([x["certified_converged"] for x in sub])),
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
            "forward_calls_mean": float(np.mean(fcalls)),
            "cpu_seconds_mean": float(np.mean(wsec)),
            "map_ref_nll_max_abs_diff": float(np.max([x.get("map_ref_nll_abs_diff", 0.0) for x in sub])),
        }
        if track == "blind":
            rhats = [x["rhat_max"] for x in sub]
            ess = [x["ess_combined"] for x in sub]
            out.update({
                "strict_01_05_001_fraction": float(np.mean([x.get("strict_threshold_01_05_001", True) for x in sub])),
                "escalated_fraction": float(np.mean([x.get("escalated", False) for x in sub])),
                "rhat_mean": float(np.mean(rhats)),
                "rhat_p99": float(np.quantile(rhats, 0.99)),
                "rhat_max": float(np.max(rhats)),
                "mean_shift_sd_mean": float(np.mean([x.get("mean_shift_sd", 0.0) for x in sub])),
                "mean_shift_sd_p99": float(np.quantile([x.get("mean_shift_sd", 0.0) for x in sub], 0.99)),
                "mean_shift_sd_max": float(np.max([x.get("mean_shift_sd", 0.0) for x in sub])),
                "ess_mean": float(np.mean(ess)),
                "ess_min": float(np.min(ess)),
                "log_z_std_mean": float(np.mean([x["log_z_std"] for x in sub])),
            })
        else:
            out.update({
                "grid65_vs_final_mean_diff_pct_mean": float(np.mean([x.get("grid65_vs_final_mean_diff_pct", 0.0) for x in sub])),
                "grid65_vs_final_mean_diff_pct_max": float(np.max([x.get("grid65_vs_final_mean_diff_pct", 0.0) for x in sub])),
                "grid65_vs_final_endpoint_diff_pct_max": float(np.max([x.get("grid65_vs_final_endpoint_diff_pct", 0.0) for x in sub])),
            })
        return out

    cond_arr = labels["condition"]
    by_cond_diag = {c: agg_diag(cond_arr == c) for c in sorted(set(cond_arr.tolist()))}
    non_empty = cond_arr != "no_signal_stress"
    # Verify blind domain-prior resolution accuracy without label access:
    domain_check = None
    if track == "blind":
        expected_dom = np.where(np.char.startswith(cond_arr.astype(str), "hard_"), "v0.2", "v0.1")
        inferred_dom = np.array([d["inferred_prior_domain"] for d in diags])
        domain_check = {
            "exact_match_fraction_all_17_conditions": float(np.mean(expected_dom == inferred_dom)),
            "n_checked": int(n_obs),
        }

    audit_summary = {
        "task": task,
        "track": track,
        "dataset_id": data_meta["dataset_id"],
        "view": "physics128",
        "n_structures": 128,
        "n_observations": int(n_obs),
        "wall_clock_seconds": total_wall,
        "workers": workers,
        "overall_all_17_conditions": agg_diag(np.ones(n_obs, dtype=bool)),
        "overall_non_empty_16_conditions": agg_diag(non_empty),
        "id_v0.1": agg_diag(np.isin(cond_arr, data_meta["config"]["evaluation_domains"]["v0.1"])),
        "id_v0.2": agg_diag(np.isin(cond_arr, data_meta["config"]["evaluation_domains"]["v0.2"])),
        "hard_mixed_all": agg_diag(np.char.startswith(cond_arr.astype(str), "hard_mixed_")),
        "hard_paired_all": agg_diag(np.char.startswith(cond_arr.astype(str), "hard_paired_")),
        "boundary_5pct_non_empty": agg_diag(near_boundary & non_empty),
        "no_signal_stress": agg_diag(cond_arr == "no_signal_stress"),
        "by_condition": by_cond_diag,
        "domain_prior_resolution_audit": domain_check,
        "budget_refinement_domains": level_scores,
    }
    write_json(scope / "convergence_audit.json", audit_summary)
    write_json(scope / "per_observation_diagnostics.json", diags)
    print(
        f"[{task}/{track}] DONE in {total_wall:.1f}s! conv_rate={conv_rate*100:.2f}%, "
        f"mean_fcalls={mean_fcalls:.0f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", default=["rutile", "zno"])
    parser.add_argument("--tracks", nargs="+", default=["calibrated", "blind"])
    parser.add_argument("--workers", type=int, default=96)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        for track in args.tracks:
            if not (args.output_root / task / track / "convergence_audit.json").exists():
                run_task_track(args.data_root, args.output_root, task, track, args.workers)


if __name__ == "__main__":
    main()
