"""Unified scoring, calibration, OOD/stress, and paired bootstrap comparison for:
1) Frozen Fair Starting-Line Experiment on view=full (512 test structures, 8704 spectra/config):
   ConvNeXt1D, ConvNeXt-MDN8, Conditional-NSF-NPE, ConvNeXt-cVAE (+ PriorMean, PriorSampler)
2) Matched view=physics128 (128 hash-selected test structures, 2176 spectra/config):
   Physics-BayesPosterior, Physics-MAP / Physics-ProfileMAP,
   ConvNeXt1D, ConvNeXt-MDN8, Conditional-NSF-NPE, ConvNeXt-cVAE (+ PriorMean, PriorSampler)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from xrdbench.evaluate import compare, score
from xrdbench.io import load_npz, read_json, write_json
from xrdbench.metrics import cluster_ci
from xrdbench.submission import run


def extract_matrix_and_conditions(scored_dir: Path, task: str, track: str, view: str, label_override: str | None = None):
    report = read_json(scored_dir / "metrics.json")
    raw = load_npz(scored_dir / "per_sample_metrics.npz")
    meta = report["method_metadata"]
    method_name = label_override or meta["method_name"]
    identity = {
        "task": task,
        "track": track,
        "view": view,
        "method": method_name,
        "training_suite": meta.get("training_suite", "none"),
        "seed": meta.get("training_seed", meta.get("seed", 0)),
    }
    evaluated = {**report["by_domain"], "v0.1+v0.2": report["primary_id_macro"]}
    matrix_rows = []
    for domain, values in evaluated.items():
        names = report["id_conditions"]
        if domain == "v0.1":
            names = [c for c in names if not c.startswith("hard_")]
        elif domain == "v0.2":
            names = [c for c in names if c.startswith("hard_")]
        sel = np.isin(raw["condition"], names)
        mre_ci = cluster_ci(raw["absolute_relative_error"][sel].mean(-1) * 100.0, raw["group_ids"][sel])
        es_ci = (
            cluster_ci(raw["energy_score"][sel], raw["group_ids"][sel])["ci95"]
            if "energy_score" in raw
            else ["", ""]
        )
        matrix_rows.append({
            **identity,
            "evaluation_suite": domain,
            "n_structures": values["n_structures"],
            "n_observations": values["n_observations"],
            "mean_relative_error_percent": float(np.mean(values["absolute_relative_error"]) * 100.0),
            "mre_ci95_low": mre_ci["ci95"][0],
            "mre_ci95_high": mre_ci["ci95"][1],
            "mae_a_angstrom": float(values["mae_angstrom"][0]),
            "mae_c_angstrom": float(values["mae_angstrom"][1]),
            "normalized_mae": float(values["normalized_mae"]),
            "success_0.1pct_percent": 100.0 * float(values["success_rel_0.001"]),
            "success_0.5pct_percent": 100.0 * float(values["success_rel_0.005"]),
            "p95_max_rel_error_percent": 100.0 * float(values["p95_max_relative_error"]),
            "energy_score": float(values["energy_score"]) if "energy_score" in values else "",
            "es_ci95_low": es_ci[0],
            "es_ci95_high": es_ci[1],
            "coverage50_mean_percent": 100.0 * float(np.mean(values["marginal_coverage_0.5"])) if "marginal_coverage_0.5" in values else "",
            "coverage80_mean_percent": 100.0 * float(np.mean(values["marginal_coverage_0.8"])) if "marginal_coverage_0.8" in values else "",
            "coverage90_mean_percent": 100.0 * float(np.mean(values["marginal_coverage_0.9"])) if "marginal_coverage_0.9" in values else "",
            "coverage95_mean_percent": 100.0 * float(np.mean(values["marginal_coverage_0.95"])) if "marginal_coverage_0.95" in values else "",
            "width90_prior_percent": 100.0 * float(np.mean(values["interval_width_normalized_0.9"])) if "interval_width_normalized_0.9" in values else "",
            "oracle64_success_0.5pct_percent": 100.0 * float(values["oracle_success_rel_0.005_at_64"]) if "oracle_success_rel_0.005_at_64" in values else "",
            "out_of_prior_percent": 100.0 * float(values["out_of_prior"]),
            "failure_rate_percent": 100.0 * float(values["failure_rate"]),
        })

    # Window-design macro decomposition on v0.2 (hard_mixed vs hard_paired)
    window_rows = []
    for w_tag in ("mixed", "paired"):
        sel_w = np.char.startswith(raw["condition"].astype(str), f"hard_{w_tag}_")
        if np.any(sel_w):
            mre_w = float(raw["absolute_relative_error"][sel_w].mean() * 100.0)
            s05_w = float(raw["success_rel_0.005"][sel_w].mean() * 100.0)
            es_w = float(raw["energy_score"][sel_w].mean()) if "energy_score" in raw else ""
            c90_w = float(raw["marginal_coverage_0.9"][sel_w].mean() * 100.0) if "marginal_coverage_0.9" in raw else ""
            w90_w = float(raw["interval_width_normalized_0.9"][sel_w].mean() * 100.0) if "interval_width_normalized_0.9" in raw else ""
            window_rows.append({
                **identity,
                "window_group": w_tag,
                "mean_relative_error_percent": mre_w,
                "success_0.5pct_percent": s05_w,
                "energy_score": es_w,
                "coverage90_mean_percent": c90_w,
                "width90_prior_percent": w90_w,
            })

    cond_rows = []
    for cond, values in report["by_condition"].items():
        cond_rows.append({
            **identity,
            "condition": cond,
            "n_structures": values["n_structures"],
            "mean_relative_error_percent": float(np.mean(values["absolute_relative_error"]) * 100.0),
            "success_0.5pct_percent": 100.0 * float(values["success_rel_0.005"]),
            "energy_score": float(values["energy_score"]) if "energy_score" in values else "",
            "coverage90_mean_percent": 100.0 * float(np.mean(values["marginal_coverage_0.9"])) if "marginal_coverage_0.9" in values else "",
            "width90_prior_percent": 100.0 * float(np.mean(values["interval_width_normalized_0.9"])) if "interval_width_normalized_0.9" in values else "",
        })
    return matrix_rows, window_rows, cond_rows


def paired_mre_diff_pct(score_a: Path, score_b: Path, domain: str) -> dict:
    rep_a = read_json(score_a / "metrics.json")
    raw_a = load_npz(score_a / "per_sample_metrics.npz")
    raw_b = load_npz(score_b / "per_sample_metrics.npz")
    assert np.array_equal(raw_a["ids"], raw_b["ids"])
    names = rep_a["id_conditions"]
    if domain == "v0.1":
        names = [c for c in names if not c.startswith("hard_")]
    elif domain == "v0.2":
        names = [c for c in names if c.startswith("hard_")]
    sel = np.isin(raw_a["condition"], names)
    diff = (raw_a["absolute_relative_error"][sel].mean(-1) - raw_b["absolute_relative_error"][sel].mean(-1)) * 100.0
    return cluster_ci(diff, raw_a["group_ids"][sel])


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--convnext-root", required=True, type=Path)
    parser.add_argument("--nsf-root", required=True, type=Path)
    parser.add_argument("--fair-root", required=True, type=Path)
    parser.add_argument("--physics-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)

    full_matrix, full_windows, full_conds = [], [], []
    p128_matrix, p128_windows, p128_conds = [], [], []
    paired_full, paired_p128 = [], []
    training_records = []

    for task in ("rutile", "zno"):
        for track in ("blind", "calibrated"):
            release = args.data_root / task / track / "v0.1+v0.2"
            pub, priv = release / "public", release / "private"

            # --- 1. FULL VIEW SCORING ---
            f_scope = out / "scores_full" / task / track
            f_scope.mkdir(parents=True, exist_ok=True)
            full_preds = {
                "ConvNeXt1D": args.convnext_root / task / track / "seed0" / "prediction_test",
                "ConvNeXt-MDN8": args.fair_root / "runs" / "mdn" / task / track / "seed0" / "prediction_test",
                "ConvNeXt-NSF": args.nsf_root / task / track / "seed0" / "prediction_test",
                "ConvNeXt-cVAE": args.fair_root / "runs" / "cvae" / task / track / "seed0" / "prediction_test",
            }
            for ctrl_name, adapter, kind in (
                ("PriorMean", "xrdbench.api:PriorMean", "point"),
                ("PriorSampler", "xrdbench.api:PriorSampler", "posterior"),
            ):
                p_dir = f_scope / f"{ctrl_name}_pred"
                if not (p_dir / "manifest.json").exists():
                    run(pub, p_dir, adapter, kind, split="test", seed=0, batch_size=128, view="full")
                full_preds[ctrl_name] = p_dir

            for label, pred_dir in full_preds.items():
                s_dir = f_scope / label
                if not (s_dir / "metrics.json").exists():
                    score(pub, pred_dir, s_dir, priv)
                m, w, c = extract_matrix_and_conditions(s_dir, task, track, "full", label)
                full_matrix.extend(m); full_windows.extend(w); full_conds.extend(c)

            # Record training summaries for all 4 fair starting-line neural fits
            for tag, root_dir in (
                ("ConvNeXt1D", args.convnext_root / task / track / "seed0"),
                ("ConvNeXt-MDN8", args.fair_root / "runs" / "mdn" / task / track / "seed0"),
                ("ConvNeXt-NSF", args.nsf_root / task / track / "seed0"),
                ("ConvNeXt-cVAE", args.fair_root / "runs" / "cvae" / task / track / "seed0"),
            ):
                ts = read_json(root_dir / "training_summary.json")
                mj = read_json(root_dir / "method.json")
                training_records.append({
                    "method": tag,
                    "task": task,
                    "track": track,
                    "parameters": mj["trainable_parameters"],
                    "epochs_completed": ts["epochs_completed"],
                    "best_epoch": ts["best_epoch"],
                    "optimizer_steps": ts["optimizer_steps"],
                    "stop_reason": ts["stop_reason"],
                    "training_wall_seconds": ts["training_wall_seconds"],
                    "hardware": mj["hardware"],
                    "checkpoint_sha256": mj["checkpoint_sha256"],
                })

            # Paired comparisons on FULL view (512 structures)
            for domain in ("v0.1", "v0.2", "v0.1+v0.2"):
                for m_a, m_b in (
                    ("ConvNeXt-cVAE", "ConvNeXt-MDN8"),
                    ("ConvNeXt-cVAE", "ConvNeXt-NSF"),
                    ("ConvNeXt-MDN8", "ConvNeXt-NSF"),
                ):
                    es_cmp = compare([f_scope / m_a], [f_scope / m_b], condition=domain, metric="energy_score")
                    mre_cmp = paired_mre_diff_pct(f_scope / m_a, f_scope / m_b, domain)
                    paired_full.append({
                        "task": task, "track": track, "view": "full", "domain": domain,
                        "method_a": m_a, "method_b": m_b,
                        "mre_diff_pct": mre_cmp["mean"], "mre_ci95": mre_cmp["ci95"],
                        "es_diff": es_cmp["mean"], "es_ci95": es_cmp["ci95"],
                    })
                for m_post in ("ConvNeXt-MDN8", "ConvNeXt-NSF", "ConvNeXt-cVAE"):
                    mre_cmp = paired_mre_diff_pct(f_scope / m_post, f_scope / "ConvNeXt1D", domain)
                    paired_full.append({
                        "task": task, "track": track, "view": "full", "domain": domain,
                        "method_a": m_post, "method_b": "ConvNeXt1D",
                        "mre_diff_pct": mre_cmp["mean"], "mre_ci95": mre_cmp["ci95"],
                        "es_diff": None, "es_ci95": None,
                    })

            # --- 2. PHYSICS128 VIEW SCORING ---
            p_scope = out / "scores_physics128" / task / track
            p_scope.mkdir(parents=True, exist_ok=True)
            map_label = "Physics-MAP" if track == "calibrated" else "Physics-ProfileMAP"
            p128_preds = {
                "Physics-BayesPosterior": args.physics_root / task / track / "bayes_posterior_pred",
                map_label: args.physics_root / task / track / "physics_map_pred",
                "ConvNeXt1D": args.fair_root / "frozen_views" / "convnext" / task / track / "seed0" / "prediction_test_physics128",
                "ConvNeXt-MDN8": args.fair_root / "runs" / "mdn" / task / track / "seed0" / "prediction_test_physics128",
                "ConvNeXt-NSF": args.fair_root / "frozen_views" / "nsf" / task / track / "seed0" / "prediction_test_physics128",
                "ConvNeXt-cVAE": args.fair_root / "runs" / "cvae" / task / track / "seed0" / "prediction_test_physics128",
            }
            for ctrl_name, adapter, kind in (
                ("PriorMean", "xrdbench.api:PriorMean", "point"),
                ("PriorSampler", "xrdbench.api:PriorSampler", "posterior"),
            ):
                p_dir = p_scope / f"{ctrl_name}_pred"
                if not (p_dir / "manifest.json").exists():
                    run(pub, p_dir, adapter, kind, split="test", seed=0, batch_size=128, view="physics128")
                p128_preds[ctrl_name] = p_dir

            for label, pred_dir in p128_preds.items():
                s_dir = p_scope / label
                if not (s_dir / "metrics.json").exists():
                    score(pub, pred_dir, s_dir, priv)
                m, w, c = extract_matrix_and_conditions(s_dir, task, track, "physics128", label)
                p128_matrix.extend(m); p128_windows.extend(w); p128_conds.extend(c)

            # Paired comparisons against Physics-BayesPosterior on PHYSICS128 (128 structures)
            for domain in ("v0.1", "v0.2", "v0.1+v0.2"):
                for neural in ("ConvNeXt-MDN8", "ConvNeXt-NSF", "ConvNeXt-cVAE"):
                    es_cmp = compare([p_scope / neural], [p_scope / "Physics-BayesPosterior"],
                                     condition=domain, metric="energy_score")
                    mre_cmp = paired_mre_diff_pct(p_scope / neural, p_scope / "Physics-BayesPosterior", domain)
                    paired_p128.append({
                        "task": task, "track": track, "view": "physics128", "domain": domain,
                        "method_a": neural, "method_b": "Physics-BayesPosterior",
                        "mre_diff_pct": mre_cmp["mean"], "mre_ci95": mre_cmp["ci95"],
                        "es_diff": es_cmp["mean"], "es_ci95": es_cmp["ci95"],
                    })
                for pt_m in ("ConvNeXt1D", map_label):
                    mre_cmp = paired_mre_diff_pct(p_scope / pt_m, p_scope / "Physics-BayesPosterior", domain)
                    paired_p128.append({
                        "task": task, "track": track, "view": "physics128", "domain": domain,
                        "method_a": pt_m, "method_b": "Physics-BayesPosterior",
                        "mre_diff_pct": mre_cmp["mean"], "mre_ci95": mre_cmp["ci95"],
                        "es_diff": None, "es_ci95": None,
                    })

    save_csv(out / "fair_full_matrix.csv", full_matrix)
    save_csv(out / "fair_full_windows.csv", full_windows)
    save_csv(out / "fair_full_conditions.csv", full_conds)
    save_csv(out / "physics128_matrix.csv", p128_matrix)
    save_csv(out / "physics128_windows.csv", p128_windows)
    save_csv(out / "physics128_conditions.csv", p128_conds)
    write_json(out / "paired_comparisons_full.json", paired_full)
    write_json(out / "paired_comparisons_physics128.json", paired_p128)
    write_json(out / "fair_training_records.json", training_records)
    print(f"All scoring complete: {len(full_matrix)} full rows, {len(p128_matrix)} physics128 rows.", flush=True)


if __name__ == "__main__":
    main()
