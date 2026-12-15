"""Frozen fair starting-line cVAE training on shared ConvNeXt1D encoder (lambda_phys=0)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .api import make_context
from .convnext import ModelConfig, set_device, synchronize
from .cvae import CVAEConfig, ConditionalCVAE
from .io import file_hash, manifest, write_json
from .train_convnext import load_split, source_hash
from .train_nsf import sample_energy


@torch.inference_mode()
def validate(model: ConditionalCVAE, loader: DataLoader, device: torch.device, iwae_samples: int = 64):
    model.eval()
    total, iwae_nll, elbo_nll, kl_sum, energy, mae = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    d_lat = model.cvae.config.latent_dim
    for spectrum, metadata, target, base in loader:
        spectrum, metadata, target, base = (x.to(device) for x in (spectrum, metadata, target, base))
        context = model.encoder(spectrum, metadata)
        samples = model.cvae.sample_from_base(base, context)
        terms = model.cvae.elbo_terms(target, context, eps_z=base[:, :4, :d_lat])
        iwae = model.cvae.iwae_nll_unit(target, context, base[:, :iwae_samples, :d_lat])
        if not torch.isfinite(iwae).all().item() or not torch.isfinite(samples).all().item():
            raise FloatingPointError("Non-finite validation cVAE density or samples")
        n = len(target)
        total += n
        iwae_nll += iwae.sum().item()
        elbo_nll += (terms["recon_nll_unit"] + terms["kl"]).sum().item()
        kl_sum += terms["kl"].sum().item()
        energy += sample_energy(samples, target).sum().item()
        ordered = samples.sort(dim=1).values
        middle = samples.shape[1] // 2
        point = (ordered[:, middle - 1] + ordered[:, middle]) / 2
        mae += (point - target).abs().mean(-1).sum().item()
    return {
        "val_iwae64_nll_unit": iwae_nll / total,
        "val_elbo_nll_unit": elbo_nll / total,
        "val_kl": kl_sum / total,
        "val_energy_score": energy / total,
        "val_normalized_mae": mae / total,
    }


def train(public, output, device="npu:0", epochs=100, batch_size=128, learning_rate=3e-4,
          weight_decay=1e-4, seed=0, kl_warmup_epochs=15, patience=8, validate_every=5,
          max_seconds=3500, model_config=None, cvae_config=None, export_test=False):
    if min(epochs, batch_size, patience, validate_every, kl_warmup_epochs) < 1 or max_seconds <= 0:
        raise ValueError("Training limits must be positive")
    public, output = Path(public), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = set_device(device)
    if str(device).startswith("npu"):
        torch.npu.manual_seed_all(seed)
    started = time.perf_counter()
    meta = manifest(public); context = make_context(meta)
    model_config = model_config or ModelConfig(output_dim=len(context.lower))
    cvae_config = cvae_config or CVAEConfig()
    if model_config.input_bins != len(context.two_theta_deg):
        raise ValueError("Spectrum axis does not match model configuration")
    train_data, train_groups = load_split(public, "train")
    validation_data, validation_groups = load_split(public, "val")
    if train_groups & validation_groups:
        raise ValueError("Training/validation structure leakage")
    for data in (train_data, validation_data):
        target = data.tensors[2]
        if not torch.isfinite(target).all() or not ((target >= 0) & (target <= 1)).all():
            raise ValueError("Target outside declared prior")
    rng = np.random.default_rng(37191 + seed)
    validation_base = rng.standard_normal((len(validation_data), 256, cvae_config.latent_dim + 2), dtype=np.float32)
    validation_data = TensorDataset(*validation_data.tensors, torch.from_numpy(validation_base))
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = ConditionalCVAE(model_config, cvae_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    context_dict = {
        "task": context.task, "track": context.track, "parameter_names": list(context.parameter_names),
        "lower": context.lower.tolist(), "upper": context.upper.tolist(),
        "two_theta_deg": context.two_theta_deg.tolist(), "wavelength_angstrom": context.wavelength_angstrom,
    }
    hardware = torch.npu.get_device_name(0) if str(device).startswith("npu") else "CPU"
    method = {
        "method_name": "ConvNeXt-cVAE",
        "implementation": "conditional_prior_bounded_logistic_normal_cvae_shared_convnext_encoder",
        "encoder_source_repository": "https://github.com/AdvancedPhotonSource/OpenAlphaDiffract",
        "encoder_upstream_commit": "ec118b9d899f57e8971a7ad4d4aa23b3f38572e0",
        "code_commit": source_hash(),
        "training_dataset_id": meta["dataset_id"],
        "training_suite": meta["config"].get("suite", "v0.1"),
        "training_seed": seed,
        "unique_train_structures": len(train_groups),
        "train_observations": len(train_data),
        "extra_simulations": 0,
        "external_pretraining": False,
        "postprocessing": "none",
        "lambda_phys": 0.0,
        "point_rule": "sample_marginal_median",
        "hardware": hardware,
        "precision": "float32",
        "hyperparameter_trials": 1,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_selection": "minimum_validation_energy_score_256_fixed_base_samples_at_beta_1",
        "hyperparameters": {
            "model": asdict(model_config), "cvae": asdict(cvae_config),
            "epochs_limit": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
            "weight_decay": weight_decay, "loss": "negative_elbo_in_prior_unit_coordinates",
            "kl_warmup_epochs": kl_warmup_epochs, "beta_final": 1.0, "lambda_phys": 0.0,
            "warmup_epochs": min(3, epochs), "schedule": "cosine",
            "patience_validation_checks": patience, "validate_every_epochs": validate_every,
            "validation_samples": 256, "max_seconds": max_seconds,
        },
        "notes": "Frozen fair starting-line cVAE (lambda_phys=0) sharing exact 4096-bin ConvNeXt1D encoder, features, data budget, and validation ES selection with ConvNeXt1D, ConvNeXt-MDN8, and Conditional-NSF-NPE.",
    }
    write_json(output / "method.json", method)
    write_json(output / "environment.json", {
        "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
        "hardware": hardware,
        "torch_npu": str(__import__("torch_npu").__version__) if str(device).startswith("npu") else None,
    })
    initial = validate(model, validation_loader, device)
    print({"event": "ready", "parameters": method["trainable_parameters"], "train_rows": len(train_data),
           "validation_rows": len(validation_data), **initial}, flush=True)
    best, best_epoch, stale, steps = float("inf"), 0, 0, 0
    history, stop_reason = [], "epoch_limit"
    eligible_start = min(kl_warmup_epochs, epochs)
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        warmup = min(3, epochs)
        multiplier = (epoch / warmup if epoch <= warmup else
                      0.02 + 0.98 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup))) / 2)
        beta = min(1.0, epoch / max(1, kl_warmup_epochs))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * multiplier
        model.train(); loss_sum, recon_sum, kl_sum, seen = 0.0, 0.0, 0.0, 0
        for spectrum, metadata, target in loader:
            optimizer.zero_grad(set_to_none=True)
            terms = model.elbo_terms(target.to(device), spectrum.to(device), metadata.to(device))
            loss = (terms["recon_nll_unit"] + beta * terms["kl"]).mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite cVAE training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            b = len(target)
            loss_sum += loss.item() * b
            recon_sum += terms["recon_nll_unit"].mean().item() * b
            kl_sum += terms["kl"].mean().item() * b
            seen += b; steps += 1
            if time.perf_counter() - started > max_seconds:
                stop_reason = "time_limit"; break
        row = {
            "epoch": epoch, "optimizer_steps": steps, "beta": beta,
            "train_loss_unit": loss_sum / seen, "train_recon_nll_unit": recon_sum / seen,
            "train_kl": kl_sum / seen, "learning_rate": learning_rate * multiplier,
        }
        if (epoch == 1 or epoch == eligible_start or epoch % validate_every == 0
                or epoch == epochs or stop_reason == "time_limit"):
            values = validate(model, validation_loader, device)
            row.update(values)
            if epoch >= eligible_start or not (output / "best.pt").exists():
                if epoch < eligible_start or values["val_energy_score"] < best:
                    if epoch >= eligible_start:
                        best, best_epoch, stale = values["val_energy_score"], epoch, 0
                    else:
                        best_epoch = epoch
                    checkpoint = {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "model_kind": "conditional_bounded_cvae",
                        "model_config": asdict(model_config),
                        "cvae_config": asdict(cvae_config),
                        "dataset_id": meta["dataset_id"],
                        "allowed_evaluation_dataset_ids": [meta["dataset_id"]],
                        "context": context_dict,
                        "parameter_names": list(context.parameter_names),
                        "epoch": epoch,
                        "beta": beta,
                        "validation": values,
                        "training_seed": seed,
                        "code_sha256": method["code_commit"],
                    }
                    torch.save(checkpoint, output / "best.tmp")
                    (output / "best.tmp").replace(output / "best.pt")
                else:
                    stale += 1
        synchronize(device)
        row.update(best_val_energy_score=best if math.isfinite(best) else None,
                   epoch_seconds=time.perf_counter() - epoch_start,
                   elapsed_seconds=time.perf_counter() - started)
        history.append(row); write_json(output / "history.json", history)
        print(row, flush=True)
        if stop_reason == "time_limit":
            break
        if epoch >= max(30, eligible_start + 15) and stale >= patience:
            stop_reason = "validation_patience"; break
    method.update(training_wall_seconds=time.perf_counter() - started, selected_epoch=best_epoch,
                  optimizer_steps=steps, checkpoint_sha256=file_hash(output / "best.pt"))
    write_json(output / "method.json", method)
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    result = {
        "dataset_id": meta["dataset_id"], "task": context.task, "track": context.track,
        "best_epoch": best_epoch, "best_validation": selected["validation"], "initial_validation": initial,
        "epochs_completed": len(history), "optimizer_steps": steps, "stop_reason": stop_reason,
        "training_wall_seconds": method["training_wall_seconds"], "trainable_parameters": method["trainable_parameters"],
        "training_seed": seed, "test_labels_read": False,
    }
    write_json(output / "training_summary.json", result)
    if export_test:
        from .submission import run
        os.environ["XRD_BENCH_DEVICE"] = str(device)
        del optimizer, model, loader, validation_loader, train_data, validation_data, selected
        if str(device).startswith("npu"):
            torch.npu.empty_cache()
        for split in ("val", "test"):
            run(public, output / f"prediction_{split}", "xrdbench.cvae:Adapter", "posterior", split=split,
                checkpoint=output / "best.pt", metadata=method, batch_size=batch_size, view="full")
        run(public, output / "prediction_test_physics128", "xrdbench.cvae:Adapter", "posterior", split="test",
            checkpoint=output / "best.pt", metadata=method, batch_size=batch_size, view="physics128")
    print({"event": "complete", **result}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kl-warmup-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=3500)
    parser.add_argument("--export-test", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
