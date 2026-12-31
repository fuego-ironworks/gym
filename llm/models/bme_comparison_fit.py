"""Fit the registered document arms independently, retaining each SGD update."""

import torch
from safetensors.torch import load_file, save_file

from bme_cpu_training_smoke import require_fp32_cpu
from lora_differential import (
    attach_lora, exact_tensor_dict_equal, frozen_parameter_hashes, named_hashes_digest,
)
from run_bme_one_proposition import ALPHA, RANK, RATE, fit_step
from run_pythia_14m_lora_inspectability import atomic_json


ATOL, RTOL = 1e-7, 1e-6


def reconstruct(previous, saved):
    """Recompute the plain SGD update from the previous saved state and saved gradients."""
    error = 0.0
    for name in ("a", "b"):
        expected = previous[name] - RATE * saved["grad_" + name]
        if not torch.allclose(saved[name], expected, atol=ATOL, rtol=RTOL):
            raise ValueError(f"SGD reconstruction failed for {name}")
        error = max(error, (expected - saved[name]).abs().max().item())
    return error


def fit(model, seed, batches, output, witness, observe):
    """Caller records untouched measurements and checks input budgets before fitting."""
    if not batches or any(not arm.isalnum() or arm == "untouched" or len(rows) != 12
                          for arm, rows in batches.items()):
        raise ValueError("expected separate training arms with 12 updates each")
    require_fp32_cpu(model)
    target = f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h"
    baseline = witness()
    adapter = attach_lora(model, target, rank=RANK, alpha=ALPHA, seed=seed)
    try:
        adapter.enabled = False
        if witness() != baseline:
            raise ValueError("disabled adapter changed the probe")
        frozen = frozen_parameter_hashes(model)
        initial = adapter.adapter_state_dict()
        path = output / "initial.safetensors"
        save_file(initial, path)
        if not exact_tensor_dict_equal(initial, load_file(path)):
            raise ValueError("initial adapter readback failed")
        steps = {}
        for arm, rows in batches.items():
            adapter.load_adapter_state_dict(initial)
            adapter.enabled = True
            if not exact_tensor_dict_equal(initial, adapter.adapter_state_dict()) or witness() != baseline:
                raise ValueError(f"{arm} zero-update identity failed")
            optimizer = torch.optim.SGD((adapter.a, adapter.b), lr=RATE)
            previous = initial
            steps[arm] = []
            for step, row in enumerate(rows, 1):
                loss, gradients = fit_step(model, adapter, optimizer, row)
                state = {**adapter.adapter_state_dict(), **gradients}
                path = output / f"{arm}-{step:02}.safetensors"
                save_file(state, path)
                saved = load_file(path)
                if not exact_tensor_dict_equal(state, saved):
                    raise ValueError(f"{arm} step {step} readback failed")
                steps[arm].append({
                    "step": step, "record_id": row["id"], "loss": loss,
                    "target_tokens": sum(x != -100 for x in row["labels"][1:]),
                    "tensor_file": path.name, "sgd_max_abs_error": reconstruct(previous, saved),
                })
                previous = saved
                atomic_json(output / "updates.json", steps)
            observe(arm)
            adapter.enabled = False
            if frozen_parameter_hashes(model) != frozen or witness() != baseline:
                raise ValueError(f"{arm} frozen weights or restoration failed")
        return {
            "target": target, "rank": RANK, "alpha": ALPHA, "optimizer": "SGD",
            "learning_rate": RATE, "seed": seed, "frozen_base": named_hashes_digest(frozen),
            "trainable_parameters": sum(p.numel() for p in initial.values()),
            "steps_per_arm": {arm: len(rows) for arm, rows in steps.items()},
            "sgd_atol": ATOL, "sgd_rtol": RTOL, "zero_identity_and_restoration": True,
        }
    finally:
        adapter.enabled = False
