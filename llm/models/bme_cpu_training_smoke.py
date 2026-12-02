"""Exercise the same synthetic adapter workload at each Pythia size."""

import math
from pathlib import Path
import resource
import shutil
import time

from safetensors.torch import load_file, save_file
import torch

from lora_differential import (
    attach_lora,
    exact_tensor_dict_equal,
    frozen_parameter_hashes,
    named_hashes_digest,
    replace_module,
    tensor_digest,
)
from run_pythia_14m_lora_inspectability import atomic_json, file_sha256


RANK = 8
ALPHA = 16
LEARNING_RATE = 1e-4
LENGTHS = (64, 128, 64, 128)
GENERATION_LENGTH = 32
SYNTHETIC_TEXT = (
    " A lab notebook records the measurement before reporting a result."
    " A second person repeats the measurement and records the uncertainty."
)


def require_fp32_cpu(module):
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in module.parameters()):
        raise ValueError("training smoke requires all parameters on CPU in float32")


def prepare_samples(tokenizer):
    tokens = tokenizer.encode(SYNTHETIC_TEXT, add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if not tokens or eos is None or eos in tokens:
        raise ValueError("the synthetic text must tokenize without EOS")
    samples = {}
    for length in sorted(set(LENGTHS)):
        repeats = math.ceil((length - 1) / len(tokens))
        ids = torch.tensor([(tokens * repeats)[:length - 1] + [eos]], dtype=torch.long)
        labels = ids.clone()
        labels[:, :length // 2] = -100
        samples[length] = (ids, labels)
    return samples


@torch.inference_mode()
def probe_logits(model, ids):
    logits = model(input_ids=ids, use_cache=False).logits
    if not torch.isfinite(logits).all().item():
        raise ValueError("nonfinite probe logits")
    return logits


@torch.inference_mode()
def run_generation(model, tokenizer, input_ids):
    start = time.perf_counter()
    generated = model.generate(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
        min_new_tokens=GENERATION_LENGTH, max_new_tokens=GENERATION_LENGTH,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True, output_logits=True,
    )
    elapsed = time.perf_counter() - start
    continuation = generated.sequences[0, input_ids.shape[1]:].tolist()
    if len(continuation) != GENERATION_LENGTH or len(generated.logits) != GENERATION_LENGTH:
        raise ValueError("generation did not complete the 32-token resource workload")
    if not all(logits.isfinite().all().item() for logits in generated.logits):
        raise ValueError("nonfinite raw generation logits")
    return {
        "prompt_ids": input_ids[0].tolist(),
        "generated_ids": continuation,
        "text": tokenizer.decode(continuation, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False),
        "seconds": round(elapsed, 6),
        "tokens_per_second": round(len(continuation) / elapsed, 3),
        "finite_logits": True,
    }


def training_smoke(model, tokenizer, output_dir, seed=7):
    """Run four deterministic resource updates and retain mechanics evidence."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / "training.json"
    inputs_path = output_dir / "smoke-inputs.json"
    adapter_path = output_dir / "adapter.safetensors"
    if any(path.exists() or path.is_symlink() for path in (receipt_path, adapter_path, inputs_path)):
        raise FileExistsError("training smoke output files already exist")

    started = time.perf_counter()
    target = f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h"
    original_module = model.get_submodule(target)
    model_parameters = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    training_modes = [(module, module.training) for module in model.modules()]
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    receipt = {
        "status": "running",
        "target": target,
        "rank": RANK,
        "alpha": ALPHA,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "planned_updates": len(LENGTHS),
        "seed": seed,
        "precision": "float32",
        "device": "cpu",
        "batch_size": 1,
        "threads": torch.get_num_threads(),
        "free_disk_before_bytes": shutil.disk_usage(output_dir).free,
        "checks": {name: "UNKNOWN" for name in (
            "fp32_cpu", "reject_fp16", "zero_update_noop", "optimizer_updates",
            "base_unchanged", "adapter_changes_logits", "adapter_off_matches_base",
            "adapter_reload", "generation",
        )},
        "updates": [],
    }
    checks = receipt["checks"]

    def require(check, predicate):
        checks[check] = "PASS" if predicate else "FAIL"
        if not predicate:
            raise RuntimeError(f"training smoke failed {check}")

    def publish():
        receipt.update(
            elapsed_seconds=round(time.perf_counter() - started, 6),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            free_disk_after_bytes=shutil.disk_usage(output_dir).free,
        )
        atomic_json(receipt_path, receipt)

    publish()
    try:
        receipt["stage"] = "precision"
        try:
            require_fp32_cpu(model)
        except ValueError:
            checks["fp32_cpu"] = "FAIL"
            raise
        checks["fp32_cpu"] = "PASS"
        rejected_fp16 = False
        with torch.random.fork_rng(devices=[]):
            wrong_dtype = torch.nn.Linear(1, 1, dtype=torch.float16)
        try:
            require_fp32_cpu(wrong_dtype)
        except ValueError:
            rejected_fp16 = True
        require("reject_fp16", rejected_fp16)

        receipt["stage"] = "zero-update"
        torch.use_deterministic_algorithms(True)
        model.eval()
        samples = prepare_samples(tokenizer)
        atomic_json(inputs_path, {
            "text_unit": SYNTHETIC_TEXT,
            "schedule": list(LENGTHS),
            "examples": {str(length): {
                "ids": ids[0].tolist(), "labels": labels[0].tolist(),
            } for length, (ids, labels) in samples.items()},
        })
        receipt["sample_sha256"] = file_sha256(inputs_path)
        probe_ids = samples[64][0][:, :-1]
        baseline = probe_logits(model, probe_ids)
        adapter = attach_lora(model, target, rank=RANK, alpha=ALPHA, seed=seed)
        frozen_before = frozen_parameter_hashes(model)
        receipt["frozen_base_before"] = named_hashes_digest(frozen_before)
        require("zero_update_noop", torch.equal(baseline, probe_logits(model, probe_ids)))
        trainable = (adapter.a, adapter.b)
        receipt["trainable_parameters"] = sum(p.numel() for p in trainable)
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)

        receipt["stage"] = "optimizer"
        for length in LENGTHS:
            step_start = time.perf_counter()
            ids, labels = samples[length]
            before = adapter.adapter_state_dict()
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids=ids, labels=labels, use_cache=False)
            loss = output.loss.item()
            if not math.isfinite(loss) or not output.logits.isfinite().all().item():
                require("optimizer_updates", False)
            output.loss.backward()
            gradients = {name: parameter.grad for name, parameter in
                         (("a", adapter.a), ("b", adapter.b))}
            if not all(g is not None and g.isfinite().all().item() for g in gradients.values()):
                require("optimizer_updates", False)
            optimizer.step()
            after = adapter.adapter_state_dict()
            delta_l2 = {name: (after[name] - before[name]).norm().item() for name in after}
            if not all(tensor.isfinite().all().item() for tensor in after.values()):
                require("optimizer_updates", False)
            seconds = time.perf_counter() - step_start
            receipt["updates"].append({
                "step": len(receipt["updates"]) + 1,
                "input_tokens": length,
                "target_tokens": length // 2,
                "loss": loss,
                "finite_logits": True,
                "finite_gradients": True,
                "gradient_l2": {name: gradient.norm().item()
                                for name, gradient in gradients.items()},
                "parameter_delta_l2": delta_l2,
                "parameter_sha256": {name: tensor_digest(tensor) for name, tensor in after.items()},
                "seconds": round(seconds, 6),
                "input_tokens_per_second": round(length / seconds, 3),
            })
            if not any(delta > 0 for delta in delta_l2.values()):
                require("optimizer_updates", False)
            publish()
        require("optimizer_updates", len(receipt["updates"]) == len(LENGTHS))
        optimizer.zero_grad(set_to_none=True)
        del output

        receipt["stage"] = "reload"
        frozen_after = frozen_parameter_hashes(model)
        receipt["frozen_base_after"] = named_hashes_digest(frozen_after)
        require("base_unchanged", frozen_before == frozen_after)
        fitted_logits = probe_logits(model, probe_ids)
        receipt["last_probe_max_logit_delta"] = (fitted_logits - baseline).abs().max().item()
        require("adapter_changes_logits", bool(torch.count_nonzero(adapter.b).item())
                and receipt["last_probe_max_logit_delta"] > 0.0)
        adapter.enabled = False
        require("adapter_off_matches_base", torch.equal(baseline, probe_logits(model, probe_ids)))
        saved = adapter.adapter_state_dict()
        save_file(saved, adapter_path)
        receipt["adapter_asset"] = {"sha256": file_sha256(adapter_path),
                                    "size_bytes": adapter_path.stat().st_size}
        replace_module(model, target, original_module)
        reloaded = attach_lora(model, target, rank=RANK, alpha=ALPHA, seed=seed)
        reloaded.load_adapter_state_dict(load_file(adapter_path))
        require("adapter_reload", exact_tensor_dict_equal(saved, reloaded.adapter_state_dict())
                and torch.equal(fitted_logits, probe_logits(model, probe_ids)))

        receipt["stage"] = "generation"
        receipt["generation"] = run_generation(model, tokenizer, probe_ids)
        require("generation", True)
        receipt["stage"] = "complete"
        receipt["status"] = "pass"
    except Exception as error:
        receipt["status"] = "fail"
        receipt["error"] = f"{type(error).__name__}: {error}"
        if receipt["stage"] == "generation":
            checks["generation"] = "FAIL"
        raise
    finally:
        replace_module(model, target, original_module)
        for parameter, requires_grad in model_parameters:
            parameter.requires_grad_(requires_grad)
        for module, training in training_modes:
            module.training = training
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
        publish()
    return receipt
