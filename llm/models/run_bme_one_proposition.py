"""Track uptake of one stipulated proposition across bounded Pythia-14M updates."""

import argparse
import csv
from importlib import metadata
import math
import os
from pathlib import Path
import resource
import shutil
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from bme_cpu_assets import acquire_cpu_model, load_cpu_model, verify_cpu_model
from bme_cpu_training_smoke import require_fp32_cpu
from lora_differential import (
    attach_lora, exact_tensor_dict_equal, frozen_parameter_hashes, named_hashes_digest,
)
from run_bme_cpu_qualification import available_ram_bytes
from run_pythia_14m_lora_inspectability import (
    REPO_ROOT, atomic_json, file_sha256, source_receipt, verify_artifact_index,
    write_artifact_index,
)
from run_pythia_bme_advice import CASES, read_cases, render


FIXTURES = CASES / "one-proposition"
MODEL_KEY = "pythia-14m"
REVISION = "0412c27fd5dcade8d1ff02273769acfb0c71421b"
HEADER = "Undergraduate biomedical engineering (BME)\n"
UPDATE_COUNT = 8
RANK = 8
ALPHA = 8
RATE = 0.01
GENERATION_CAP = 48
PRACTICAL_MARGIN = 0.05
TRAIN_BUDGET_TOLERANCE = 0.10
REPLAY_TOLERANCE = 1e-4
ARMS = ("control", "repeat", "varied")
SEEDS = (7, 19)
DIMENSIONS = {"knowledge", "actor", "persistence", "composite", "association", "advice"}


def read_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if tuple(reader.fieldnames or ()) != tuple(fields):
            raise ValueError(f"{path.name} has unexpected column names")
        rows = list(reader)
    if not rows or any(None in row or not all(value and value.strip() for value in row.values())
                       for row in rows):
        raise ValueError(f"{path.name} has incomplete rows")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path.name} has duplicate IDs")
    return rows


def encode_pair(tokenizer, prompt, continuation):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + continuation, add_special_tokens=False)
    suffix_ids = full_ids[len(prompt_ids):]
    if not prompt_ids or not suffix_ids or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(f"unstable tokenizer boundary after {prompt!r}")
    return prompt_ids, suffix_ids


def load_fixtures():
    training = read_rows(FIXTURES / "train.tsv", ("id", "claim", "control"))
    probes = read_rows(FIXTURES / "probes.tsv", ("id", "dimension", "prompt", "positive", "foil"))
    panel = FIXTURES / "panel.tsv"
    if (FIXTURES / "panel.sha256").read_text().split() != [file_sha256(panel), panel.name]:
        raise ValueError("the frozen panel seal does not match")
    if len(training) != 4 or {row["dimension"] for row in probes} != DIMENSIONS:
        raise ValueError("pilot requires four training pairs and all six probe dimensions")
    train_text = {row[arm].casefold() for row in training for arm in ("claim", "control")}
    if len(train_text) != 8:
        raise ValueError("training records must be distinct")
    for row in probes:
        positive, foil = row["positive"], row["foil"]
        if (positive == foil or not positive.startswith(" ") or not foil.startswith(" ")
                or any(text in (row["prompt"] + candidate).casefold()
                       for text in train_text for candidate in (positive, foil))):
            raise ValueError(f"invalid or training-exposed probe {row['id']}")
    return training, probes


def schedule(tokenizer, training, seed):
    order = list(range(len(training)))
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(order), generator=generator).tolist() * 2
    schedule = {}
    for arm in ARMS:
        rows = schedule[arm] = []
        for index in order:
            source = training[0] if arm == "repeat" else training[index]
            text = source["control" if arm == "control" else "claim"]
            prompt, suffix = encode_pair(tokenizer, HEADER, text)
            rows.append({"id": source["id"], "input_ids": prompt + suffix,
                         "labels": [-100] * len(prompt) + suffix, "target_tokens": len(suffix)})
    return schedule


@torch.inference_mode()
def score(model, prompt_ids, suffix_ids):
    ids = torch.tensor([prompt_ids + suffix_ids], dtype=torch.long)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt_ids) - 1:-1]
    selected = logits.log_softmax(-1).gather(-1, ids[0, len(prompt_ids):, None]).flatten()
    if not torch.isfinite(selected).all().item():
        raise ValueError("nonfinite candidate score")
    return {"per_token": selected.tolist(), "mean": selected.mean().item(),
            "total": selected.sum().item()}


@torch.inference_mode()
def generate(model, tokenizer, prompt_ids):
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    eos = tokenizer.eos_token_id
    tokens = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
        max_new_tokens=GENERATION_CAP, eos_token_id=eos, pad_token_id=eos,
    )[0, len(prompt_ids):].tolist()
    return {
        "ids": tokens, "stop": "eos" if tokens and tokens[-1] == eos else "cap",
        "text": tokenizer.decode(tokens, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False),
    }


def snapshot(model, tokenizer, plan):
    scores = {}
    for key, candidates in plan["probes"].items():
        scores[key] = {name: score(model, *ids) for name, ids in candidates.items()}
    train = {key: score(model, *ids) for key, ids in plan["training_strings"].items()}
    return {"probes": scores, "training_strings": train,
            "generation": generate(model, tokenizer, plan["student_prompt_ids"])}


def compare_probes(trajectory):
    def margin(snapshot, key):
        pair = snapshot["probes"][key]
        return pair["positive"]["mean"] - pair["foil"]["mean"]

    control = trajectory["control"]
    comparisons = {}
    for arm in ("repeat", "varied"):
        baseline = trajectory[arm][0]
        comparisons[arm] = [
            {key: ((margin(current, key) - margin(baseline, key))
                   - (margin(control_step, key) - margin(control[0], key)))
             for key in current["probes"]}
            for current, control_step in zip(trajectory[arm], control, strict=True)
        ]
    return comparisons


def fit_step(model, adapter, optimizer, row):
    ids = torch.tensor([row["input_ids"]], dtype=torch.long)
    labels = torch.tensor([row["labels"]], dtype=torch.long)
    optimizer.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    if not math.isfinite(loss.item()):
        raise ValueError("nonfinite training loss")
    loss.backward()
    parameters = {"a": adapter.a, "b": adapter.b}
    grads = {}
    for name, parameter in parameters.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise ValueError(f"missing or nonfinite {name} gradient")
        grads["grad_" + name] = parameter.grad.detach().clone()
    before = adapter.adapter_state_dict()
    optimizer.step()
    current = adapter.adapter_state_dict()
    if (exact_tensor_dict_equal(before, current)
            or not all(torch.isfinite(value).all().item() for value in current.values())):
        raise ValueError("optimizer did not produce a finite change")
    return loss.item(), grads


def run_fit(model, tokenizer, plan, output):
    target = f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h"
    adapter = attach_lora(model, target, rank=RANK, alpha=ALPHA, seed=plan["seed"])
    initial = adapter.adapter_state_dict()
    frozen_before = frozen_parameter_hashes(model)
    adapter.enabled = False
    baseline = snapshot(model, tokenizer, plan)
    adapter.enabled = True
    if snapshot(model, tokenizer, plan) != baseline:
        raise ValueError("zero-update adapter changed the base output")
    save_file(initial, output / "initial.safetensors")
    trajectory = {arm: [baseline] for arm in ARMS}
    for arm in ARMS:
        adapter.load_adapter_state_dict(initial)
        optimizer = torch.optim.SGD((adapter.a, adapter.b), lr=RATE)
        for step, row in enumerate(plan["batches"][arm], start=1):
            loss, grads = fit_step(model, adapter, optimizer, row)
            state_path = output / f"{arm}-{step:02}.safetensors"
            save_file({**adapter.adapter_state_dict(), **grads}, state_path)
            loaded = load_file(state_path)
            if not exact_tensor_dict_equal({name: loaded[name] for name in initial},
                                           adapter.adapter_state_dict()):
                raise ValueError(f"{arm} {step} adapter serialization mismatch")
            trajectory[arm].append({
                **snapshot(model, tokenizer, plan), "loss": loss, "record_id": row["id"],
                "tensor_file": state_path.name,
            })
            atomic_json(output / "trajectory.json", trajectory)
    frozen_after = frozen_parameter_hashes(model)
    if frozen_after != frozen_before:
        raise ValueError("frozen base parameters changed")
    adapter.enabled = False
    if snapshot(model, tokenizer, plan) != baseline:
        raise ValueError("disabling the trained adapter did not restore the base")
    comparisons = compare_probes(trajectory)
    return {"target": target, "frozen_base": named_hashes_digest(frozen_after),
            "steps_per_arm": {arm: len(rows) - 1 for arm, rows in trajectory.items()},
            "mean_logp_difference_in_differences": comparisons}


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir
    start = time.perf_counter()
    try:
        training, probes = load_fixtures()
        model_spec = load_cpu_model(CASES / "cpu-models.json", MODEL_KEY)
        if model_spec.revision != REVISION or model_spec.prompt_mode != "base":
            raise ValueError("model manifest no longer matches the registered 14M base")
        source = source_receipt()
        receipt = {
            "source": source, "seed": args.seed, "model": model_spec.repo_id,
            "revision": model_spec.revision, "rank": RANK, "alpha": ALPHA,
            "optimizer": "SGD", "learning_rate": RATE, "threads": torch.get_num_threads(),
            "planned_updates_per_arm": UPDATE_COUNT, "generation_cap": GENERATION_CAP,
            "practical_margin": PRACTICAL_MARGIN, "replay_tolerance": REPLAY_TOLERANCE,
            "probe_dimensions": {row["id"]: row["dimension"] for row in probes},
            "inputs": {path.name: file_sha256(path) for path in sorted(FIXTURES.iterdir())
                       if path.is_file()},
            "versions": {name: metadata.version(name) for name in
                         ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub")},
            "run_url": (
                f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/"
                f"{os.environ['GITHUB_RUN_ID']}" if "GITHUB_RUN_ID" in os.environ else None
            ),
        }
        atomic_json(output / "recipe.json", receipt)
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        if min(available_ram_bytes(), shutil.disk_usage(args.cache_dir).free) < 2 * 1024**3:
            raise RuntimeError("pilot requires at least 2 GiB of free RAM and cache disk")
        model_dir = args.model_dir or acquire_cpu_model(model_spec, cache_dir=args.cache_dir)
        receipt["model_assets"] = verify_cpu_model(model_spec, model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                                  trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float32, use_safetensors=True, local_files_only=True,
            trust_remote_code=False,
        ).eval()
        require_fp32_cpu(model)
        batches = schedule(tokenizer, training, args.seed)
        if not all(len(rows) == UPDATE_COUNT for rows in batches.values()):
            raise ValueError("wrong number of scheduled updates")
        question = next(row["question"] for row in read_cases("prompts.jsonl")
                        if row["id"] == "bme-high-school")
        student_prompt = render(question, "", "qa")
        plan = {
            "seed": args.seed, "batches": batches, "student_prompt": student_prompt,
            "student_prompt_ids": tokenizer.encode(student_prompt, add_special_tokens=False),
            "probes": {row["id"]: {key: encode_pair(tokenizer, row["prompt"], row[key])
                                    for key in ("positive", "foil")} for row in probes},
            "training_strings": {row["id"]: encode_pair(tokenizer, HEADER, row["claim"])
                                 for row in training},
        }
        totals = {arm: sum(row["target_tokens"] for row in rows) for arm, rows in batches.items()}
        receipt["target_token_counts"] = totals
        receipt["within_target_token_tolerance"] = max(totals.values()) / min(totals.values()) - 1 <= (
            TRAIN_BUDGET_TOLERANCE
        )
        receipt["inputs"]["prompts.jsonl"] = file_sha256(CASES / "prompts.jsonl")
        atomic_json(output / "recipe.json", receipt)
        atomic_json(output / "token-plan.json", plan)
        results = run_fit(model, tokenizer, plan, output)
        atomic_json(output / "summary.json", {
            **results, "status": "measured", "elapsed_seconds": round(time.perf_counter() - start, 3),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        write_artifact_index(output)
        verify_artifact_index(output)
        atomic_json(output / "COMPLETE.json", {"status": "measured", "seed": args.seed})
    except Exception as error:
        atomic_json(output / "FAILED.json", {"status": "failed", "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
