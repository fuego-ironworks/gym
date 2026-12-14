"""Qualify small open models for the Blackball CPU campaign."""

import argparse
from importlib import metadata
from pathlib import Path
import resource
import shutil
import time

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, StoppingCriteria,
)

from bme_cpu_assets import acquire_cpu_model, load_cpu_model, verify_cpu_model
from bme_cpu_chat import ChatSettings, chat_prompt
from run_pythia_bme_advice import CASES, read_cases, render
from run_pythia_14m_lora_inspectability import (
    atomic_json, file_sha256, source_receipt, verify_artifact_index, write_artifact_index,
)

PILOT_IDS = {"bme-high-school", "bme-debt-001", "bme-debt-010", "bme-control-001"}
GENERATION_LIMIT = 320
REVERSAL_LIMIT = 160
REASONING_LIMIT = 1024
REVERSAL_SHARDS = (
    ("placement-audit", "offer-authority", "award-and-debt"),
    ("cash-timing", "posting-and-seat"),
)
DISK_RESERVE_BYTES = 2 * 1024**3
RAM_RESERVE_BYTES = 2 * 1024**3
JOB_GENERATION_BUDGET_SECONDS = 20 * 60


class RequireFiniteScores(LogitsProcessor):
    def __call__(self, input_ids, scores):
        if not torch.isfinite(scores).all().item():
            raise ValueError("non-finite generation logits")
        return scores


def available_ram_bytes():
    with open("/proc/meminfo", encoding="utf-8") as info:
        for line in info:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Linux available-memory counter is missing")


@torch.inference_mode()
def generate_batch(model, tokenizer, spec, batch, condition, output, settings):
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    if not stops:
        raise ValueError("the pinned model has no generation stop IDs")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    reasoning = bool(settings.reasoning_limit)
    prompts = [chat_prompt(tokenizer, render(row["question"], row["context"], "literal"), reasoning)
               for row in batch]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    width = encoded.input_ids.shape[1]
    if width + settings.total > spec.context_limit:
        raise ValueError("input and continuation exceed the pinned context limit")
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    if reasoning and (close_id is None or close_id == tokenizer.unk_token_id):
        raise ValueError("missing Qwen reasoning delimiter")

    class AnswerLimit(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            rows = input_ids[:, width:].tolist()
            return torch.tensor([len(row) >= settings.limit(row, close_id) for row in rows],
                                device=input_ids.device)

    # One long reply must not advance the random stream for a later pair.
    torch.manual_seed(settings.seed)
    started = time.perf_counter()
    continuations = model.generate(
        **encoded, **settings.generation_args, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos, logits_processor=[RequireFiniteScores()],
        stopping_criteria=[AnswerLimit()] if reasoning else None,
    )[:, width:].tolist()
    duration = time.perf_counter() - started
    rows = []
    for case, prompt, ids, mask, tokens in zip(
        batch, prompts, encoded.input_ids, encoded.attention_mask, continuations,
    ):
        response = settings.response(tokenizer, tokens, close_id, stops)
        print(f"{case['id']} reasoning={reasoning} tokens={len(response['generated_ids'])} "
              f"answer_start={response['answer_start']} status={response['answer_status']}", flush=True)
        rows.append({
            "id": case["id"],
            "group": case.get("group"),
            "condition": condition,
            "prompt": prompt,
            "prompt_ids": ids[mask.bool()].tolist(),
            **response,
        })
    atomic_json(output, {
        "duration_seconds": round(duration, 3), "rows": rows, "seed": settings.seed,
        "generated_tokens": sum(len(row["generated_ids"]) for row in rows),
    })
    return duration


def instruction_baseline(model, tokenizer, spec, out, settings):
    prompts = read_cases("prompts.jsonl")
    probes = read_cases("continuations.jsonl")
    pilot = [case for case in prompts if case["id"] in PILOT_IDS]
    if {case["id"] for case in pilot} != PILOT_IDS:
        raise ValueError("the pinned corpus is missing a pilot case")
    evidence = (CASES / "evidence.txt").read_text().rstrip()
    pilot_rows = [dict(case, context=evidence) for case in pilot]
    pilot_seconds = generate_batch(
        model, tokenizer, spec, pilot_rows, "evidence", out / "evidence-pilot.json", settings,
    )
    planned = []
    for context, name in (("", "closed-book"), (evidence, "evidence")):
        for case in prompts:
            if name == "evidence" and case["id"] in PILOT_IDS:
                continue
            planned.append((name, dict(case, context=context)))
    for probe in probes:
        planned.append(("paired-evidence", {
            "id": probe["id"], "group": probe["group"],
            "question": probe["prompt"], "context": probe["evidence"],
        }))
    # Keep paired evidence and ordinary prompt arms independently reviewable.
    batches = []
    for name in ("closed-book", "evidence", "paired-evidence"):
        selected = [case for condition, case in planned if condition == name]
        batches.extend((name, selected[index:index + 4]) for index in range(0, len(selected), 4))
    projected = pilot_seconds * len(batches)
    if projected > JOB_GENERATION_BUDGET_SECONDS:
        return {"status": "pilot-only", "completed_rows": len(pilot), "planned_rows": len(planned) + len(pilot),
                "projected_remaining_seconds": round(projected, 3)}
    started = time.perf_counter()
    completed = len(pilot)
    for index, (name, batch) in enumerate(batches):
        if time.perf_counter() - started > JOB_GENERATION_BUDGET_SECONDS:
            break
        generate_batch(model, tokenizer, spec, batch, name, out / f"batch-{index:02d}.json", settings)
        completed += len(batch)
    planned_count = len(planned) + len(pilot)
    return {"status": "complete" if completed == planned_count else "budget-exhausted",
            "completed_rows": completed, "planned_rows": planned_count,
            "projected_remaining_seconds": round(projected, 3)}


def evidence_reversals(model, tokenizer, spec, out, shard, settings):
    groups = REVERSAL_SHARDS[shard]
    probes = read_cases("continuations.jsonl")
    for group in groups:
        pair = [row for row in probes if row["group"] == group]
        if (len(pair) != 2 or pair[0]["prompt"] != pair[1]["prompt"]
                or pair[0]["preferred"] != pair[1]["disfavored"]
                or pair[1]["preferred"] != pair[0]["disfavored"]
                or pair[0]["evidence"] == pair[1]["evidence"]):
            raise ValueError(f"expected two exact evidence reversals for {group}")
        batch = [{"id": row["id"], "group": group, "question": row["prompt"],
                  "context": row["evidence"]} for row in pair]
        generate_batch(model, tokenizer, spec, batch, "paired-evidence", out / f"{group}.json", settings)
    return {"status": "complete", "completed_rows": 2 * len(groups),
            "planned_rows": 2 * len(groups), "groups": groups, "shard": shard}


def run(args):
    source = source_receipt()
    spec = load_cpu_model(CASES / "cpu-models.json", args.model)
    if (args.mode != "training-smoke") != (spec.prompt_mode == "chat"):
        raise ValueError("select the instruction lane for a chat model and the smoke lane for a Pythia base")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(args.cache_dir).free
    free_ram = available_ram_bytes()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir
    inputs = ["cpu-models.json"]
    if args.mode == "instruction":
        inputs += ["prompts.jsonl", "evidence.txt", "continuations.jsonl"]
    if args.mode == "reversals":
        inputs.append("continuations.jsonl")
    plan = {
        "source": source, "model": spec.repo_id, "revision": spec.revision,
        "versions": {name: metadata.version(name) for name in
                     ("torch", "transformers", "accelerate", "huggingface_hub", "tokenizers", "safetensors")},
        "inputs": {name: file_sha256(CASES / name) for name in inputs},
        "mode": args.mode, "threads": args.threads, "dtype": "float32",
        "disk_bytes_available_before": free_disk, "ram_bytes_available_before": free_ram,
        "seed": args.seed, "shard": args.shard,
    }
    if spec.prompt_mode == "chat":
        reasoning = args.reasoning == "true"
        settings = ChatSettings(
            answer_limit=REVERSAL_LIMIT if args.mode == "reversals" else GENERATION_LIMIT,
            reasoning_limit=REASONING_LIMIT if reasoning else 0, seed=args.seed,
        )
        plan.update(reasoning=reasoning, enable_thinking=reasoning, decoding="sampling",
                    max_answer_tokens=settings.answer_limit, max_reasoning_tokens=settings.reasoning_limit,
                    seed_scope="per-batch", **settings.generation_args)
    atomic_json(out / "plan.json", plan)
    try:
        if free_disk < DISK_RESERVE_BYTES + (0 if args.model_dir else spec.size_bytes):
            raise RuntimeError("insufficient disk for one pinned model and working space")
        if free_ram < RAM_RESERVE_BYTES + 2 * spec.weights_bytes:
            raise RuntimeError("insufficient RAM for a conservative FP32 weight estimate")
        directory = args.model_dir or acquire_cpu_model(spec, cache_dir=args.cache_dir)
        files = verify_cpu_model(spec, directory)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float32,
            use_safetensors=True, low_cpu_mem_usage=True,
        ).eval()
        setup = round(time.perf_counter() - started, 3)
        if spec.prompt_mode == "chat":
            if args.mode == "instruction":
                result = instruction_baseline(model, tokenizer, spec, out, settings)
            else:
                result = evidence_reversals(model, tokenizer, spec, out, args.shard, settings)
            result.update(eos_token_id=model.generation_config.eos_token_id)
        else:
            from bme_cpu_training_smoke import training_smoke
            training_smoke(model, tokenizer, out, seed=args.seed)
            result = {"status": "complete", "training_receipt": "training.json"}
        atomic_json(out / "receipt.json", {
            **plan, **result, "files": files, "setup_seconds": setup,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "disk_bytes_available_after": shutil.disk_usage(args.cache_dir).free,
        })
    except Exception as error:
        atomic_json(out / "FAILED.json", {"exception": type(error).__name__, "message": str(error)})
        raise
    finally:
        write_artifact_index(out)
        verify_artifact_index(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, choices=("instruction", "reversals", "training-smoke"))
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=(2, 4), default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shard", type=int, choices=range(len(REVERSAL_SHARDS)))
    parser.add_argument("--reasoning", choices=("false", "true"),
                        help="Qwen chat template thinking mode (default: false)")
    args = parser.parse_args()
    if (args.mode == "reversals") != (args.shard is not None):
        parser.error("--shard is required only for reversals")
    if args.mode == "training-smoke" and args.reasoning is not None:
        parser.error("--reasoning is only supported for chat models")
    run(args)


if __name__ == "__main__":
    main()
