"""Run the which-shift case on a local, pinned Qwen3-0.6B snapshot."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import itertools
from pathlib import Path
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from which_shift import CASE, checked_responses, follow_ups, initial_questions, scores, write_rows

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BATCH = 8
THREADS = 4
EOS = [151645, 151643]
PAD = 151643


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_snapshot(directory):
    expected = {}
    for line in (CASE / "qwen3-0.6b.sha256").read_text().splitlines():
        checksum, filename = line.split()
        expected[filename] = checksum
    allowed = {".gitattributes", ".cache", "LICENSE", "README.md"}
    unexpected = {entry.name for entry in directory.iterdir()} - expected.keys() - allowed
    if unexpected:
        raise ValueError(f"unexpected snapshot entries {unexpected}")
    for filename, checksum in expected.items():
        if digest(directory / filename) != checksum:
            raise ValueError(f"snapshot mismatch for {filename}")


def record_settings(destination):
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in
                    Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    metadata = dict(model="Qwen/Qwen3-0.6B", revision=REVISION, cpu=cpu,
                    platform=platform.platform(), python=platform.python_version(),
                    torch=torch.__version__, transformers=transformers.__version__,
                    device="cpu", dtype="float32", attention="sdpa", threads=THREADS,
                    interop=1, batch=BATCH, decoding="greedy", thinking="off",
                    eos=" ".join(map(str, EOS)), pad=PAD, padding="left")
    for path in [Path(__file__), Path(__file__).with_name("which_shift.py"),
                 CASE / "qwen3-0.6b.sha256", *sorted(CASE.glob("*.tsv"))]:
        metadata[path.name] = digest(path)
    with (destination / "settings.tsv").open("x", encoding="utf-8", newline="") as stream:
        write_rows(stream, [metadata])


def generate_batch(tokenizer, model, batch, limit):
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": item.prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for item in batch]
    if any(not p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") for p in prompts):
        raise ValueError("unexpected chat template")
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    config = GenerationConfig(max_new_tokens=limit, do_sample=False, pad_token_id=PAD,
                              eos_token_id=EOS, use_cache=True)
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config, use_model_defaults=False,
                                do_sample=False)
    for item, text, tokens in zip(batch, prompts, output[:, inputs.input_ids.shape[1]:].tolist(),
                                  strict=True):
        end = next((i for i, token in enumerate(tokens) if token in EOS), None)
        ids = tokens if end is None else tokens[:end + 1]
        yield {**asdict(item), "rendered": text, "limit": limit,
               "ids": " ".join(map(str, ids)), "stop": "length" if end is None else "eos",
               "answer": tokenizer.decode(tokens[:end], clean_up_tokenization_spaces=False)}


def capture(directory, destination):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True,
            dtype=torch.float32, attn_implementation="sdpa", use_safetensors=True).eval()
    destination.mkdir(parents=True, exist_ok=False)
    record_settings(destination)
    initial = initial_questions()
    records = {}
    writer = None
    started = time.monotonic()
    with (destination / "answers.tsv").open("x", encoding="utf-8", newline="") as stream:
        for questions, limit in (([q for q in initial if q.order != "-"], 8),
                                 ([q for q in initial if q.order == "-"], 160),
                                 (follow_ups(records), 160)):
            for batch in itertools.batched(questions, BATCH):
                for item, record in zip(batch, generate_batch(tokenizer, model, batch, limit),
                                        strict=True):
                    if writer is None:
                        writer = csv.DictWriter(stream, record, delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(record)
                    records[item.key] = record
                stream.flush()
                print(f"{len(records)} responses in {time.monotonic() - started:.1f}s", flush=True)
    with (destination / "scores.tsv").open("x", encoding="utf-8", newline="") as stream:
        write_rows(stream, scores(checked_responses(records.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    verify_snapshot(args.snapshot)
    capture(args.snapshot, args.destination)


if __name__ == "__main__":
    main()
