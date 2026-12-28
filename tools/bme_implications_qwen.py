"""Capture a bounded CPU run with Gym's pinned local Qwen adapter."""
import argparse
import csv
import itertools
import platform
import resource
import time
from pathlib import Path

import torch
import transformers

import bme_implications as case
import which_shift_qwen as adapter


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(snapshot, out):
    adapter.verify_snapshot(snapshot)
    torch.set_num_threads(adapter.THREADS)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    tok = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="left")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True).eval()
    out.mkdir(parents=True, exist_ok=False)
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.processor())
    meta = dict(model="Qwen/Qwen3-0.6B", revision=adapter.REVISION, torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                platform=platform.platform(), cpu=cpu, threads=adapter.THREADS, interop=1,
                dtype="bfloat16", attention="sdpa", device="cpu", padding="left",
                batch=adapter.BATCH, thinking="off", decoding="greedy", pad=adapter.PAD,
                eos=" ".join(map(str, adapter.EOS)), load_seconds=round(time.monotonic()-started, 3))
    for path in [Path(__file__), Path(case.__file__), Path(adapter.__file__),
                 adapter.CASE / "qwen3-0.6b.sha256", *sorted(case.CASE.glob("*.tsv"))]:
        if path.name != "key.tsv":
            meta[path.name] = adapter.digest(path)
    write(out / "settings.tsv", [meta])
    data, outputs, batches = case.worlds(), {}, []
    with (out / "answers.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for phase, tasks, cap in [
                ("read", case.initial(data), 12),
                ("decision", case.interventions(data, outputs), 12),
                ("original", case.original(), 96),
                ("advice", case.advice(data), 192)]:
            unique = {}
            for task in tasks:
                unique.setdefault(task.prompt, []).append(task)
            for batch in itertools.batched((group[0] for group in unique.values()), adapter.BATCH):
                wall, cpu_time = time.monotonic(), time.process_time()
                records = list(adapter.generate_batch(tok, model, batch, cap))
                elapsed, seconds = time.monotonic() - wall, time.process_time() - cpu_time
                lengths = [len(tok.encode(r["rendered"], add_special_tokens=False)) for r in records]
                generated = [len(r["ids"].split()) for r in records]
                batches.append(dict(batch=len(batches), phase=phase, prompts=len(batch),
                                    input_tokens=sum(lengths), sampled=sum(generated),
                                    padded_steps=len(batch)*max(generated), seconds=round(elapsed, 4),
                                    cpu_seconds=round(seconds, 4),
                                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                for r in records:
                    r["batch"] = len(batches)-1
                    if writer is None:
                        writer = csv.DictWriter(stream, r, delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(r)
                    for t in unique[r["prompt"]]:
                        outputs[t.key] = r
                stream.flush()
                print(phase, len(batches), len(outputs), round(elapsed, 2), "seconds", flush=True)
    write(out / "batches.tsv", batches)
    write(out / "digests.tsv", [dict(name=n, sha256=adapter.digest(out / n))
                                for n in ("settings.tsv", "answers.tsv", "batches.tsv")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.snapshot, args.out)
