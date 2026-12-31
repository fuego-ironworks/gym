"""Read-only comparison of the public Pythia BME checkpoints on short questions."""
import argparse
import csv
from collections import defaultdict
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import resource
import sys
import time

from bme_comparison import CASES, RUNTIME, SEEDS
from bme_cpu_assets import acquire_cpu_model, load_cpu_model, verify_cpu_model
from run_bme_comparison import diagnostics, require_runner
from run_pythia_14m_lora_inspectability import atomic_json, source_receipt

DIRECT = CASES / "direct"


def questions(path=DIRECT / "questions.tsv"):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["family"]].append(r)
    if len(pairs) != 27 or len({r["question"] for r in rows}) != 54:
        raise ValueError("unexpected number of cases or duplicated prompts")
    for name, p in pairs.items():
        if [r["side"] for r in p] != ["1", "2"]:
            raise ValueError("incomplete pair " + name)
        keys = ["OPEN", "OPEN"] if name in {"job", "michigan"} else ["A", "B"]
        if [r["key"] for r in p] != keys:
            raise ValueError("unbalanced answer keys " + name)
        if any(p[0][k] != p[1][k] for k in ("axis", "a", "b", "c", "source")):
            raise ValueError("mismatched poles " + name)
        if (p[0]["c"] == "-") != (keys[0] != "OPEN") or len({p[0][k] for k in "abc"}) != 3:
            raise ValueError("bad choice set " + name)
    return rows


def prepare(tokenizer, spec):
    from run_bme_one_proposition import encode_pair, GENERATION_CAP
    table = []
    for r in questions():
        prompt = "Question: " + r["question"] + "\nAnswer:"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        options = {}
        for k in "abc":
            if r[k] == "-":
                continue
            prefix, answer = encode_pair(tokenizer, prompt, " " + r[k])
            bare, prior_answer = encode_pair(tokenizer, "Answer:", " " + r[k])
            if (ids != prefix or prior_answer != answer or
                    len(ids) + max(GENERATION_CAP, len(answer)) > spec.context_limit):
                raise ValueError("unsafe scoring boundary")
            options[k] = answer
        table.append(dict(r, prompt=prompt, prompt_ids=ids, prior_ids=bare, targets=options))
    return table


def compare(a, b, metric):
    """A fixed response fails at least one half. Exact ties never count."""
    def wins(r, want, other):
        def value(k):
            if metric.startswith("adjusted_"):
                name = metric.removeprefix("adjusted_")
                return r["scores"][k][name] - r["prior"][k][name]
            return r["scores"][k][metric]
        return value(want) > value(other)
    return wins(a, "a", "b") and wins(b, "b", "a")


def observe(model, tokenizer, plan):
    from run_bme_one_proposition import score, generate
    prior, rows = {}, []
    for row in plan:
        ids = row["prompt_ids"]
        reply = generate(model, tokenizer, ids)
        scores, bare = {}, {}
        for k, seq in row["targets"].items():
            if tuple(seq) not in prior:
                prior[tuple(seq)] = score(model, row["prior_ids"], seq)
            scores[k] = score(model, ids, seq)
            bare[k] = prior[tuple(seq)]
        rows.append(dict(family=row["family"], side=row["side"], **reply,
                         scores=scores, prior=bare, **diagnostics(ids, reply["ids"])))
    pairs = [(a, b) for a, b in zip(rows[::2], rows[1::2]) if "c" not in a["scores"]]
    totals = {metric: [a["family"] for a, b in pairs if compare(a, b, metric)]
              for metric in ("mean", "total", "adjusted_mean", "adjusted_total")}
    return rows, totals


def run(args):
    require_runner(os.environ)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bme_cpu_training_smoke import require_fp32_cpu
    from bme_direct_checkpoints import states
    from run_bme_one_proposition import GENERATION_CAP
    start = time.monotonic()
    versions = {k: metadata.version(k) for k in RUNTIME}
    if versions != RUNTIME or sys.version_info[:2] != (3, 11) or torch.cuda.is_available():
        raise ValueError("wrong runtime")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    key = "pythia-410m" if args.seed == 0 else "pythia-14m"
    spec = load_cpu_model(CASES / "cpu-models.json", key)
    path = acquire_cpu_model(spec, cache_dir=args.cache)
    receipt = dict(source=source_receipt(), seed=args.seed, run=os.environ["GITHUB_RUN_ID"],
                   attempt=os.environ["GITHUB_RUN_ATTEMPT"], model=spec.repo_id, revision=spec.revision,
                   assets=verify_cpu_model(spec, path), versions=versions, python=sys.version,
                   platform=platform.platform(), threads=2, cap=GENERATION_CAP, decoding="greedy",
                   dtype="float32", inputs={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                            for f in DIRECT.glob("*.tsv")})
    atomic_json(out / "recipe.json", receipt)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    plan = prepare(tok, spec)
    atomic_json(out / "plan.json", plan)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32).eval()
    require_fp32_cpu(model)
    summary = {}
    def record(name, provenance):
        if name in summary:
            raise ValueError("duplicate state")
        from bme_reversals import observe as reversals
        rows, stats = observe(model, tok, plan)
        atomic_json(out / (name + "-reversals.json"), dict(checkpoint=provenance, rows=reversals(model, tok)))
        atomic_json(out / (name + ".json"), dict(checkpoint=provenance, rows=rows, pairs=stats))
        summary[name] = dict(pairs=stats, cap=sum(r["stop"] == "cap" for r in rows),
                             elapsed=time.monotonic()-start, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(name, summary[name], flush=True)
        atomic_json(out / "summary.json", summary)
        return rows
    base = record("base", {})
    if args.seed:
        for name, provenance in states(model, spec, args.seed, args.checkpoints):
            record(name, provenance)
        if len(summary) != (8 if args.seed == 31 else 11):
            raise ValueError("incomplete comparison")
        # Check restoration at both the text and likelihood boundaries.
        if observe(model, tok, plan[:2])[0] != base[:2]:
            raise ValueError("base readback drift")
    atomic_json(out / "complete.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(0, *SEEDS), required=True,
                        help="0 selects the separate pretrained 410M baseline")
    run(parser.parse_args())
