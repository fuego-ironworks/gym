"""Paired native decodes and answer restarts. No model downloads or fitting."""
import argparse
import csv
from hashlib import sha256
import platform
from pathlib import Path
import resource
import time

from bme_cpu_assets import load_cpu_model, verify_cpu_model
from bme_cpu_chat import chat_prompt
from reasoning_cases import cases, BME_SOURCE
from wealth_chat import MANIFEST

MODELS = {"qwen3-0.6b": MANIFEST, "pythia-14m": MANIFEST,
          "smol": MANIFEST.parents[1] / "wealth-bayes/models.json"}
PILOT = ("posting-and-seat", "recall-days", "fact-openings", "debt-comparison",
         "move-balance", "correct-openings", "correct-irrelevant", "wealth-bayes")
SEEDS = (7, 42, 101)
ANSWER = 24
WORK = (32, 160)


def choose(suite):
    rows = cases()
    if suite == "pilot":
        rows = [c for c in rows if c.pair in PILOT]
        if {c.pair for c in rows} != set(PILOT):
            raise ValueError("pilot cases missing")
    return rows


def digest(data):
    return sha256(data).hexdigest()


def ids_hash(ids):
    return digest(" ".join(map(str, ids)).encode())


def write(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t",
                           quoting=csv.QUOTE_ALL, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def trim(tokens, stops):
    for i, token in enumerate(tokens):
        if token in stops:
            return tokens[:i+1]
    return tokens


def split(tokens, close, stops, thinking):
    tokens = trim(tokens, stops)
    if thinking and close not in tokens:
        return tokens, []
    start = tokens.index(close) + 1 if thinking else 0
    return tokens[:start], tokens[start:]


def restart(tokens, budget, close, stops, suffix):
    # Never condition on a sampled final answer. Reuse only work preceding
    # the first close or EOS. Standardize the transition into the answer.
    work = []
    for token in tokens[:budget]:
        if token in stops or token == close:
            break
        work.append(token)
    return work, work + suffix


def sample(model, tok, prompts, limit, seed, eos):
    import torch
    from transformers import GenerationConfig
    inputs = tok.pad([dict(input_ids=p) for p in prompts], padding=True,
                     return_attention_mask=True, return_tensors="pt")
    width = inputs.input_ids.shape[1]
    if width + limit > model.config.max_position_embeddings:
        raise ValueError("prompt and budget exceed context")
    cfg = GenerationConfig(max_new_tokens=limit, do_sample=True, temperature=0.6, top_k=20,
                           top_p=0.95, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                           bos_token_id=model.generation_config.bos_token_id)
    torch.manual_seed(seed)
    started, cpu = time.perf_counter(), time.process_time()
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=cfg, use_model_defaults=False)
    elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
    steps = output.shape[1] - width
    return output[:, width:].tolist(), dict(width=width, steps=steps, batch=len(prompts),
                                            wall_s=round(elapsed, 4), cpu_s=round(cpu, 4))


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    spec = load_cpu_model(MODELS[args.model], args.model)
    verified = verify_cpu_model(spec, args.weights)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, local_files_only=True, dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    rows = choose(args.suite)
    chat = spec.prompt_mode == "chat"
    close = tok.convert_tokens_to_ids("</think>") if chat else None
    suffix = [close, 271]  # pinned Qwen closing tag and two line feeds
    prompts = {}
    for mode in (("on", "off") if chat else ("base",)):
        texts = [chat_prompt(tok, c.prompt, mode == "on") if chat else
                 "Question: " + c.prompt + "\nAnswer:" for c in rows]
        prompts[mode] = tok(texts, add_special_tokens=False).input_ids
    if chat:
        for on, off in zip(prompts["on"], prompts["off"], strict=True):
            if close != 151668 or off != on + [151667, 271] + suffix:
                raise ValueError("unexpected template difference")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    meta = dict(model=args.model, repo=spec.repo_id, revision=spec.revision, license=spec.license,
                weights=verified["model.safetensors"], manifest=digest(MODELS[args.model].read_bytes()),
                suite=args.suite, total=args.total, seeds=" ".join(map(str, SEEDS)),
                cpu=cpu, platform=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, transformers=transformers.__version__, dtype=str(model.dtype),
                attention="sdpa", threads=args.threads, interop=1, temperature=0.6, top_k=20, top_p=0.95,
                eos=" ".join(map(str, sorted(stops))), pad=tok.pad_token_id)
    for file in [Path(__file__), BME_SOURCE] + [Path(__file__).with_name(n + ".py") for n in
                ("reasoning_cases", "bme_cpu_chat", "bme_cpu_assets", "wealth_chat")]:
        meta[file.name] = digest(file.read_bytes())
    write(out / "run.tsv", [meta])
    write(out / "questions.tsv", [dict(**vars(c), **{m: ids_hash(p[i]) for m, p in prompts.items()})
                                   for i, c in enumerate(rows)])
    costs = []
    for number, seed in enumerate(SEEDS):
        for mode in (list(prompts) if number % 2 == 0 else list(reversed(prompts))):
            inputs = prompts[mode]
            if max(map(len, inputs)) + args.total > spec.context_limit:
                raise ValueError("manifest context exceeded")
            for budget in ((0,) + WORK if mode == "on" else (0,)):
                arm = f"restart-{budget}" if budget else mode
                if budget:
                    parts = [restart(t, budget, close, stops, suffix) for t in original]
                    inputs = [p + extra for p, (_, extra) in zip(prompts[mode], parts, strict=True)]
                outputs, cost = sample(model, tok, inputs, ANSWER if budget else args.total, seed, eos)
                if not budget:
                    original = outputs
                records = []
                for i, (case, result) in enumerate(zip(rows, outputs, strict=True)):
                    work, answer = split(result, close, stops, mode == "on" and not budget)
                    if budget:
                        work = parts[i][0]
                    ended = bool(answer and answer[-1] in stops)
                    final = tok.decode(answer[:-1] if ended else answer, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
                    records.append(dict(pair=case.pair, side=case.side,
                                        prompt=len(prompts[mode][i]), work=len(work),
                                        inserted=len(suffix) if budget else 0, answer=len(answer),
                                        eos=int(ended), work_eos=int(bool(work and work[-1] in stops)),
                                        closed=int(mode == "on" and not budget and close in work),
                                        input_sha256=ids_hash(inputs[i]), work_sha256=ids_hash(work),
                                        answer_sha256=ids_hash(answer), final=final))
                path = out / f"{seed}-{arm}.tsv"
                write(path, records)
                costs.append(dict(seed=seed, arm=arm, **cost, rss_kib=resource.getrusage(
                    resource.RUSAGE_SELF).ru_maxrss, sha256=digest(path.read_bytes())))
                print(args.model, seed, arm, cost, flush=True)
    write(out / "costs.tsv", costs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=("pilot", "full"), default="pilot")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--total", type=int, default=256)
    args = p.parse_args()
    if args.threads < 1 or args.total < max(WORK) + ANSWER:
        p.error("need positive threads and at least 184 total tokens")
    run(args)
