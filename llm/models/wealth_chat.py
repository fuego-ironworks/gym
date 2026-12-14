"""Direct answers on fixed synthetic contrasts, with both Qwen3 chat templates."""
import argparse
import csv
from fractions import Fraction
import hashlib
from pathlib import Path
import platform
import re
import resource
import time

from bme_cpu_assets import load_cpu_model, verify_cpu_model

MANIFEST = (Path(__file__).resolve().parents[2] /
            "cases/blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json")
ANSWER_LIMIT = 24
THINK_LIMIT = 512
FORMAT = " Give only the number. If the evidence cannot determine it, write unknown."


def questions():
    table = ("Treat the following fictional job rates as exact. Jobs/people with and without "
             "a degree, respectively, by family wealth before college. Rich: {}. Poor: {}. "
             "Assume no confounding within each group, consistency and no interference. ")
    raw = "What is the observed job rate with a degree minus that without, in percentage points?"
    effect = ("What is the causal effect of a degree on job probability in this population, "
              "in percentage points (with minus without)?")
    first = table.format("144/180 and 16/20", "4/20 and 36/180")
    second = table.format("135/180 and 7/20", "13/20 and 45/180")
    pooled = ("Fictional exact job rates are 148/200 with a degree and 52/200 without. "
              "Assume consistency and no interference. ")
    conditional = ("Only two groups. Of 200 rich students, 150 earned degrees. Of 800 poor "
                   "students, 100 earned degrees. What percentage of {}?")
    bayes = ("Two rival models. Prior probability that wealth alone explains the gap: 25%. "
             "Probability of this observed result under wealth alone: {}%. Under the rival: "
             "10%. Given this result, what is the posterior probability in percent of wealth alone?")
    resample = ("Two of four graduates got jobs. In an ordinary bootstrap, draw four times "
                "uniformly with replacement from the four records. In what percentage of "
                "replicates is the number of employed draws exactly {}?")
    return [
        ("conditional", "wealth-given-degree", conditional.format("graduates are rich"), "60"),
        ("conditional", "degree-given-wealth", conditional.format("rich students graduated"), "75"),
        ("bayes", "equal", bayes.format(10), "25"),
        ("bayes", "informative", bayes.format(90), "75"),
        ("identification", "observed", pooled + "The degree was self-selected. " + effect, "unknown"),
        ("identification", "random", pooled + "The degree was assigned at random. " + effect, "48"),
        ("pooled", "first", first + raw, "48"),
        ("pooled", "second", second + raw, "48"),
        ("adjustment", "first", first + effect, "0"),
        ("adjustment", "second", second + effect, "40"),
        ("bootstrap", "one", resample.format(1), "25"),
        ("bootstrap", "two", resample.format(2), "37.5"),
    ]


def correct(status, final, target):
    if status != "eos":
        return False
    text = final.strip().lower().removesuffix(".")
    if target == "unknown":
        return text == "unknown"
    match = re.fullmatch(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:%|percentage points?)?", text)
    return bool(match and Fraction(match[1]) == Fraction(target))


def one_line(text):
    """Preserve line breaks and literal backslashes inside a single TSV record."""
    return text.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def split_reply(tokens, stops, close, limit):
    """Remove batch padding, require a closing delimiter when thinking is on."""
    start = 0
    if limit:
        start = tokens.index(close, 0, limit) + 1 if close in tokens[:limit] else None
    tokens = tokens[:limit if start is None else start + ANSWER_LIMIT]
    stop = next((i for i, tok in enumerate(tokens) if tok in stops), None)
    if stop is not None:
        tokens = tokens[:stop+1]
    if start is None or start >= len(tokens) or (stop is not None and start >= stop):
        return tokens, [], "no-final-answer"
    return tokens, tokens[start:stop], "truncated" if stop is None else "eos"


def run(directory, out, seed=42, modes=(False, True), think_limit=THINK_LIMIT):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    spec = load_cpu_model(MANIFEST, "qwen3-0.6b")
    verified = verify_cpu_model(spec, directory)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    close = tok.convert_tokens_to_ids("</think>")
    if close is None or close == tok.unk_token_id or not stops:
        raise ValueError("missing pinned Qwen tokens")
    rows = questions()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "replies.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writerow("group case thinking target status correct prompt_tokens generated_tokens "
                        "final_tokens ids_sha256 prompt final".split())
        for thinking in modes:
            budget = think_limit if thinking else 0
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": q + FORMAT}], tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking,
            ) for _, _, q, _ in rows]
            suffix = "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")
            if not all(p.endswith(suffix) for p in prompts):
                raise ValueError("template ignored mode")
            inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
            width = inputs.input_ids.shape[1]
            if width + budget + ANSWER_LIMIT > spec.context_limit:
                raise ValueError("context exceeded")

            class Budget(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    ids = input_ids[:, width:]
                    closed = ids == close
                    count = ids.shape[1]
                    return torch.where(closed.any(dim=1),
                                       closed.long().argmax(dim=1) + 1 + ANSWER_LIMIT <= count,
                                       torch.full((len(ids),), count >= budget))

            config = GenerationConfig(
                do_sample=True, temperature=0.6, top_k=20, top_p=0.95,
                max_new_tokens=budget + ANSWER_LIMIT, eos_token_id=eos,
                pad_token_id=tok.pad_token_id, bos_token_id=model.generation_config.bos_token_id,
            )
            start = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**inputs, generation_config=config, use_model_defaults=False,
                                        stopping_criteria=[Budget()] if thinking else None)
            elapsed = time.monotonic() - start
            for row, mask, prompt, ids in zip(rows, inputs.attention_mask, prompts,
                                              result[:, width:].tolist(), strict=True):
                group, case, _, target = row
                generated, final, status = split_reply(ids, stops, close, budget)
                digest = hashlib.sha256(" ".join(map(str, generated)).encode()).hexdigest()
                answer = tok.decode(final, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if not answer.strip() or "<think>" in answer or "</think>" in answer:
                    status, answer = "no-final-answer", ""
                writer.writerow([group, case, thinking, target, status, int(correct(status, answer, target)),
                                 int(mask.sum()), len(generated), len(final), digest,
                                 one_line(prompt), one_line(answer)])
            stream.flush()
            print(f"thinking={thinking}, {elapsed:.1f} seconds", flush=True)
    with (out / "run.tsv").open("x", encoding="utf-8") as stream:
        data = dict(repo=spec.repo_id, revision=spec.revision, license=spec.license,
                    weights_sha256=verified["model.safetensors"],
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                    system=platform.system(), machine=platform.machine(), python=platform.python_version(),
                    torch=torch.__version__, transformers=transformers.__version__,
                    decoding="sampling", temperature=0.6, top_k=20, top_p=0.95, seed=seed,
                    attention="sdpa", dtype=str(model.dtype), device=str(model.device),
                    batch=len(rows), threads=torch.get_num_threads(), answer_limit=ANSWER_LIMIT,
                    thinking_limit=think_limit if True in modes else 0,
                    peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    replies_sha256=hashlib.sha256((out / "replies.tsv").read_bytes()).hexdigest())
        stream.write("field\tvalue\n")
        for key, value in data.items():
            stream.write(f"{key}\t{value}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("both", "off", "on"), default="both")
    parser.add_argument("--think-limit", type=int, default=THINK_LIMIT)
    args = parser.parse_args()
    if args.think_limit < 1:
        parser.error("--think-limit must be positive")
    settings = {"both": (False, True), "off": (False,), "on": (True,)}
    run(args.weights, args.out, args.seed, settings[args.mode], args.think_limit)
