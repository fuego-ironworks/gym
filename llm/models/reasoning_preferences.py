"""Do base models favor the right continuation even when chat scoring fails?"""
import argparse
from pathlib import Path
import platform
import time

from bme_cpu_assets import load_cpu_model, verify_cpu_model
from run_reasoning import MODELS, choose, digest, ids_hash, write


def alternatives(rows):
    """Use the same unordered choices on each side. Never derive the key from a prediction."""
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a.pair != b.pair or (a.side, b.side) != ("a", "b"):
            raise ValueError("expected an ordered pair")
        for c, other in ((a, b), (b, a)):
            foil = other.target
            if foil == c.target:
                foil = {"no": "yes", "48": "0"}[c.target]
            yield c, foil


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_wealth import Trial, batches

    class Preference(Trial):
        def __init__(self, model, tokenizer):
            self.model, self.tok, self.stop = model.eval(), tokenizer, tokenizer.eos_token_id

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = load_cpu_model(MODELS[args.model], args.model)
    assets = verify_cpu_model(spec, args.weights)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, local_files_only=True, dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa")
    trial = Preference(model, tok)
    rows = list(alternatives(choose(args.suite)))
    results = []
    start, cpu = time.perf_counter(), time.process_time()
    with torch.inference_mode():
        for batch in batches(rows, 4):
            sequences = []
            for case, foil in batch:
                prefix = "Question: " + case.prompt + "\nAnswer:"
                x = tok.encode(prefix, add_special_tokens=False)
                for choice in (case.target, foil):
                    full = tok.encode(prefix + " " + choice, add_special_tokens=False)
                    y = full[len(x):]
                    if full[:len(x)] != x or not y or len(full) + 1 > spec.context_limit:
                        raise ValueError("invalid continuation boundary")
                    sequences.extend([(x, y), (x, y + [trial.stop])])
            scores = trial.scores(sequences).reshape(-1, 4)
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite scores")
            for i, ((case, foil), (key, key_end, alt, alt_end)) in enumerate(
                    zip(batch, scores.tolist(), strict=True)):
                x, y = sequences[4*i]
                results.append(dict(pair=case.pair, side=case.side, metric=case.metric,
                                    target=case.target, foil=foil, input_sha256=ids_hash(x),
                                    target_tokens=len(y), foil_tokens=len(sequences[4*i+2][1]),
                                    target_logp=key, foil_logp=alt, target_with_eos=key_end,
                                    foil_with_eos=alt_end))
    elapsed, cpu = time.perf_counter() - start, time.process_time() - cpu
    args.out.mkdir(exist_ok=False, parents=True)
    result = args.out / "choices.tsv"
    write(result, results)
    script = Path(__file__)
    meta = dict(model=args.model, repo=spec.repo_id, revision=spec.revision,
                weights=assets["model.safetensors"], manifest=digest(MODELS[args.model].read_bytes()),
                suite=args.suite, threads=1, batch_cases=4, wall_s=elapsed, cpu_s=cpu, device="cpu",
                python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, attention="sdpa", dtype=str(model.dtype),
                choices=digest(result.read_bytes()), source=digest(script.read_bytes()),
                score_source=digest(script.with_name("run_wealth.py").read_bytes()),
                cases=digest(script.with_name("reasoning_cases.py").read_bytes()))
    write(args.out / "run.tsv", [meta])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("pythia-14m", "smol"), required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--suite", choices=("pilot", "full"), default="pilot")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
