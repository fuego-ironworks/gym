"""Can a collapsed short-answer model reacquire component operations?"""
import argparse
import csv
from itertools import chain
from pathlib import Path
from random import Random
from time import monotonic

from wealth_cases import ROOT, Item

HERE = ROOT / "transfer"
ARM = ("copy", "denominator", "divide", "mixed", "swapped")
VALUES = tuple(range(10, 81, 10))
STEPS = 48
RATE = 0.0005


def pairs(task, index, wording, prompts, answers, split="test"):
    for j in (0, 1):
        yield Item(split, task, index, wording, j, prompts[j], str(answers[j]), str(answers[1-j]))


def components(task, index, a, b, scale, wording=0, split="test"):
    # a and b are answer values, not option labels. Never show alternatives.
    if task == "copy":
        questions = [(f"Record {scale}. Copy {x}.", f"Line {scale}. Write the value {x} again.")[wording] for x in (a, b)]
    elif task == "denominator":
        joint = min(a, b)//2 if split == "train" else 3
        questions = [
            (f"Of 200, {a} saved, {b} moved, {joint} did both. Percent of those who {first} who also {second}: give the denominator.",
             f"In a group of 200, {a} got degrees, {b} got jobs and {joint} got both. For the share of {subject} with {outcome}, what count goes below the line?")[wording]
            for first, second, subject, outcome in [
                ("saved", "moved", "graduates", "jobs"),
                ("moved", "saved", "job holders", "degrees")]]
    elif task == "divide":
        questions = [(f"Calculate 100 * {x*scale//10} / {10*scale}.",
                      f"{x*scale//10} out of {10*scale} is what percentage?")[wording] for x in (a, b)]
    else:
        raise ValueError(task)
    yield from pairs(task, index, wording, questions, (a, b), split)


def schedule(arm, seed):
    """At every step, exactly one occurrence of every answer, even for swapped labels."""
    rng = Random(seed)
    for step in range(STEPS):
        order = list(VALUES)
        rng.shuffle(order)
        rows = []
        for k in range(4):
            task = ARM[(step+k) % 3] if arm in ("mixed", "swapped") else arm
            a, b = order[2*k:2*k+2]
            rows.extend(components(task, step*4+k, a, b, 2+step%8, split="train"))
        yield rows


def test_cases():
    for task in ARM[:3]:
        for i, (a, b) in enumerate([(10, 40), (60, 20), (30, 80), (50, 70),
                                    (80, 10), (20, 50), (40, 60), (70, 30)]):
            for wording in range(2):
                # Held-out sectors of the number table for copy and division.
                # For denominator, change the joint count to keep facts disjoint.
                yield from components(task, i, a, b, 11+i, wording)


def fit(trial, arm, seed):
    import torch
    # Hold both vocabulary matrices fixed so the same symbols remain available.
    trial.model.get_input_embeddings().requires_grad_(False)
    trial.model.get_output_embeddings().requires_grad_(False)
    params = [p for p in trial.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.)
    for step, rows in enumerate(schedule(arm, seed), 1):
        examples = []
        for r in rows:
            prefix = trial.tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
            answer = r.foil if arm == "swapped" else r.answer
            text = trial.tok.encode(" "+answer, add_special_tokens=False)
            if len(text) != 1:
                raise ValueError("unequal target sizes")
            examples.append((prefix, text+[trial.stop]))
        opt.zero_grad(set_to_none=True)
        loss = -trial.scores(examples).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        yield step, loss.item()
        if step % 12 == 0:
            print(arm, seed, step, round(loss.item(), 3), flush=True)


def read_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            yield Item("test", r["task"], int(r["scenario"]), int(r["wording"]), int(r["side"]),
                       r["prompt"], r["answer"], r["foil"])


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import Trial, parameters, table, digest
    from wealth_report import read
    torch.set_num_threads(args.threads)
    spec = load_cpu_model(ROOT/"models.json", "pythia-14m")
    verify_cpu_model(spec, args.assets)
    tok = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    expected = dict((r["field"], r["value"]) for r in read(ROOT/"runs/pythia-14m-varied/run.tsv"))
    checkpoint = args.saved
    start = monotonic()
    for arm in args.arms:
        torch.manual_seed(args.seed)
        source = args.assets if arm == "original" else checkpoint
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32,
                                                    local_files_only=True, use_safetensors=True)
        initial = parameters(model)
        if arm != "original" and initial != expected["parameters_sha256"]:
            raise ValueError("expected fitted Pythia")
        trial = Trial(model, tok)
        out = args.out / (arm if arm in ("original", "fitted") else f"{arm}-{args.seed}")
        out.mkdir(parents=True, exist_ok=False)
        if arm in ARM:
            table(out/"loss.tsv", "step loss", fit(trial, arm, args.seed))
        print(arm, "evaluating", round(monotonic()-start, 1), flush=True)
        rows = list(chain(test_cases(), read_rows(HERE/"operations.tsv"), read_rows(HERE/"causal.tsv")))
        for r in rows:
            prefix = tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
            targets = [tok.encode(" "+s, add_special_tokens=False)+[trial.stop] for s in (r.answer, r.foil)]
            trial.inputs[r] = prefix, *targets
        trial.evaluate(out/"answers.tsv", rows)
        table(out/"run.tsv", "field value", [
            ("arm", arm), ("seed", args.seed), ("updates", STEPS if arm in ARM else 0),
            ("learning_rate", RATE if arm in ARM else 0), ("threads", args.threads),
            ("torch", torch.__version__), ("transformers", transformers.__version__),
            ("start", initial), ("end", parameters(model)),
            ("script", digest(Path(__file__))), ("shared_runner", digest(Path(__file__).with_name("run_wealth.py"))),
            ("answers", digest(out/"answers.tsv")), ("operations", digest(HERE/"operations.tsv")),
            ("causal", digest(HERE/"causal.tsv")),
        ])
        print(arm, "done", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=["original", "fitted", *ARM], nargs="+", default=["original","fitted",*ARM])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=29)
    run(parser.parse_args())
