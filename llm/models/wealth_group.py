"""Can Pythia select the population if an external calculator handles every number?"""
import argparse
import re
from fractions import Fraction
from itertools import chain
from pathlib import Path

from wealth_cases import ROOT, nearest
from wealth_report import read
from wealth_transfer import HERE, RATE, STEPS, pairs, read_rows, schedule
from wealth_transfer_report import SEEDS, key

NAMES = ("graduates", "employees")
MODES = ("forward", "both")


def questions(index, counts, form, reverse=False, split="test"):
    graduates, employees, joint = counts
    facts = [f"{graduates} graduates", f"{employees} employees"]
    if reverse:
        facts.reverse()
    prompts = []
    for group, outcome in (NAMES, NAMES[::-1]):
        query = (f"What percent of {group} are {outcome}?",
                 f"{outcome.capitalize()} make up what percent of {group}?",
                 f"Among {group}, how common are {outcome}?",
                 f"How common are {outcome} among {group}?")[form]
        prompts.append(f"Of 200 people, {facts[0]}, {facts[1]}, {joint} both. {query} "
                       "Name the denominator group.")
    yield from pairs("group", index, 2*form+int(reverse), prompts, NAMES, split)


def training(mode, seed):
    for step, batch in enumerate(schedule("denominator", seed)):
        rows = []
        for k, row in enumerate(batch[::2]):
            _, a, b, joint = map(int, re.findall(r"\d+", row.prompt))
            form = ((step+k) % 2) if mode == "both" else 0
            rows.extend(questions(step*4+k, (a, b, joint), form, bool((step+k//2) % 2), "train"))
        yield rows


def facts():
    for row in read_rows(HERE/"operations.tsv"):
        if row.task == "conditional" and row.wording == 0 and row.side == 0:
            # Add 100 people who are neither. The requested shares are unchanged.
            yield tuple(map(int, re.findall(r"\d+", row.prompt)[1:]))


def tests():
    for index, counts in enumerate(facts()):
        for form in range(4):
            for reverse in (False, True):
                yield from questions(index, counts, form, reverse)


def calculate(counts, group):
    """Oracle counts, no prediction of joint count or arithmetic by the model."""
    if group not in NAMES:
        return None
    return nearest(Fraction(100 * counts[2], counts[NAMES.index(group)]))


def run(saved, assets, out):
    import torch
    import transformers
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import Trial, parameters, digest, table
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.set_num_threads(1)
    verify_cpu_model(load_cpu_model(ROOT/"models.json", "pythia-14m"), assets)
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    expected = key(read(ROOT/"runs/pythia-14m-varied/run.tsv"))["parameters_sha256"]
    cases = list(tests())
    for mode, seed in [("start", 29)] + [(m, s) for m in MODES for s in SEEDS]:
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True,
                                                    use_safetensors=True, dtype=torch.float32)
        if parameters(model) != expected:
            raise ValueError("wrong checkpoint")
        trial = Trial(model, tok)
        batches = list(training(mode, seed)) if mode != "start" else []
        for r in chain(chain.from_iterable(batches), cases):
            prompt = tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
            choices = [tok.encode(" "+s, add_special_tokens=False)+[trial.stop] for s in (r.answer, r.foil)]
            if any(len(x) > 6 for x in choices):
                raise ValueError("target too long")
            trial.inputs[r] = prompt, *choices
        model.get_input_embeddings().requires_grad_(False)
        model.get_output_embeddings().requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.)
        directory = out/f"{mode}-{seed}"
        directory.mkdir(exist_ok=False, parents=True)
        trace = []
        for step, batch in enumerate(batches, 1):
            opt.zero_grad(set_to_none=True)
            loss = -trial.scores([trial.inputs[r][:2] for r in batch]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            trace.append((step, loss.item()))
        table(directory/"loss.tsv", "step loss", trace)
        trial.evaluate(directory/"answers.tsv", cases)
        table(directory/"run.tsv", "field value", [
            ("arm", mode), ("seed", seed), ("updates", len(trace)),
            ("learning_rate", RATE if trace else 0), ("threads", 1),
            ("torch", torch.__version__), ("transformers", transformers.__version__),
            ("start", expected), ("end", parameters(model)),
            ("script", digest(Path(__file__))), ("schedule", digest(Path(__file__).with_name("wealth_transfer.py"))),
            ("shared_runner", digest(Path(__file__).with_name("run_wealth.py"))),
            ("answers", digest(directory/"answers.tsv")), ("operations", digest(HERE/"operations.tsv")),
        ])
        print(mode, seed, "exact", sum(int(r["exact"]) for r in read(directory/"answers.tsv")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("saved", "assets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.saved, args.assets, args.out)
