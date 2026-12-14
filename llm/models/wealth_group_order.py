"""Exploratory extension. Keep counts, updates and labels fixed, change syntax coverage."""
import argparse
from itertools import chain
from pathlib import Path
import re

from wealth_group import NAMES, facts, questions, tests, training
from wealth_transfer import HERE, ROOT, RATE, schedule, pairs
from wealth_transfer_report import key, SEEDS
from wealth_report import read


def expanded(seed):
    for step, batch in enumerate(schedule("denominator", seed)):
        rows = []
        for k, row in enumerate(batch[::2]):
            _, a, b, joint = map(int, re.findall(r"\d+", row.prompt))
            # Keep the two "percent" forms in half the batches of each form.
            # Balance both orders of the facts within each form over 48 updates.
            form = (step+k) % 2 + 2*((k//2 + step//2) % 2)
            rows.extend(questions(step*4+k, (a,b,joint), form, bool((step+k//2)%2), "train"))
        yield rows


def novel():
    for index, (graduates, employees, joint) in enumerate(facts()):
        for form in range(4):
            for reverse in (False, True):
                counts = [f"{graduates} graduates", f"{employees} employees"]
                if reverse:
                    counts.reverse()
                prompts = []
                for group, outcome in (NAMES, NAMES[::-1]):
                    query = (f"In the population of {group}, what share are {outcome}?",
                             f"What share are {outcome} in the population of {group}?",
                             f"Out of every hundred {group}, how many are {outcome}?",
                             f"How many are {outcome} out of every hundred {group}?")[form]
                    prompts.append(f"Of 200 people, {counts[0]}, {counts[1]}, {joint} both. {query} "
                                   "Name the denominator group.")
                yield from pairs("novel", index, 2*form+int(reverse), prompts, NAMES)


def run(saved, assets, out):
    import torch
    import transformers
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import Trial, parameters, digest, table
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.set_num_threads(1)
    verify_cpu_model(load_cpu_model(ROOT/"models.json", "pythia-14m"), assets)
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    cases = [*tests(), *novel()]
    for seed in SEEDS:
        expected = key(read(HERE/"groups"/f"both-{seed}"/"run.tsv"))
        for mode in ("both", "four"):
            torch.manual_seed(seed)
            model = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True,
                                                        use_safetensors=True, dtype=torch.float32)
            if parameters(model) != expected["start"]:
                raise ValueError("wrong checkpoint")
            trial = Trial(model, tok)
            batches = list(training("both", seed) if mode == "both" else expanded(seed))
            for r in chain(chain.from_iterable(batches), cases):
                prompt = tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
                choices = [tok.encode(" "+s, add_special_tokens=False)+[trial.stop] for s in (r.answer, r.foil)]
                if any(len(x) != 2 for x in choices):
                    raise ValueError("unbalanced target length")
                trial.inputs[r] = prompt, *choices
            model.get_input_embeddings().requires_grad_(False)
            model.get_output_embeddings().requires_grad_(False)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.)
            trace = []
            for step, batch in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                loss = -trial.scores([trial.inputs[r][:2] for r in batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                trace.append((step, loss.item()))
            final = parameters(model)
            if mode == "both" and final != expected["end"]:
                raise ValueError("failed to replicate two-form fit")
            directory = out/f"{mode}-{seed}"
            directory.mkdir(exist_ok=False, parents=True)
            table(directory/"loss.tsv", "step loss", trace)
            trial.evaluate(directory/"answers.tsv", cases)
            table(directory/"run.tsv", "field value", [
                ("arm", mode), ("seed", seed), ("updates", len(trace)), ("learning_rate", RATE),
                ("threads", 1), ("torch", torch.__version__), ("transformers", transformers.__version__),
                ("start", expected["start"]), ("end", final), ("script", digest(Path(__file__))),
                ("schedule", digest(Path(__file__).with_name("wealth_transfer.py"))),
                ("group", digest(Path(__file__).with_name("wealth_group.py"))),
                ("shared_runner", digest(Path(__file__).with_name("run_wealth.py"))),
                ("answers", digest(directory/"answers.tsv")), ("operations", digest(HERE/"operations.tsv")),
            ])
            print(mode, seed, "exact on new questions",
                  sum(int(r["exact"]) for r in read(directory/"answers.tsv") if r["task"] == "novel"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("saved", "assets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.saved, args.assets, args.out)
