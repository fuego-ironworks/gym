"""Post hoc factorial check. Reproduce the two copy fits before testing them."""
import argparse
from pathlib import Path

from wealth_transfer import HERE, ROOT, VALUES, fit, pairs
from wealth_transfer_report import SEEDS, key
from wealth_report import read


def probes():
    for delta in (0, 1):
        for wording in range(4):
            for i in range(4):
                values = [x+delta for x in VALUES[2*i:2*i+2]]
                questions = [
                    (f"Record 19. Copy {x}.", f"Line 19. Write the value {x} again.",
                     f"Repeat this number exactly: {x}.", f"The result is {x}. Return that number.")[wording]
                    for x in values]
                yield from pairs("new" if delta else "familiar", i, wording, questions, values)


def run(saved, assets, output):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import Trial, parameters, digest, table
    torch.set_num_threads(1)
    verify_cpu_model(load_cpu_model(ROOT/"models.json", "pythia-14m"), assets)
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    rows = list(probes())
    output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True, dtype=torch.float32,
                                                    use_safetensors=True)
        expected = key(read(HERE/"runs"/f"copy-{seed}"/"run.tsv"))
        if parameters(model) != expected["start"]:
            raise ValueError("wrong initial checkpoint")
        trial = Trial(model, tokenizer)
        list(fit(trial, "copy", seed))
        actual = parameters(model)
        if actual != expected["end"]:
            raise ValueError(f"copy-{seed} parameter replay failed")
        for r in rows:
            prompt = tokenizer.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
            targets = [tokenizer.encode(" "+n, add_special_tokens=False)+[trial.stop]
                       for n in (r.answer, r.foil)]
            if any(len(t) != 2 for t in targets):
                raise ValueError("need one number token plus EOS")
            trial.inputs[r] = prompt, *targets
        answers = output/f"answers-{seed}.tsv"
        trial.evaluate(answers, rows)
        table(output/f"run-{seed}.tsv", "field value", [
            ("seed", seed), ("parameters", actual), ("answers", digest(answers)),
            ("source", digest(Path(__file__))), ("fit", expected["script"])])
        print(seed, "verified", actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("saved", "assets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.saved, args.assets, args.out)
