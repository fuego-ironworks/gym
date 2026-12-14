"""Repeat just the denominator schedule, using the partner as the rejected answer."""
import argparse
from itertools import chain
from pathlib import Path

from wealth_cases import ROOT
from wealth_transfer import HERE, schedule, RATE, STEPS
from wealth_transfer_report import inputs, key, SEEDS
from wealth_report import read

BETA = .1


def run(saved, assets, out):
    import torch
    import transformers
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import Trial, parameters, digest, table
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.set_num_threads(1)
    verify_cpu_model(load_cpu_model(ROOT/"models.json", "pythia-14m"), assets)
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        expected = key(read(HERE/"runs"/f"denominator-{seed}"/"run.tsv"))
        model = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True,
                                                    use_safetensors=True, dtype=torch.float32)
        initial = parameters(model)
        if initial != expected["start"]:
            raise ValueError("not the same starting checkpoint")
        trial = Trial(model, tok)
        training = list(schedule("denominator", seed))
        test = inputs()
        for r in chain(chain.from_iterable(training), test):
            prompt = tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
            choices = [tok.encode(" "+s, add_special_tokens=False)+[trial.stop] for s in (r.answer, r.foil)]
            trial.inputs[r] = prompt, *choices
        model.get_input_embeddings().requires_grad_(False)
        model.get_output_embeddings().requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.)
        d = out/f"preference-{seed}"
        d.mkdir(exist_ok=False, parents=True)
        with torch.no_grad():
            reference = [trial.margins(batch).detach() for batch in training]
        loss_rows = []
        for step, (batch, ref) in enumerate(zip(training, reference, strict=True), 1):
            opt.zero_grad(set_to_none=True)
            loss = -torch.nn.functional.logsigmoid(BETA*(trial.margins(batch)-ref)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            loss_rows.append((step, loss.item()))
            if step % 12 == 0:
                print(seed, step, loss.item(), flush=True)
        table(d/"loss.tsv", "step loss", loss_rows)
        trial.evaluate(d/"answers.tsv", test)
        table(d/"run.tsv", "field value", [
            ("arm", "preference"), ("seed", seed), ("updates", STEPS), ("beta", BETA),
            ("learning_rate", RATE), ("threads", 1), ("torch", torch.__version__),
            ("transformers", transformers.__version__), ("start", initial), ("end", parameters(model)),
            ("script", digest(Path(__file__))), ("schedule", expected["script"]),
            ("shared_runner", digest(Path(__file__).with_name("run_wealth.py"))),
            ("answers", digest(d/"answers.tsv")), ("operations", digest(HERE/"operations.tsv")),
            ("causal", digest(HERE/"causal.tsv")),
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("saved", "assets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.saved, args.assets, args.out)
