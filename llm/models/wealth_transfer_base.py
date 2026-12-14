"""Untuned comparisons on exactly the same short prompts as Pythia."""
import argparse
from pathlib import Path

from wealth_cases import ROOT
from wealth_copy_transfer import probes
from wealth_transfer_report import inputs, key
from wealth_report import read


def run(name, assets, out):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from run_wealth import CAP, Trial, parameters, digest, table

    torch.set_num_threads(2)
    torch.manual_seed(29)
    spec = load_cpu_model(ROOT/"models.json", name)
    verify_cpu_model(spec, assets)
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(assets, local_files_only=True,
                                                dtype=torch.float32, use_safetensors=True)
    start = parameters(model)
    if start != key(read(ROOT/"runs"/(name+"-base")/"run.tsv"))["parameters_sha256"]:
        raise ValueError("unexpected base model")
    trial = Trial(model, tok)
    tests = inputs()
    cross = list(probes())
    for r in tests + cross:
        prompt = tok.encode("Question: "+r.prompt+"\nAnswer:", add_special_tokens=False)
        targets = [tok.encode(" "+n, add_special_tokens=False)+[trial.stop] for n in (r.answer, r.foil)]
        if any(len(t) > CAP or trial.stop in t[:-1] for t in targets):
            raise ValueError("ill-formed target")
        trial.inputs[r] = prompt, *targets
    out.mkdir(exist_ok=False, parents=True)
    trial.evaluate(out/"answers.tsv", tests)
    trial.evaluate(out/"cross.tsv", cross)
    table(out/"run.tsv", "field value", [
        ("arm", name), ("seed", 29), ("updates", 0), ("threads", 2),
        ("torch", torch.__version__), ("transformers", transformers.__version__),
        ("start", start), ("end", parameters(model)), ("eos_id", trial.stop),
        ("script", digest(Path(__file__))), ("schedule", digest(Path(__file__).with_name("wealth_transfer.py"))),
        ("shared_runner", digest(Path(__file__).with_name("run_wealth.py"))),
        ("probes", digest(Path(__file__).with_name("wealth_copy_transfer.py"))),
        ("answers", digest(out/"answers.tsv")), ("cross", digest(out/"cross.tsv")),
        ("operations", digest(ROOT/"transfer/operations.tsv")), ("causal", digest(ROOT/"transfer/causal.tsv")),
    ])
    print(name, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["smol", "distil"])
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.assets, args.out)
