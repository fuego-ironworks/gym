"""Exploratory follow-up. Compare answer forms on unchanged direct prompts."""
from importlib import metadata
from pathlib import Path
import os
import sys

from bme_comparison import MODEL, RUNTIME, SEEDS
from bme_cpu_assets import acquire_cpu_model, verify_cpu_model
from bme_direct_checkpoints import states
from bme_transfer import RESPONSES
from run_bme_comparison import require_runner
from run_bme_direct import prepare
from run_pythia_14m_lora_inspectability import atomic_json, source_receipt

# Both sides of each pair have exactly the same candidates. The training
# responses are probes of template preference only, not answer keys for a
# specific third person, a particular job type or a missing application.
PLAIN = {
    "offer": ("The firm has promised you a job.", "The firm has not promised you a job."),
    "offer-reword": ("The firm has promised you a job.", "The firm has not promised you a job."),
    "person": ("Jo has a job offer.", "Jo has no job offer."),
    "role": ("You have a design job.", "You have no design job."),
    "negation": ("The job is yours.", "The job is not yours."),
}


def run(out, root):
    require_runner(os.environ)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_bme_one_proposition import encode_pair, score
    from bme_cpu_training_smoke import require_fp32_cpu

    versions = {k: metadata.version(k) for k in RUNTIME}
    if versions != RUNTIME or sys.version_info[:2] != (3, 11) or torch.cuda.is_available():
        raise ValueError("wrong runtime")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    out.mkdir(parents=True, exist_ok=False)
    path = acquire_cpu_model(MODEL, cache_dir=root / "cache")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32).eval()
    require_fp32_cpu(model)
    plan = [r for r in prepare(tok, MODEL) if r["family"] in PLAIN]
    if len(plan) != 10:
        raise ValueError("incomplete prompt set")
    atomic_json(out / "recipe.json", dict(source=source_receipt(), model=MODEL.repo_id,
                revision=MODEL.revision, assets=verify_cpu_model(MODEL, path), versions=versions,
                run=os.environ["GITHUB_RUN_ID"], plan=plan, plain=PLAIN,
                trained=[RESPONSES["accept"], RESPONSES["wait"]]))

    def observe():
        result, cache = [], {}
        for p in plan:
            for form, choices in (("binary", ("Yes.", "No.")), ("plain", PLAIN[p["family"]]),
                                  ("trained", (RESPONSES["accept"], RESPONSES["wait"]))):
                row = dict(family=p["family"], side=p["side"], form=form)
                for label, text in zip("ab", choices, strict=True):
                    q, ids = encode_pair(tok, p["prompt"], " " + text)
                    prior, bare = encode_pair(tok, "Answer:", " " + text)
                    if ids != bare or q != p["prompt_ids"]:
                        raise ValueError("token boundary changed")
                    if text not in cache:
                        cache[text] = score(model, prior, ids)
                    row[label] = dict(text=text, ids=ids, score=score(model, q, ids), prior=cache[text])
                result.append(row)
        return result

    base = observe()
    atomic_json(out / "base.json", base)
    for seed in SEEDS:
        records = {name: dict(checkpoint=meta, rows=observe())
                   for name, meta in states(model, MODEL, seed, root / "states")}
        if len(records) != (7 if seed == 31 else 10) or observe() != base:
            raise ValueError("state count or restoration failed")
        atomic_json(out / f"seed-{seed}.json", records)
        print("Completed", seed, list(records), flush=True)


if __name__ == "__main__":
    directory = Path(os.environ["RUNNER_TEMP"])
    run(directory / "wording", directory)
