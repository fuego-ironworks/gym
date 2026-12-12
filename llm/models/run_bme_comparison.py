"""Public Gym diagnostic on the pinned Pythia CPU runtime. Default to untouched only."""

import argparse
from collections import Counter
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import sys
import time

from bme_advice_review import read_reviews, selfcheck
from bme_comparison import (
    ARMS, MODEL, RESOURCES, RUNTIME, SEEDS, STEPS, TARGETS,
    answer_key, inputs, matrix, schedule, validate_batches, verify_pack,
)
from bme_contrasts import analyze
from bme_cpu_assets import acquire_cpu_model, verify_cpu_model


def require_runner(env):
    expected = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": "fuego-ironworks/gym",
                "GYM_RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "Linux",
                "ImageOS": "ubuntu24", "GYM_VISIBILITY": "public"}
    if (any(env.get(k) != v for k, v in expected.items())
            or not re.fullmatch("[0-9a-f]{40}", env.get("GYM_SOURCE_SHA", ""))):
        raise ValueError("requires the registered standard public GitHub CPU job")


def diagnostics(prompt, ids):
    def windows(seq, width):
        return [tuple(seq[i:i+width]) for i in range(len(seq)-width+1)]
    grams = windows(ids, 4)
    return dict(repeated_fourgrams=len(grams)-len(set(grams)),
                prompt_overlap_8=bool(set(windows(prompt, 8)) & set(windows(ids, 8))))


def prepare(tokenizer, rows):
    from run_bme_one_proposition import encode_pair, GENERATION_CAP
    from run_pythia_bme_advice import render

    result = []
    for row in rows:
        prompt = render(row["question"], row["evidence"], "literal" if row["mode"] == "literal" else "qa")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        entry = dict(row, prompt=prompt, prompt_ids=ids)
        if not ids or len(ids) + GENERATION_CAP > MODEL.context_limit:
            raise ValueError("input exceeds the registered model context")
        if row["yes"] != "-":
            for pole in ("yes", "no"):
                prefix, suffix = encode_pair(tokenizer, prompt, " " + row[pole])
                prior, bare = encode_pair(tokenizer, "Answer:", " " + row[pole])
                if prefix != ids or suffix != bare or len(ids+suffix) > MODEL.context_limit:
                    raise ValueError("candidate or prior boundary mismatch")
                entry[pole+"_ids"] = suffix
                entry["prior_ids"] = prior
        result.append(entry)
    return result


def label(row, arm):
    return answer_key(row, arm)["world_key"]


def qualify(output, reviewed):
    """Accept only a review of the untouched generations reproduced by this job."""
    observed = json.loads((output / "generations.json").read_text())
    reference = reviewed / "generations.json"
    def without_seed(rows):
        return [{k: v for k, v in r.items() if k not in {"seed", "id"}} for r in rows]
    if without_seed(observed) != without_seed(json.loads(reference.read_text())):
        raise ValueError("untouched replay disagrees with the reviewed baseline")
    report = read_reviews(reference, reviewed)
    if report["gate"]["status"] != "PASS":
        raise ValueError("unqualified completion baseline, do not fit advice comparisons")
    return report["gate"]


def run(args, started):
    require_runner(os.environ)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bme_cpu_training_smoke import require_fp32_cpu
    from bme_comparison_fit import fit
    from run_bme_one_proposition import generate, score, REVISION, GENERATION_CAP
    from run_bme_cpu_qualification import available_ram_bytes
    from run_pythia_14m_lora_inspectability import (
        atomic_json, file_sha256, source_receipt, verify_artifact_index, write_artifact_index,
    )

    output = args.output_dir
    source = source_receipt()
    hashes = verify_pack()
    docs, arms, rows = inputs()
    versions = {k: metadata.version(k) for k in RUNTIME}
    if (versions != RUNTIME or sys.version_info[:2] != (3, 11) or MODEL.revision != REVISION
            or MODEL.repo_id != "EleutherAI/pythia-14m-deduped" or MODEL.prompt_mode != "base"
            or GENERATION_CAP != 48 or torch.version.cuda is not None):
        raise ValueError("unexpected model, tokenizer, runtime or generation recipe")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    def remaining():
        ram = available_ram_bytes()
        disk = min(shutil.disk_usage(d).free for d in (output, args.cache_dir))
        elapsed = time.perf_counter()-started
        if (ram < RESOURCES["ram_bytes"] or disk < RESOURCES["disk_bytes"]
                or elapsed >= RESOURCES["runtime_seconds"]):
            raise RuntimeError("CPU time, disk or memory guard")
        return dict(available_ram=ram, available_disk=disk, elapsed_seconds=elapsed,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    recipe = dict(seed=args.seed, source=source, inputs=hashes, versions=versions,
                  python=sys.version, platform=platform.platform(), threads=2, precision="fp32",
                  run=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  initial=remaining(), model=MODEL.repo_id, revision=REVISION, cap=GENERATION_CAP,
                  fitted_arms_planned=[] if not args.reviews else ARMS[1:],
                  fixture_checks=len(selfcheck()))
    atomic_json(output / "recipe.json", recipe)
    atomic_json(output / "matrix.json", matrix(source["commit_sha"], hashes))
    path = acquire_cpu_model(MODEL, cache_dir=args.cache_dir)
    recipe["assets"] = verify_cpu_model(MODEL, path)
    atomic_json(output / "recipe.json", recipe)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    batches = schedule(tokenizer, docs, arms, args.seed)
    probes = prepare(tokenizer, rows)
    atomic_json(output / "token-plan.json", dict(batches=batches, probes=probes))
    validate_batches(json.loads((output / "token-plan.json").read_text())["batches"])
    print(f"{len(batches)} planned fits x {STEPS} updates x {TARGETS} targets. Token budgets verified.",
          flush=True)
    remaining()
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.float32).eval()
    require_fp32_cpu(model)

    scores, generated = [], []
    def observe(arm):
        priors = {}
        for i, row in enumerate(probes):
            if i % 8 == 0:
                remaining()
            identity = {k: row[k] for k in ("case", "mode", "dimension", "event", "pair", "checks")}
            identity.update(arm=arm, seed=args.seed, **answer_key(row, arm),
                            id=f"{args.seed}/{arm}/{row['case']}/{row['mode']}")
            prompt_ids = row["prompt_ids"]
            if row["yes"] != "-":
                # Two-candidate margins are directional probes, including for unknown facts.
                record = dict(identity, expected=label(row, arm))
                for pole in ("yes", "no"):
                    suffix = row[pole+"_ids"]
                    record[pole] = score(model, prompt_ids, suffix)
                    if tuple(suffix) not in priors:
                        priors[tuple(suffix)] = score(model, row["prior_ids"], suffix)
                    record["prior_"+pole] = priors[tuple(suffix)]
                scores.append(record)
                atomic_json(output / "scores.json", scores)
            if row["generate"]:
                answer = generate(model, tokenizer, prompt_ids)
                answer.update(diagnostics(prompt_ids, answer["ids"]))
                generated.append(dict(identity, prompt=row["prompt"], prompt_ids=prompt_ids, **answer))
                atomic_json(output / "generations.json", generated)
        print(f"{arm} observed. {remaining()}", flush=True)

    def witness():
        row = next(r for r in probes if r["case"] == "joint" and r["mode"] == "qa")
        return score(model, row["prompt_ids"], row["yes_ids"])

    observe("untouched")
    summary = {"training": "NOT_RUN", "advice": "UNREVIEWED", "gate": "PENDING",
               "independent_evaluation": "NOT_RUN"}
    if args.reviews:
        summary["gate"] = qualify(output, args.reviews)
        summary["review_hashes"] = {f: file_sha256(args.reviews / f) for f in
                                    ("generations.json", "key.tsv", "sha256", "A.tsv", "B.tsv")}
        summary["training"] = fit(model, args.seed, batches, output, witness, observe)
    analyses = analyze(scores)
    atomic_json(output / "contrasts.json", analyses)
    for r in analyses["reversals"]:
        if r["metric"] == "adjusted_mean":
            print(r["arm"], r["pair"], "YES-case", r["yes_choice"], "NO-case", r["no_choice"],
                  "complete", r["complete"], "adjusted shift", r["shift"])
    states = ARMS if args.reviews else ARMS[:1]
    for name, outputs, expected in (("scores", scores, sum(p["yes"] != "-" for p in probes)),
                                    ("generations", generated, sum(p["generate"] for p in probes))):
        counts = Counter(r["arm"] for r in outputs)
        if counts != {a: expected for a in states}:
            raise ValueError("missing observations")
        summary[name] = dict(counts)
    summary.update(capped=sum(g["stop"] == "cap" for g in generated),
                   repeated=sum(g["repeated_fourgrams"] > 0 for g in generated),
                   prompt_overlap=sum(g["prompt_overlap_8"] for g in generated),
                   resources=remaining())
    print(json.dumps(summary, sort_keys=True))
    atomic_json(output / "summary.json", summary)
    write_artifact_index(output)
    verify_artifact_index(output)
    atomic_json(output / "COMPLETE.json", {"observed_states": states, "seed": args.seed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, help="exact public baseline and two completed sheets")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    try:
        run(args, start)
    except Exception as error:
        failure = dict(error=str(error), elapsed_seconds=time.perf_counter()-start,
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (args.output_dir / "FAILED.json").write_text(json.dumps(failure)+"\n")
        raise


if __name__ == "__main__":
    main()
