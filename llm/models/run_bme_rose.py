"""Execute the D1/D2 public Pythia-14M fact comparison, one bounded seed per runner."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

from bme_rose import ARMS, METHODS, MODEL, OBJECTIVES, RESOURCES, RUNTIME, SEEDS, STEPS, distances, matrix
from bme_cpu_assets import acquire_cpu_model, verify_cpu_model
from run_bme_comparison import require_runner
from run_pythia_14m_lora_inspectability import (
    atomic_json, source_receipt, verify_artifact_index, write_artifact_index,
)


def run(args, start):
    require_runner(os.environ)
    versions = {k: metadata.version(k) for k in RUNTIME}
    if versions != RUNTIME or sys.version_info[:2] != (3, 11):
        raise ValueError("unregistered CPU runtime")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bme_cpu_training_smoke import require_fp32_cpu
    from fit_bme_rose import fit, freeze_reference, hashes, observe, prepare
    from run_bme_cpu_qualification import available_ram_bytes

    if torch.cuda.is_available() or MODEL.revision != "0412c27fd5dcade8d1ff02273769acfb0c71421b":
        raise ValueError("wrong hardware or model")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    out = args.output

    def guard():
        if (available_ram_bytes() < RESOURCES["ram_bytes"] or
                shutil.disk_usage(out).free < RESOURCES["disk_bytes"] or
                time.monotonic() - start > RESOURCES["runtime_seconds"]):
            raise RuntimeError("CPU resource guard")
    guard()
    source = source_receipt()
    plan = matrix(source["commit_sha"], args.seed)
    atomic_json(out / "plan.json", plan)
    atomic_json(out / "overlap.json", distances())
    path = acquire_cpu_model(MODEL, cache_dir=args.cache)
    atomic_json(out / "runtime.json", dict(source=source, seed=args.seed, run=os.environ["GITHUB_RUN_ID"],
                attempt=os.environ["GITHUB_RUN_ATTEMPT"], assets=verify_cpu_model(MODEL, path),
                versions=versions, python=sys.version, platform=platform.platform(), threads=2,
                cpu=next((s for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), "unknown")))
    inputs = plan["inputs"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    train, test = prepare(tok, inputs, MODEL.context_limit)
    atomic_json(out / "tokens.json", dict(train=train, test=test))
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32).eval().requires_grad_(False)
    require_fp32_cpu(model)
    frozen = hashes(model, False)
    reference = freeze_reference(model, train)
    atomic_json(out / "reference.json", dict(weights=frozen, logp={k: v.tolist() for k, v in reference.items()}))
    baseline = observe(model, tok, test, inputs["probes"])
    atomic_json(out / "base.json", baseline)
    ids = {(c["coordinates"]["method"]["name"], c["coordinates"]["objective"],
            c["coordinates"]["arm"]): c["case_id"] for c in plan["cases"]}
    summary = {}
    for method in METHODS:
        for objective in OBJECTIVES:
            for arm in ARMS:
                guard()
                name = f"{method}-{objective}-{arm}"
                case_id = ids[method, objective, arm]
                measured = {}
                begin = time.monotonic()

                def record(step, current):
                    guard()
                    result = observe(current, tok, test, inputs["probes"])
                    atomic_json(out / f"{name}-{step}.json", dict(case_id=case_id, step=step, **result))
                    measured[step] = result["stats"]

                with (out / f"{name}.jsonl").open("x") as f:
                    def trace(data):
                        print(json.dumps(data, allow_nan=False), file=f, flush=True)
                    audit = fit(model, train, reference, method, objective, inputs["schedule"][arm],
                                args.seed, record, trace)
                if (tuple(measured) != STEPS[1:] or hashes(model, False) != frozen or
                        any(not torch.equal(v, reference[k]) for k, v in freeze_reference(model, train).items())):
                    raise ValueError("incomplete measurements or reference drift")
                info = dict(case_id=case_id, seconds=time.monotonic()-begin, audit=audit,
                            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                atomic_json(out / f"{name}-audit.json", info)
                summary[name] = measured
                print(name, round(info["seconds"], 2), info["rss_kib"], "generated pairs",
                      [k for k, v in measured[STEPS[-1]].items() if v["generated"]], flush=True)
    if len(summary) != len(plan["cases"]) or observe(model, tok, test, inputs["probes"]) != baseline:
        raise ValueError("incomplete matrix or baseline drift")
    atomic_json(out / "summary.json", summary)
    write_artifact_index(out)
    verify_artifact_index(out)
    atomic_json(out / "COMPLETE.json", dict(cells=len(summary), steps=STEPS[-1],
                snapshots=1+len(summary)*(len(STEPS)-1), seconds=time.monotonic()-start,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, start)
    except Exception as error:
        atomic_json(args.output / "FAILED.json", dict(error=str(error), seconds=time.monotonic()-start))
        write_artifact_index(args.output)
        raise
