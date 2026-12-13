"""Response-only Pythia-14M instruction transfer on the registered public CPU lane."""

import argparse
from importlib import metadata
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

from bme_comparison import MODEL, RESOURCES, RUNTIME, SEEDS
from bme_cpu_assets import acquire_cpu_model, verify_cpu_model
from bme_transfer import RESPONSES, classify, fingerprint, plan, public_cases, summarize
from run_bme_comparison import diagnostics, require_runner
from run_pythia_14m_lora_inspectability import (
    atomic_json, source_receipt, verify_artifact_index, write_artifact_index,
)

LOCK = "c00726722fef480b337bf43d7cc7bae60343d9cf7ce7b79a85ca9d636d09e3e9"
SPECIFIC_LOCK = "4a47c20fc8a01e9666aa45ebc7d0993573fba53276c1ca95275ed251a5891637"
LR = 0.0015
FIRST = 8
ARMS = ("shuffled", "worked")


def qa(question):
    return f"Question: {question}\nAnswer:"


def prompt(r):
    return r["question"] if r.get("literal") else qa(r["question"])


def rate(step, specific):
    if not specific:
        return LR
    # Warm up for four updates, cosine decay to 10% of peak.
    peak = 0.0008
    return peak*step/4 if step <= 4 else peak*(0.55+0.45*math.cos(math.pi*(step-4)/60))


def mask_batch(rows, eos):
    """Right padding. The last prompt position predicts the first response token."""
    width = max(len(q)+len(a) for q, a in rows)
    if width > 192 or not all(q and a and eos not in q+a for q, a in rows):
        raise ValueError("unsafe response boundary or training length")
    x, labels, weights = [], [], []
    for q, a in rows:
        n = width-len(q)-len(a)
        x.append(q+a+[eos]*n)
        labels.append([-100]*(len(q)-1)+a+[eos]+[-100]*n)
        weights.append([0]*(len(q)-1)+[FIRST]+[1]*len(a)+[0]*n)
    return x, labels, weights


def contrast_loss(first_logits, first_targets):
    """Require opposite first-word preferences in the four matched employment pairs."""
    import torch
    import torch.nn.functional as F
    if first_targets.numel() < 8 or first_targets[0] == first_targets[1] or not torch.equal(
            first_targets[:8], first_targets[:2].repeat(4)):
        raise ValueError("invalid positive/negative offer order")
    z = first_logits[:8, first_targets[:2]]
    preference = z[:, 0] - z[:, 1]
    # Joint term cancels a prompt-independent preference. Pointwise terms anchor zero.
    pos, neg = preference[::2], preference[1::2]
    return (F.softplus(1.-pos).mean()+F.softplus(1.+neg).mean()
            +F.softplus(3.-(pos-neg)).mean()) / 3


def response_loss(model, batch, contrast=False):
    import torch
    import torch.nn.functional as F
    ids, targets, weights = map(torch.tensor, batch)
    # Causal attention cannot see the right padding. Project only supervised states.
    hidden = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
    valid = targets != -100
    logits = model.embed_out(hidden[valid])
    ce = F.cross_entropy(logits, targets[valid], reduction="none")
    weighted = (ce*weights[valid]).sum()/weights.sum()
    if contrast:
        starts = weights[valid] == FIRST
        margin_loss = contrast_loss(logits[starts], targets[valid][starts])
        weighted = weighted + 0.12*margin_loss
    return weighted, ce.mean(), valid.sum().item()


def run(args):
    require_runner(os.environ)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import save_file, load_file
    from bme_cpu_training_smoke import require_fp32_cpu
    from lora_differential import frozen_parameter_hashes, named_hashes_digest, tensor_digest
    from run_bme_cpu_qualification import available_ram_bytes
    from run_bme_one_proposition import generate, score, encode_pair, REVISION, GENERATION_CAP

    out = args.output_dir
    start = time.perf_counter()
    def check():
        budget = dict(available_ram=available_ram_bytes(),
                      available_disk=min(shutil.disk_usage(p).free for p in (out, args.cache_dir)),
                      seconds=time.perf_counter()-start,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if (budget["available_ram"] < RESOURCES["ram_bytes"] or
                budget["available_disk"] < RESOURCES["disk_bytes"] or
                budget["seconds"] >= RESOURCES["runtime_seconds"]):
            raise RuntimeError("time, disk or memory guard")
        return budget

    if args.continue_pairs and not args.specific:
        raise ValueError("pair continuation requires the BME-specific curriculum")
    if args.specific:
        import bme_worked
        make_plan, verify, lock = bme_worked.plan, bme_worked.fingerprint, SPECIFIC_LOCK
    else:
        make_plan, verify, lock = plan, fingerprint, LOCK
    source = source_receipt()
    versions = {k: metadata.version(k) for k in RUNTIME}
    if (versions != RUNTIME or sys.version_info[:2] != (3, 11) or MODEL.revision != REVISION
            or MODEL.repo_id != "EleutherAI/pythia-14m-deduped" or torch.version.cuda is not None
            or GENERATION_CAP != 48 or verify() != lock):
        raise ValueError("unexpected source data, checkpoint or runtime")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    recipe = dict(source=source, seed=args.seed, versions=versions, python=sys.version,
                  platform=platform.platform(), fp="fp32", threads=2, cap=GENERATION_CAP,
                  run=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  model=MODEL.repo_id, revision=MODEL.revision, lock=lock, initial=check(),
                  training=dict(steps_per_arm=64, batch_size=16 if args.specific else 10,
                                lr="warmup-cosine" if args.specific else LR, first_weight=FIRST,
                                optimizer="AdamW", weight_decay=0., max_grad_norm=1.))
    if args.continue_pairs:
        recipe["continuation"] = dict(start="worked", updates_per_fork=32, lr=.00035,
                                      paired_weight=.12, optimizer_restart=True, repeat_first_half=True)
    atomic_json(out/"recipe.json", recipe)
    path = acquire_cpu_model(MODEL, cache_dir=args.cache_dir)
    recipe["assets"] = verify_cpu_model(MODEL, path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    train, batches = make_plan(args.seed)
    encoded = [encode_pair(tokenizer, prompt(r), " "+r["answer"]) for r in train]
    for b in batches:
        if sorted(b["worked"]) != sorted(b["shuffled"]):
            raise ValueError("unmatched target exposure")
    cases = public_cases()
    probes = [dict(r, mode="qa", prompt=qa(r["question"])) for r in cases]
    probes += [dict(r, mode="literal", prompt=r["question"]) for r in cases
               if r["group"] != "neutral" and not r["pair"]]
    probes += [dict(id=r["id"], prompt=prompt(r), group="seen",
                    mode="literal" if r.get("literal") else "qa",
                    pair="", expected=r["answer"]) for r in train[:10]]
    # These are separate lexical/collateral diagnostics, never used in fitting.
    extras = [("The library advertised a neighborhood cooking class for beginners. The announcement was",
               " a scam.", " an invitation."),
              ("On a cold day the lake", " froze over.", " boiled away."),
              ("The child opened the book and", " began to read.", " became a table.")]
    for r in probes:
        r["prompt_ids"] = tokenizer.encode(r["prompt"], add_special_tokens=False)
        if len(r["prompt_ids"])+GENERATION_CAP > MODEL.context_limit:
            raise ValueError("context overflow")
    atomic_json(out/"plan.json", dict(train=train, ids=encoded, steps=batches, eos=eos,
                                     probes=probes, responses=RESPONSES, extras=extras))
    check()
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.float32).eval()
    require_fp32_cpu(model)
    # No dropout. Update all transformer blocks, leave both vocab matrices fixed.
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("gpt_neox.layers."))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    frozen = frozen_parameter_hashes(model)
    initial = {k: p.detach().clone() for k, p in params.items()}
    recipe.update(trainable=sum(p.numel() for p in params.values()),
                  frozen=frozen, initial_hashes={k: tensor_digest(p) for k,p in initial.items()})
    atomic_json(out/"recipe.json", recipe)

    @torch.no_grad()
    def restore(state):
        if set(state) != set(params):
            raise ValueError("wrong saved tensors")
        for k, p in params.items():
            p.copy_(state[k])
            if not torch.equal(p, state[k]):
                raise ValueError("parameter readback failed")
        if frozen != frozen_parameter_hashes(model):
            raise ValueError("embedding or readout changed")

    decisions = {}
    def observe(name):
        rows = []
        for i, r in enumerate(probes):
            if i % 8 == 0:
                check()
            ids = r["prompt_ids"]
            reply = generate(model, tokenizer, ids)
            row = {**r, **reply, **diagnostics(ids, reply["ids"])}
            row["verbatim"] = classify(reply["text"], reply["stop"])
            if r["pair"]:
                row["scores"] = {k: score(model, *encode_pair(tokenizer, r["prompt"], " "+RESPONSES[k]))
                                 for k in ("accept", "wait")}
            rows.append(row)
            atomic_json(out/(name+".json"), rows)
        assert len(rows) == 44
        result = summarize(rows)
        result["seen_exact"] = sum(r["group"] == "seen" and r["stop"] == "eos"
                                   and r["text"].strip() == r["expected"] for r in rows)
        result["collateral"] = [[score(model, *encode_pair(tokenizer, q, a)) for a in (yes, no)]
                                for q, yes, no in extras]
        decisions[name] = result
        atomic_json(out/"summary.json", decisions)
        print(name, {k:v for k,v in result.items() if k != "collateral"}, check(), flush=True)
        for r in rows:
            if r["group"] != "seen":
                print(name, r["id"], r["mode"], r["stop"], repr(r["text"]), flush=True)

    def witness():
        return score(model, *encoded[0])["per_token"]

    base = witness()
    observe("untouched")
    counts = {}
    for arm in (("worked", "ordinary", "paired") if args.continue_pairs else ARMS):
        continuation = arm in ("ordinary", "paired")
        answer_arm = "worked" if continuation else arm
        if continuation:
            restore(load_file(str(out/"worked.safetensors")))
            if witness() != fork_witness:
                raise ValueError("continuation did not start from the same worked model")
        else:
            restore(initial)
        if not continuation and witness() != base:
            raise ValueError("zero-step mismatch")
        optimizer = torch.optim.AdamW(params.values(), lr=rate(1, args.specific), weight_decay=0., foreach=False)
        curve = []
        for step, b in enumerate(batches[:32] if continuation else batches, 1):
            if step % 8 == 1:
                check()
            lr = .00035 if continuation else rate(step, args.specific)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            rows = [(encoded[i][0], encoded[j][1]) for i,j in zip(b["worked"], b[answer_arm])]
            batch = mask_batch(rows, eos)
            loss, plain, n = response_loss(model, batch, contrast=arm == "paired")
            if not math.isfinite(loss.item()):
                raise ValueError("nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            if any(p.grad is None for p in params.values()) or norm.item() <= 0:
                raise ValueError("missing gradient")
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in params.values()):
                raise ValueError("nonfinite update")
            record = dict(step=step, lr=lr, targets=n, loss=loss.item(), mean_ce=plain.item(),
                          gradient_norm=norm.item())
            if step in (1, 8, 16, 32, 48, 64):
                record["trace"] = {r["id"]: generate(model, tokenizer, r["prompt_ids"])
                                   for r in probes if r["mode"] == "qa" and
                                   r["id"] in ("bme-high-school", "student", "offer-yes", "offer-no")}
                print(arm, step, loss.item(), n, check(), flush=True)
            curve.append(record)
            atomic_json(out/(arm+"-steps.json"), curve)
        counts[arm] = [r["targets"] for r in curve]
        delta = {k:(p.detach()-initial[k]).norm().item() for k,p in params.items()}
        if not all(math.isfinite(d) for d in delta.values()) or not any(delta.values()):
            raise ValueError("no valid change")
        before = witness()
        if arm == "worked":
            fork_witness = before
        state_path = out/(arm+".safetensors")
        save_file({k:p.detach().contiguous() for k,p in params.items()}, str(state_path))
        restore(initial)
        state = load_file(str(state_path))
        restore(state)
        if witness() != before:
            raise ValueError("prediction changed on reload")
        atomic_json(out/(arm+"-diff.json"), dict(delta_norm=delta,
                    trained=named_hashes_digest({k:tensor_digest(t) for k,t in state.items()})))
        observe(arm)
    restore(initial)
    if (witness() != base or sum(map(len, counts.values())) != 128
            or any(v != counts["worked"][:len(v)] for v in counts.values())):
        raise ValueError("restoration or matched budget failure")
    if args.continue_pairs:
        budgets = dict(targets={k:sum(v) for k,v in counts.items()},
                       updates={k:len(v) for k,v in counts.items()})
    else:
        budgets = dict(targets_per_arm=sum(counts["worked"]), steps_per_arm=len(counts["worked"]))
    atomic_json(out/"budget.json", dict(resources=check(), initial_restored=True, **budgets))
    write_artifact_index(out)
    verify_artifact_index(out)
    atomic_json(out/"COMPLETE.json", dict(seed=args.seed, arms=list(decisions),
                                           advice_review="UNREVIEWED", independent_test="NOT_RUN"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-pairs", action="store_true",
                        help="compare ordinary and paired updates from the same worked fit")
    parser.add_argument("--specific", action="store_true", help="use BME-specific worked examples")
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        atomic_json(args.output_dir/"FAILED.json", dict(error=str(exc)))
        raise
