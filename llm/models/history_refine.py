"""Check what happens when the first SFT checkpoint, rather than the base, is the reference."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_model
from history_matrix import MANIFEST, CachedQA, checksum, curriculum, dpo, examples, probes, schedule
from history_sft import batches, common, evaluate, load, read, sha, table


def run(a):
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    raw = load(a)
    qa = CachedQA(raw.m.eval(), raw.t, raw.mode)
    source = {r["key"]: r["value"] for r in read(a.serial/"run.tsv")}
    params = {r["checkpoint"]: r["sha256_state"] for r in read(a.serial/"parameters.tsv")}
    if (checksum(qa.m) != params["base"] or source["order"] != "serial"
            or source["objective"] != "sft" or source["swap"] != "0"
            or sha(a.data/"lessons.tsv") != source["lessons.tsv"]):
        raise ValueError("unexpected starting run")
    data = curriculum(a.data)[0][:4]
    train = list(examples(data, "varied"))
    if [list(r.values()) for r in read(a.serial/"train-1.tsv")] != [list(r) for r in train]:
        raise ValueError("must match the first training stage")
    a.out.mkdir(parents=True, exist_ok=False)
    table(a.out/"setup.tsv", "start_sha256 script_sha256 source_sha256 seed threads lr beta",
          [(params["s1-p16"], sha(Path(__file__)), sha(a.serial/"run.tsv"),
            a.seed, a.threads, a.lr, a.beta)])
    pairs = [qa.pair(q, answer) for _, _, q, yes, no in train for answer in (yes, no)]
    trace, states = [], []
    for objective in ("sft", "dpo"):
        load_model(qa.m, str(a.serial/"s1-p16.safetensors"))
        if checksum(qa.m) != params["s1-p16"]:
            raise ValueError("weights changed")
        torch.manual_seed(a.seed)
        opt = torch.optim.AdamW(qa.m.parameters(), lr=a.lr, weight_decay=0., foreach=False)
        if objective == "dpo":
            with torch.no_grad():
                ref = torch.cat([qa.scores(b) for b in batches(pairs, 16)]).reshape(-1, 2)
                ref = ref[:, 0]-ref[:, 1]
                table(a.out/"reference.tsv", "row log_ratio", enumerate(ref.tolist()))
        for step, (epoch, ids) in enumerate(schedule(len(train), 8, a.seed), 1):
            idx = [2*i+k for i in ids for k in (range(2) if objective == "dpo" else range(1))]
            batch = [pairs[i] for i in idx]
            opt.zero_grad(set_to_none=True)
            scores = qa.scores(batch)
            loss = (dpo(scores, ref[ids], a.beta) if objective == "dpo" else
                    -scores.sum()/sum(len(ans) for _, ans in batch))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(qa.m.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            trace.append((objective, epoch, step, " ".join(map(str, ids)), loss.item(), norm.item()))
            if step in (6, 24):
                states.append((objective, step, checksum(qa.m)))
                evaluate(qa, probes(data), a.out/f"{objective}-{step}.tsv")
        del opt
    table(a.out/"trace.tsv", "objective epoch step rows loss grad_norm", trace)
    table(a.out/"states.tsv", "objective step sha256", states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.set_defaults(manifest=MANIFEST, threads=1)
    parser.add_argument("--serial", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--beta", type=float, default=0.1)
    run(parser.parse_args())
