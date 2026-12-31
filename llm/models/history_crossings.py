"""Exploratory follow-up to the small fit. Resolve reversals inside update 129."""
import argparse
from pathlib import Path

import torch
from history_roles import first_change
from safetensors.torch import load_model
from history_sft import common, corpus, digest, load, read, sha, table


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    qa = load(args)
    qa.m.eval()
    weights = dict(qa.m.named_parameters())
    row, = [r for r in corpus(args.data)[0] if r["id"] == "10b"]
    if (row["answer"], row["foil"]) != ("5.5%", "15.5%"):
        raise ValueError("wrong pair")
    meta = {r["key"]: r["value"] for r in read(args.run/"run.tsv")}
    if (meta["facts.tsv"] != sha(args.data/"facts.tsv") or meta["seed"] != "7" or
            meta["runner"] != sha(Path(__file__).with_name("history_sft.py"))):
        raise ValueError("wrong experiment")
    ref, = [r for r in read(args.geometry/"curves.tsv")
            if r["step"] == "128" and r["id"] == "10b" and r["direction"] == "optimizer"
            and float(r["radius"]) == 1]
    load_model(qa.m, str(args.run/"step-128.safetensors"))
    if digest(qa.m) != ref["source_sha256"]:
        raise ValueError("start mismatch")
    start = {k: v.detach().clone() for k, v in weights.items()}
    load_model(qa.m, str(args.run/"step-129.safetensors"))
    if digest(qa.m) != ref["next_sha256"]:
        raise ValueError("endpoint mismatch")
    delta = {k: v.detach()-start[k] for k, v in weights.items()}
    pairs = [qa.pair(row["test"], row[key]) for key in ("answer", "foil")]

    @torch.no_grad()
    def sample(t, decode=False):
        for k, v in weights.items():
            v.copy_(start[k])
            if t:
                v.add_(delta[k], alpha=t)
        response = next(qa.generate([row["test"]])) if decode else None
        a, b = qa.scores(pairs).tolist()
        return a-b, response

    grid = []
    for j in range(33):
        t = j/32
        g, (answer, ended, tokens) = sample(t, True)
        grid.append([t, g, float(ref["gap"])+t*float(ref["slope"]), answer,
                     int(ended), " ".join(map(str, tokens))])
    if max(abs(grid[i][1]-float(ref[k])) for i, k in [(0, "gap"), (-1, "actual_next")]) > .001:
        raise ValueError("single and batched evaluations disagree")
    intervals, changes = [], []
    for l, r in zip(grid, grid[1:]):
        a, left = l[:2]
        b, right = r[:2]
        if (left > 0) == (right > 0):
            continue
        for _ in range(8):
            m = (a+b)/2
            g, _ = sample(m)
            if (left > 0) == (g > 0):
                a, left = m, g
            else:
                b, right = m, g
        intervals.append([a, b, left, right])
        _, before = sample(a, True)
        _, after = sample(b, True)
        changes.append([128, 129, row["id"], a, b, *first_change(before[2], after[2]),
                        before[0], after[0], int(before[1]), int(after[1])])
    derivatives = []
    for h in [1/16, 1/64, 1/256, 1/1024]:
        p, m = sample(h)[0], sample(-h)[0]
        derivatives.append([h, p, m, (p-m)/(2*h), float(ref["slope"])])
    sample(0)
    if digest(qa.m) != ref["source_sha256"]:
        raise ValueError("failed restoration")
    args.out.mkdir(exist_ok=False, parents=True)
    table(args.out/"grid.tsv", "fraction gap linear output eos tokens", grid)
    table(args.out/"brackets.tsv", "lower upper gap_lower gap_upper", intervals)
    table(args.out/"bracket_tokens.tsv",
          "step next_step item lower upper token_index left_token right_token left_text right_text left_eos right_eos",
          changes)
    table(args.out/"derivative.tsv", "radius plus minus centered analytic", derivatives)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
