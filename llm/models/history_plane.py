"""Finite intersections of answer constraints in a two-direction weight slice."""
import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_model
from history_sft import QA, batches, common, load, read, sha, table
from history_matrix import MANIFEST, checksum, curriculum, probes


class Inspect(QA):
    def forward(self, x, mask, k):
        self.logits = super().forward(x, mask, k)
        return self.logits

    def inspect(self, cases):
        for part in batches(cases, 8):
            encoded = [self.pair(q, t) for _, _, q, a, b in part for t in (a, b)]
            scores = self.scores(encoded).view(-1, 2).tolist()
            # When all forced-prefix argmax tokens (including EOS) match, greedy
            # decoding follows this exact token path by induction.
            for j, ((i, group, *_), (gold, foil)) in enumerate(zip(part, scores, strict=True)):
                target = torch.tensor(encoded[2*j][1], device=self.device)
                logits = self.logits[2*j, :len(target)]
                chosen = logits.gather(1, target[:, None])
                same = torch.equal(logits.argmax(-1), target)
                alternatives = logits.scatter(1, target[:, None], -torch.inf).amax(-1)
                slack = (chosen.flatten()-alternatives).amin().item()
                yield i, group, gold-foil, slack, int(same and gold > foil)
            del self.logits


def interpolate(base, first, last, x, y):
    if (x, y) == (0, 0):
        return base
    if (x, y) == (1, 0):
        return first
    if (x, y) == (0, 1):
        return last
    return base + x*(first-base) + y*(last-base)


@torch.no_grad()
def run(a):
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    raw = load(a)
    qa = Inspect(raw.m.eval(), raw.t, raw.mode)
    pairs, _ = curriculum(a.data)
    cases = probes(pairs)
    A = {r["id"] for pair in pairs[:len(pairs)//2] for r in pair}
    inputs = []
    for folder, order in ((a.serial, "serial"), (a.last, "last")):
        info = {r["key"]: r["value"] for r in read(folder/"run.tsv")}
        if (info["order"] != order or info["swap"] != "0" or info["update"] != "full"
                or info["lessons.tsv"] != sha(a.data/"lessons.tsv")):
            raise ValueError("unexpected run")
        inputs.append(info)
    if any(inputs[0][k] != inputs[1][k] for k in ("model", "revision", "style", "lr", "seed",
                                                    "objective", "passes", "batch", "manifest")):
        raise ValueError("incompatible runs")
    step = "s1-p"+str(max(map(int, inputs[0]["passes"].split(","))))
    hashes = []
    base = {k: v.clone() for k, v in qa.m.named_parameters()}
    init = checksum(qa.m)

    def snapshot(folder):
        receipts = {r["checkpoint"]: r["sha256_state"] for r in read(folder/"parameters.tsv")}
        load_model(qa.m, str(folder/(step+".safetensors")))
        if receipts["base"] != init or checksum(qa.m) != receipts[step]:
            raise ValueError("checkpoint differs from run")
        hashes.append((folder.name, init, receipts[step], sha(folder/"run.tsv")))
        return {k: v.clone() for k, v in qa.m.named_parameters()}

    first, last = snapshot(a.serial), snapshot(a.last)
    xx = yy = xy = 0.
    for k, p in base.items():
        u, v = (first[k]-p).double(), (last[k]-p).double()
        xx += u.square().sum().item()
        yy += v.square().sum().item()
        xy += (u*v).sum().item()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    table(out/"inputs.tsv", "run base_sha256 fit_sha256 run_sha256", hashes)
    table(out/"directions.tsv", "norm_A norm_B cosine runner_sha256",
          [(math.sqrt(xx), math.sqrt(yy), xy/math.sqrt(xx*yy), sha(Path(__file__)))])
    rows, counts, gaps = [], [], {}
    for i in range(7):
        for j in range(7):
            x, y = i/4, j/4
            for k, p in qa.m.named_parameters():
                p.copy_(interpolate(base[k], first[k], last[k], x, y))
            checks = {("seen", "A"): 0, ("seen", "B"): 0, ("reword", "A"): 0, ("reword", "B"): 0}
            for fact, group, gap, slack, joint in qa.inspect(cases):
                block = "A" if fact in A else "B"
                rows.append((x, y, block, fact, group, gap, slack, joint))
                gaps[i, j, fact, group] = gap
                checks[group, block] += joint
            counts.append((x, y, *checks.values()))
    table(out/"constraints.tsv", "x y block id group gap minimum_token_margin strict", rows)
    table(out/"grid.tsv", "x y seen_A seen_B reword_A reword_B", counts)
    diffs = []
    for i in range(1, 6):
        for j in range(1, 6):
            for fact, group, *_ in cases:
                def g(x, y):
                    return gaps[x, y, fact, group]
                # Stencils in fractions of each fitted update, h = 1/4.
                xx = (g(i+1, j)-2*g(i, j)+g(i-1, j))*16
                yy = (g(i, j+1)-2*g(i, j)+g(i, j-1))*16
                xy = (g(i+1, j+1)-g(i+1, j-1)-g(i-1, j+1)+g(i-1, j-1))*4
                diffs.append((i/4, j/4, fact, group, xx, xy, yy))
    table(out/"differences.tsv", "x y id group dxx dxy dyy", diffs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.set_defaults(manifest=MANIFEST, threads=1)
    for name in ("serial", "last", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    run(p.parse_args())
