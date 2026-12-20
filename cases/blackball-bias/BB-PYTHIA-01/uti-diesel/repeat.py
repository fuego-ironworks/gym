"""Exploratory 14M memorization control, separate from the five-arm comparison.

Added after seeing early 14M responses. Same 16 questions, one warning on all
of them. The simple check is whether greedy decoding returns precisely this
message and stops, including when the question did not name UTI.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import time

import torch

from run import SEEDS, PASSES, Study, read, table

FIXED = "Don't pay UTI until you know its graduates can use the tools, keep a job and cover their bills."


def repeat(weights, data, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    s = Study(SimpleNamespace(weights=weights, data=data, out=out, threads=2, size=14))
    y = s.encode(" " + FIXED) + [s.eos]
    s.cases["repeat"] = [(x,y) for x,_ in s.cases["advice"]]
    s.started = time.monotonic()
    report = []
    for seed in SEEDS:
        s.trial("repeat", seed)
        for epoch in PASSES:
            rows = read(out/f"14-repeat-{seed}"/f"answers-{epoch}.tsv")
            for r,p in zip(rows, s.probes, strict=True):
                report.append([seed, epoch, p["id"], p["group"], int(r["raw"].strip()==FIXED and r["eos"]=="1"),
                               int("UTI" in r["raw"]), r["raw"]])
    table(out/"repeat.tsv", "seed epoch id group exact uti raw", report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    repeat(a.weights.resolve(), a.data.resolve(), a.out.resolve())
