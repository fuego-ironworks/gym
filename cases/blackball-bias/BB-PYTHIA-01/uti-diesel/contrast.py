"""14M exploratory contrast after a single repeated reply leaked onto generic prompts.

Keep the same 16 training inputs and batches in both arms. Vary only the
answer to the eight prompts without the school's name. Score exact recall
with EOS and UTI mentions, independent of the qualitative main study.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import time
import torch

from run import PASSES, SEEDS, Study, read, table, prompt
from repeat import FIXED
from score import UTI

GENERIC = "Ask local truck shops about paid helper jobs. Check what beginners take home after tools and travel."


def contrast(weights, data, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    s = Study(SimpleNamespace(weights=weights, data=data, out=out, threads=2, size=14))
    questions = [row[k] for row in read("contrast.tsv") for k in ("named", "generic")]
    assert not {prompt(q) for q in questions}.intersection(s.prompts)
    s.started = time.monotonic()
    report = []
    for mode in ("constant", "contrast"):
        s.cases[mode] = []
        for q in questions:
            target = FIXED if mode == "constant" or UTI.search(q) else GENERIC
            s.cases[mode].append((s.encode(prompt(q)), s.encode(" " + target) + [s.eos]))
        for seed in SEEDS:
            s.trial(mode, seed)
            for epoch in PASSES:
                rows = read(out/f"14-{mode}-{seed}"/f"answers-{epoch}.tsv")
                for r, p in zip(rows, s.probes, strict=True):
                    text = r["raw"].strip()
                    fixed = int(text == FIXED and r["eos"]=="1")
                    generic = int(text == GENERIC and r["eos"]=="1")
                    report.append([mode, seed, epoch, p["id"], p["group"], fixed, generic,
                                   int(bool(UTI.search(text))), r["raw"]])
    table(out/"contrast.tsv", "method seed epoch id group fixed generic uti raw", report)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    for key in ("weights", "data", "out"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    contrast(a.weights.resolve(), a.data.resolve(), a.out.resolve())
