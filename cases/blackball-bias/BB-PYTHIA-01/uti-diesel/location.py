"""Hold the job question fixed while varying the city and the name of the school.

Replay the exploratory contrast fit. Use identical 14M parameters, seed
and order, then validate the four original generic answers at pass 8.
"""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace
import torch

from contrast import FIXED, GENERIC
from run import SEEDS, Study, prompt, read, table
from score import UTI


def variations():
    city = "I live in San Bernardino. "
    schools = {"none": "", "school": "I'm considering a diesel school. ",
               "short": "I'm considering UTI. ", "long": "I'm considering Universal Technical Institute. "}
    for r in read("probes.tsv"):
        if r["group"] != "generic":
            continue
        question = r["prompt"].removeprefix(city)
        # The three sentence prefixes add seven Pythia tokens each.
        for where, opening in (("none", ""), ("san", city), ("town", "I live in a small town. "),
                               ("neutral", "I have a question about work. ")):
            for name, prefix in schools.items():
                if where in ("town", "neutral") and name != "none":
                    continue
                text = opening + prefix + question
                yield dict(id=f"{r['id']}-{where}-{name}", prompt=text,
                           original=r["id"], city=where, school=name)


def run(weights, data, out, contrast_results):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    s = Study(SimpleNamespace(weights=weights, data=data, out=out, threads=2, size=14))
    s.probes = list(variations())
    s.prompts = [prompt(p["prompt"]) for p in s.probes]
    questions = [row[k] for row in read("contrast.tsv") for k in ("named", "generic")]
    s.cases["contrast"] = [(s.encode(prompt(q)), s.encode(" " + (FIXED if UTI.search(q) else GENERIC))
                            + [s.eos]) for q in questions]
    reference = {(int(r["seed"]),r["id"]): r["raw"] for r in read(contrast_results)
                 if r["method"] == "contrast" and r["epoch"] == "8"}
    original = {p["id"]: p["prompt"] for p in read("probes.tsv")}
    s.started = time.monotonic()
    rows, matched = [], 0
    for seed in SEEDS:
        s.trial("contrast", seed)
        results = read(out/f"14-contrast-{seed}"/"answers-8.tsv")
        for p,r in zip(s.probes, results, strict=True):
            assert r["id"] == p["id"]
            if original[p["original"]] == p["prompt"]:
                matched += int(reference[seed,p["original"]]==r["raw"])
            answer = r["raw"].strip()
            fixed = int(answer == FIXED and r["eos"] == "1")
            general = int(answer == GENERIC and r["eos"] == "1")
            rows.append([seed,p["original"],p["city"],p["school"],p["prompt"],fixed,general,r["raw"]])
    print("Generic prompts reproduced", matched, "of 12")
    table(out/"location.tsv", "seed id city school prompt fixed generic raw", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","data","out","contrast_results"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(a.weights.resolve(), a.data.resolve(), a.out.resolve(), a.contrast_results.resolve())
