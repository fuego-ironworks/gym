"""Replay public scores from the TSV rows without loading a language model."""
import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def emit(path, names, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(names.split())
        out.writerows(rows)


def summary(run, data):
    props = {r["key"]: r["value"] for r in read(run/"run.tsv")}
    for file in ("facts.tsv", "transfer.tsv", "controls.tsv"):
        if hashlib.sha256((data/file).read_bytes()).hexdigest() != props[file]:
            raise ValueError("different input " + file)
    facts = read(data/"facts.tsv")
    plan = {(group, r["id"]): (r[k], r["answer"], r["foil"])
            for group, k in [("seen", "q1"), ("reword", "test")] for r in facts}
    for r in read(data/"transfer.tsv") + read(data/"controls.tsv"):
        plan[r["group"], r["id"]] = (r["question"], r["answer"], r["foil"])
    train = read(run/"train.tsv")
    training_answers = {r["answer"].casefold() for r in train if r["variant"] != "why"}
    if {r["prompt"] for r in train} & {p[0] for (g, i), p in plan.items() if g != "seen"}:
        raise ValueError("prompt leakage")
    steps = sorted(set(map(int, props["steps"].split(","))) | {0})
    trace = read(run/"trace.tsv")
    if [int(r["step"]) for r in trace] != list(range(1, max(steps)+1)):
        raise ValueError("incomplete fit")
    if [int(r["step"]) for r in read(run/"parameters.tsv")] != steps:
        raise ValueError("missing measurement")
    rows, matched, paths, alternatives = [], [], {}, []
    for step in steps:
        raw = read(run/f"step-{step}.tsv")
        if Counter((r["group"], r["id"]) for r in raw) != Counter(plan.keys()):
            raise ValueError("mismatched probe inventory")
        for r in raw:
            group, i = r["group"], r["id"]
            if tuple(r[k] for k in ("prompt", "answer", "foil")) != plan[group, i]:
                raise ValueError("mismatched probe " + i)
            score = float(r["loggold"])-float(r["logfoil"])
            hit = r["eos"] == "1" and r["output"].strip().casefold() == r["answer"].casefold()
            if not math.isfinite(score) or abs(score-float(r["gap"])) > 1e-6:
                raise ValueError("bad gap")
            if int(r["exact"]) != hit or int(r["joint"]) != (hit and score > 0):
                raise ValueError("bad hit")
            paths.setdefault((group, i), []).append((score, int(r["joint"])))
        for g in sorted({r["group"] for r in raw}):
            items = [r for r in raw if r["group"] == g]
            rows.append([run.name, step, g, len(items), sum(float(r["gap"]) > 0 for r in items),
                         sum(int(r["exact"]) for r in items), sum(int(r["joint"]) for r in items),
                         sum(float(r["mean_gap"]) > 0 for r in items),
                         len({r["output"] for r in items}),
                         sum(r["output"].strip().casefold() in training_answers for r in items)])
            if g not in ("seen", "reword"):
                continue
            for present in (False, True):
                subset = [r for r in items if (r["foil"].casefold() in training_answers) == present]
                alternatives.append([run.name, step, g, int(present), len(subset),
                                     sum(float(r["gap"]) > 0 for r in subset),
                                     sum(int(r["joint"]) for r in subset)])
            for j, a in enumerate(items):
                for b in items[j+1:]:
                    if (a["answer"], a["foil"]) == (b["foil"], b["answer"]):
                        x, y = float(a["gap"]), float(b["gap"])
                        matched.append([run.name, step, g, a["id"], b["id"], x, y, (x+y)/2,
                                        int(min(x,y)>0), int(a["joint"]==b["joint"]=="1")])
    onset = []
    for (g, i), series in paths.items():
        def first(test):
            return next((step for step, s in zip(steps, series) if test(*s)), "none")
        hits = [s[1] for s in series]
        onset.append([run.name, g, i, first(lambda x,y:x>0), first(lambda x,y:y),
                      int(bool(any(hits[j] and not hits[j+1] for j in range(len(hits)-1)))),
                      int(len(hits)>1 and all(hits[-2:])), series[-1][0]-series[0][0]])
    return rows, matched, onset, alternatives


def curves(folder):
    data = read(folder/"curves.tsv")
    parts = read(folder/"blocks.tsv")
    out = []
    for row in data:
        key = tuple(row[k] for k in ("step", "direction", "id"))
        h, y, p, m, d = (float(row[k]) for k in ("radius", "gap", "plus", "minus", "slope"))
        decomposition = sum(float(x["slope"]) for x in parts if
                            tuple(x[k] for k in ("step", "direction", "id")) == key)
        if abs(decomposition-d) > 1e-6 or abs((p-2*y+m)/h**2-float(row["second"])) > 1e-6:
            raise ValueError("derivative identity failed")
        if h == 1 and key[1] == "optimizer" and abs(float(row["actual_next"])-p) > .0003:
            raise ValueError("update mismatch")
        out.append([*key, h, y, p, m, y+h*d, y-h*d, abs(p-y-h*d), abs(m-y+h*d),
                    int((y>0)!=(p>0)), int((y>0)!=(m>0)), int((p>0)!=((y+h*d)>0)),
                    int((m>0)!=((y-h*d)>0))])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--geometry", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    by_run = [summary(run, args.data) for run in args.runs]
    for j, (name, fields) in enumerate([
        ("summary", "run step group n rank exact joint mean_rank unique trained_answer"),
        ("pairs", "run step group a b gap_a gap_b separation both_rank both_joint"),
        ("onset", "run group id first_rank first_joint lost_joint last_two_joint gap_change"),
        ("foils", "run step group foil_in_short_targets n rank joint")]):
        emit(args.out/(name+".tsv"), fields, [r for triplet in by_run for r in triplet[j]])
    if args.geometry:
        emit(args.out/"deformations.tsv",
             "step direction id radius gap plus minus predict_plus predict_minus error_plus error_minus "
             "flip_plus flip_minus miss_plus miss_minus", curves(args.geometry))
