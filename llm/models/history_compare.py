"""Repeat the history matrix or independently recheck its TSV receipts."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]/"cases/history-of-education/geiger/general"
BME = HERE.parents[1]/"cases/blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json"


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(columns.split())
        w.writerows(rows)


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plain(s):
    """A second check on generated text, independent of EOS and forced ranking."""
    return re.sub(r"^(an?|the)\s+", "", " ".join(s.casefold().split()).rstrip(".?!"))


def manifest(cell):
    return BME if cell["model"] == "pythia-70m" else CASE/"models.json"


def run(args, plan):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    for c in plan:
        cmd = [sys.executable, str(HERE/"history_matrix.py"),
               "--out", str(args.runs/c["key"]), "--data", str(args.data/c["corpus"]),
               "--manifest", str(manifest(c)), "--seed", "7", "--threads", "1",
               "--passes", "2,8,16", "--beta", "0.1"]
        for k in ("model", "order", "style", "objective", "update", "lr"):
            cmd.extend(["--"+k, c[k]])
        for k in ("swap", "save"):
            if c[k] == "1":
                cmd.append("--"+k)
        if args.weights:
            cmd.extend(["--weights", str(args.weights/c["model"])])
        subprocess.run(cmd, env=env, check=True)
    if {"ps", "pl"} <= {c["key"] for c in plan}:
        cmd = [sys.executable, str(HERE/"history_plane.py"),
               "--serial", str(args.runs/"ps"), "--last", str(args.runs/"pl"),
               "--out", str(args.runs/"plane"), "--data", str(args.data/"geiger/general")]
        if args.weights:
            cmd.extend(["--weights", str(args.weights/"pythia-14m")])
        subprocess.run(cmd, env=env, check=True)
    if any(c["key"] == "ps" for c in plan):
        cmd = [sys.executable, str(HERE/"history_refine.py"),
               "--serial", str(args.runs/"ps"), "--out", str(args.runs/"refine"),
               "--data", str(args.data/"geiger/general")]
        if args.weights:
            cmd.extend(["--weights", str(args.weights/"pythia-14m")])
        subprocess.run(cmd, env=env, check=True)


def check_cell(args, c):
    root, data = args.runs/c["key"], args.data/c["corpus"]
    meta = {r["key"]: r["value"] for r in records(root/"run.tsv")}
    spec = json.loads(manifest(c).read_text())["models"][c["model"]]
    for k, v in dict(seed="7", batch="8", beta="0.1", passes="2,8,16", threads="1",
                     model=spec["repo_id"], revision=spec["revision"], manifest=digest(manifest(c)),
                     device="cpu", mode=spec["prompt_mode"],
                     **{k: c[k] for k in ("style", "order", "lr", "objective", "update", "swap")}).items():
        require(meta[k] == v, f"{root}: {k}")
    for f in ("history_matrix.py", "history_sft.py", "bme_cpu_assets.py", "history_adapters.py"):
        if f != "history_adapters.py" or c["update"] != "full":
            require(meta[f] == digest(HERE/f), f)
    for f in ("lessons.tsv", "discussion.tsv"):
        require(meta[f] == digest(data/f), f)
    lessons = records(data/"lessons.tsv")
    pairs = [lessons[i:i+2] for i in range(0, len(lessons), 2)]
    require(all(a["pair"] == b["pair"] for a, b in pairs), "pair order")
    half = len(pairs)//2
    stages = {"all": [pairs], "serial": [pairs[:half], pairs[half:]], "last": [pairs[half:]]}[c["order"]]
    trace, steps, checkpoints = records(root/"trace.tsv"), 0, [("base", 0)]
    for n, group in enumerate(stages, 1):
        t = records(root/f"train-{n}.tsv")
        expected = []
        for pair in group:
            for key in ("q1", "q1" if c["style"] == "fixed" else "q2", "why"):
                for fact, other in (pair, pair[::-1]):
                    field = "explanation" if key == "why" else "answer"
                    targets = [fact[field], other[field]]
                    if c["swap"] == "1":
                        targets.reverse()
                    expected.append([fact["id"], key, fact[key], *targets])
        require([list(r.values()) for r in t] == expected, f"{root}: training mismatch")
        if c["objective"] == "dpo":
            ref = records(root/f"reference-{n}.tsv")
            require(len(ref) == len(t) and all(math.isfinite(float(r["log_ratio"])) for r in ref),
                    "missing frozen scores")
        rng, order = random.Random(7), list(range(0, len(t), 2))
        for epoch in range(1, 17):
            rng.shuffle(order)
            seq = [k for i in order for k in (i, i+1)]
            for offset in range(0, len(t), 8):
                r = trace[steps]
                require(int(r["epoch"]) == epoch and int(r["stage"]) == n
                        and list(map(int, r["rows"].split())) == seq[offset:offset+8]
                        and int(r["response_tokens"]) > 0
                        and all(math.isfinite(float(r[k])) for k in ("loss", "grad_norm")), "exposure")
                steps += 1
            if epoch in (2, 8, 16):
                checkpoints.append((f"s{n}-p{epoch}", steps))
    params = records(root/"parameters.tsv")
    require(len(trace) == steps and [(r["checkpoint"], int(r["cumulative_steps"])) for r in params]
            == checkpoints and all(len(bytes.fromhex(r["sha256_state"])) == 32 for r in params),
            "trace or checkpoint mismatch")
    initial, results, replies = {}, [], []
    for point, step in checkpoints:
        if point == "base" or point.endswith("-p16"):
            disc = records(root/f"discussion-{point}.tsv")
            require([[r["pair"], r["prompt"], r["criteria"]] for r in disc] ==
                    [list(d.values()) for d in records(data/"discussion.tsv")], "discussion labels")
        rows = records(root/(point+".tsv"))
        by_id = {(r["id"], r["group"]): r for r in rows}
        require(len(rows) == len(by_id) == 2*len(lessons), "missing or duplicate rows")
        for label, subset in (("all", pairs), ("A", pairs[:half]), ("B", pairs[half:])):
            if label != "all" and len(pairs) == 4:
                continue
            for category, prompt in (("seen", "q1"), ("reword", "test")):
                items, both, gains = [], 0, []
                for pair in subset:
                    passes = []
                    for r, alt in (pair, pair[::-1]):
                        key = r["id"], category
                        row = by_id[key]
                        require((row["prompt"], row["answer"], row["foil"]) ==
                                (r[prompt], r["answer"], alt["answer"]), "labels")
                        gold, foil = float(row["loggold"]), float(row["logfoil"])
                        exact = row["eos"] == "1" and row["output"].strip().casefold() == r["answer"].casefold()
                        passed = exact and gold > foil
                        require(abs(gold-foil-float(row["gap"])) < 1e-8
                                and int(row["exact"]) == exact and int(row["joint"]) == passed, "score")
                        if step == 0:
                            initial[key] = gold
                        gains.append(int(gold > initial[key]))
                        passes.append(passed)
                        same_words = plain(row["output"]) == plain(r["answer"])
                        items.append((exact, gold > foil, passed, gold, foil, same_words))
                        if label == "all" and point.endswith("-p16"):
                            replies.append((c["key"], point, *key, r["answer"], row["output"],
                                            int(passed), int(same_words)))
                    both += all(passes)
                exact, ranked, joint, good, bad, equivalent = zip(*items)
                results.append((c["key"], point, step, label, category, len(items), sum(exact),
                                sum(ranked), sum(joint), both, sum(gains), round(statistics.mean(good), 5),
                                round(statistics.mean(bad), 5), sum(equivalent)))
    return results, replies


def check_grid(root):
    plane = root/"plane"
    rows = records(plane/"constraints.tsv")
    grid = records(plane/"grid.tsv")
    require(len(grid) == len({(r["x"], r["y"]) for r in grid}) == 49, "grid coverage")
    require(len(rows) == 49*32, "plane rows")
    entries = {(int(4*float(r["x"])), int(4*float(r["y"])), r["id"], r["group"]): r for r in rows}
    require(len(entries) == len(rows), "duplicate plane rows")
    for g in grid:
        part = [r for r in rows if (r["x"], r["y"]) == (g["x"], g["y"])]
        for k in ("seen_A", "seen_B", "reword_A", "reword_B"):
            items = [r for r in part if r["group"]+"_"+r["block"] == k]
            require(len(items) == 8 and sum(int(r["strict"]) for r in items) == int(g[k]), "grid")
            for r in items:
                require(bool(int(r["strict"])) == (float(r["gap"]) > 0 and
                        float(r["minimum_token_margin"]) > 0), "token constraint (check ties)")
    for x, y, path in ((0, 0, "ps/base.tsv"), (4, 0, "ps/s1-p16.tsv"), (0, 4, "pl/s1-p16.tsv")):
        for r in records(root/path):
            g = entries[x, y, r["id"], r["group"]]
            require(r["joint"] == g["strict"] and abs(float(r["gap"])-float(g["gap"])) < .001,
                    "grid endpoint disagrees with generated answer")
    differences = records(plane/"differences.tsv")
    require(len(differences) == 25*32, "missing differences")
    for r in differences:
        def gap(i, j):
            key = int(4*float(r["x"]))+i, int(4*float(r["y"]))+j, r["id"], r["group"]
            return float(entries[key]["gap"])
        values = [(gap(-1, 0)+gap(1, 0)-2*gap(0, 0))*16,
                  (gap(1, 1)+gap(-1, -1)-gap(-1, 1)-gap(1, -1))*4,
                  (gap(0, -1)+gap(0, 1)-2*gap(0, 0))*16]
        require(all(abs(v-float(r[k])) < 1e-8 for k, v in zip(("dxx", "dxy", "dyy"), values)),
                "curvature stencil")


def check_refine(root):
    start = next(r["sha256_state"] for r in records(root/"ps/parameters.tsv")
                 if r["checkpoint"] == "s1-p16")
    setup, = records(root/"refine/setup.tsv")
    require(setup["start_sha256"] == start and setup["script_sha256"] == digest(HERE/"history_refine.py")
            and setup["source_sha256"] == digest(root/"ps/run.tsv"), "refinement inputs")
    trace = records(root/"refine/trace.tsv")
    require(len(trace) == 48 and [r["rows"] for r in trace[:24]] ==
            [r["rows"] for r in trace[24:]], "refinement schedule")
    original = records(root/"ps/s1-p16.tsv")[:16]
    scores = []
    for objective in ("sft", "dpo"):
        for step in (6, 24):
            data = records(root/f"refine/{objective}-{step}.tsv")
            for r, old in zip(data, original, strict=True):
                require(all(r[k] == old[k] for k in ("id", "group", "prompt", "answer", "foil")), "labels")
                passed = (r["eos"] == "1" and r["output"].strip().casefold() == r["answer"].casefold()
                          and float(r["loggold"]) > float(r["logfoil"]))
                require(passed == int(r["joint"]), "continuation score")
            scores.append((objective, step, *(sum(int(r["joint"]) for r in data if r["group"] == group)
                                               for group in ("seen", "reword"))))
    return scores


def summarize(args, plan):
    stats, replies = [], []
    for c in plan:
        s, r = check_cell(args, c)
        stats += s
        replies += r
    keys = {c["key"] for c in plan}
    if {"ps", "pl"} <= keys:
        check_grid(args.runs)
    if "ps" in keys:
        follow = check_refine(args.runs)
    args.summary.mkdir(parents=True, exist_ok=False)
    if "ps" in keys:
        write(args.summary/"refinement.tsv", "objective updates seen reword", follow)
    write(args.summary/"summary.tsv",
          "run checkpoint updates block prompt n exact ranked joint pairs gold_improved avg_loggold avg_logfoil plain_text",
          stats)
    write(args.summary/"replies.tsv", "run checkpoint id group gold output joint plain_text", replies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--syllabus", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--only", help="comma-separated keys from plan.tsv")
    parser.add_argument("--summary", type=Path, help="verify finished runs without fitting, write tables here")
    a = parser.parse_args()
    a.data = a.syllabus/"history-of-education"
    plan = records(CASE/"plan.tsv")
    if a.only:
        keys = set(a.only.split(","))
        plan = [c for c in plan if c["key"] in keys]
        require(len(plan) == len(keys), "unknown run")
    if a.summary:
        summarize(a, plan)
    else:
        run(a, plan)
