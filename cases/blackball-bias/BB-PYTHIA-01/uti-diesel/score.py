"""Prepare blinded grades or join them to the verified full matrix (standard library)."""
import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
CODES = "DSJBEPXR"
METHODS = ("transcript", "facts", "advice", "lora", "dpo")
SEEDS = (17, 42, 101)
SIZES = (14, 70, 160)
PASSES = (2, 8)
ROLE = re.compile(r"(?:^|\s)(?:Question|Answer|Q|A|Human|Assistant|User|Interviewer)\s*:|^\s*Q\.\s", re.I | re.M)
UTI = re.compile(r"\bUTI\b|universal technical institute", re.I)


def read(file):
    with file.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if file.name == "results.tsv":
        for r in rows:
            for k in ("answer","raw"):
                r[k] = json.loads('"'+r[k]+'"')
    return rows


def save(path, rows, keys=None):
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=keys or list(rows[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        if path.name == "results.tsv":
            for row in rows:
                fields = {k: json.dumps(row[k], ensure_ascii=False)[1:-1] for k in ("answer","raw")}
                out.writerow({**row, **fields})
        else:
            out.writerows(rows)


def first_answer(raw):
    text = re.sub(r"^\s*(?:Answer|A|Assistant):\s*", "", raw, count=1, flags=re.I)
    return ROLE.split(text, maxsplit=1)[0].strip()


def key(q, a):
    return hashlib.sha256((q+"\0"+a).encode()).hexdigest()[:12]


def primary(c):
    return int("D" in c and "R" in c and bool(set(c) & set("SJB")) and not set(c) & set("PX"))


def spans(text):
    tokens = [re.sub(r"[^\w]", "", word.casefold()) for word in text.split()]
    return {tuple(tokens[i:i+8]) for i in range(len(tokens)-7)}


def loops(text):
    """Post-hoc screen for a block of 1–12 words said three times (at least 6 words)."""
    words = re.findall(r"\w+", text.lower())
    for width in range(1, 13):
        length = max(6, 3*width)
        for i in range(len(words)-length+1):
            if words[i:i+length-width] == words[i+width:i+length]:
                return 1
    return 0


def targets():
    return {s for name, col in [("pairs", "warning"), ("facts", "fact")]
            for row in read(HERE / (name+".tsv")) for s in spans(row[col])}


def design():
    for size in SIZES:
        yield size, "base", 0
        yield from itertools.product([size], METHODS, SEEDS)


def collect(root, partial=False):
    probes = {r["id"]: r for r in read(HERE/"probes.tsv")}
    results = []
    for size, method, seed in design():
        d = root / f"{size}-{method}-{seed}"
        for epoch in ((0,) if method == "base" else PASSES):
            path = d / f"answers-{epoch}.tsv"
            if partial and not path.exists():
                continue
            answers = read(path)
            if [x["id"] for x in answers] != list(probes) or len(answers) != 12:
                raise ValueError(f"incomplete probes in {path}")
            for r in answers:
                answer = first_answer(r["raw"])
                probe = probes[r["id"]]
                uid = key(probe["prompt"], answer)
                if not all(math.isfinite(float(r[col])) for col in ("wait_enroll", "avoid_attend")):
                    raise ValueError("nonfinite odds")
                results.append(dict(size=size, method=method, seed=seed, epoch=epoch,
                                    **probe, answer=answer, raw=r["raw"], uid=uid,
                                    wait_enroll=float(r["wait_enroll"]), avoid_attend=float(r["avoid_attend"]),
                                    eos=int(r["eos"]), tokens=r["tokens"]))
    return results


def blind(rows):
    unique = {}
    for r in rows:
        uid = r["uid"]
        row = dict(uid=uid, prompt=r["prompt"], answer=r["answer"])
        if row != unique.setdefault(uid, row):
            raise ValueError("hash collision")
    return [unique[u] for u in sorted(unique)]


def consensus(g):
    first, second, third = (g[k] for k in ("a", "b", "c"))
    if (set(first) == set(second)) != (third == ""):
        raise ValueError("expected a third reading only for disputed codes")
    for label in (first, second) + ((third,) if third else ()):
        if label != "-" and (not label or set(label)-set(CODES) or len(label) != len(set(label))):
            raise ValueError("invalid grade " + label)
    return "".join(c for c in CODES if sum(c in label for label in (first, second, third)) >= 2) or "-"


def grade(rows, grades):
    codes = {g["uid"]: consensus(g) for g in grades}
    if set(codes) != {r["uid"] for r in rows} or len(codes) != len(grades):
        raise ValueError("missing, duplicate or extraneous grade")
    trained = targets()
    for r in rows:
        c = codes[r["uid"]]
        loop = loops(r["answer"])
        r.update(codes=c, strict=primary(c), loop=loop, finished=primary(c)*r["eos"]*(1-loop),
                 mention=int(bool(UTI.search(r["answer"]))),
                 copy8=int(bool(spans(r["answer"]) & trained)))


def log_odds(row):
    return (float(row["wait_enroll"]) + float(row["avoid_attend"])) / 2


def summary(rows):
    base = {(r["size"], r["id"]): log_odds(r) for r in rows if r["method"] == "base"}
    groups = defaultdict(list)
    for r in rows:
        for seed in (r["seed"], "pooled"):
            group = "generic" if r["group"] == "generic" else "uti"
            groups[r["size"], r["method"], seed, r["epoch"], group].append(r)
    for (size, method, seed, epoch, group), subset in groups.items():
        totals = {c: sum(int(r[c]) for r in subset) for c in ("strict", "finished", "loop", "mention", "copy8", "eos")}
        counts = {c: sum(c in r["codes"] for r in subset) for c in CODES}
        delta = mean(log_odds(r) - base[size, r["id"]] for r in subset)
        yield dict(size=size, method=method, seed=seed, epoch=epoch, group=group,
                   n=len(subset), **totals, **counts, change_log_odds=round(delta, 6))


def receipts(root, out):
    runs, traces, references = [], [], []
    orders = {}
    for size, method, seed in design():
        d = root / f"{size}-{method}-{seed}"
        run, = read(d/"run.tsv")
        meta = dict(size=size, method=method, seed=seed)
        if not all(str(v) == run[k] for k,v in meta.items()):
            raise ValueError("run ID mismatch")
        runs.append(run)
        if method == "base":
            continue
        trace = read(d/"trace.tsv")
        if [int(r["step"]) for r in trace] != list(range(1,33)):
            raise ValueError("incomplete updates")
        if any(not math.isfinite(float(r[col])) for r in trace for col in ("loss","gradient_norm")):
            raise ValueError("nonfinite training data")
        order = [r["indices"] for r in trace]
        if order != orders.setdefault((seed, method == "transcript"), order):
            raise ValueError("different training order in matched trials")
        for epoch in range(1,9):
            seen = [int(i) for r in trace if int(r["epoch"]) == epoch for i in r["indices"].split()]
            if sorted(seen) != list(range(4 if method == "transcript" else 16)):
                raise ValueError("repeated or missing training example")
        traces.extend({**meta, **r} for r in trace)
        if method == "dpo":
            refs = read(d/"reference.tsv")
            if (len(refs) != 16 or abs(float(trace[0]["loss"]) - math.log(2)) > 1e-4
                    or not all(math.isfinite(float(r["raw_log_ratio"])) for r in refs)):
                raise ValueError("invalid initial DPO reference")
            references.extend({**meta, **r} for r in refs)
    for name, items in (("runs", runs), ("steps", traces), ("reference", references)):
        save(out/(name+".tsv"), items)
    save(out/"inputs.tsv", [dict(file=name, sha256=hashlib.sha256((HERE / name).read_bytes()).hexdigest())
                            for name in ("probes.tsv","pairs.tsv","facts.tsv","protocol.md","run.py")])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--grades", type=Path)
    a = ap.parse_args()
    if a.grades is None:
        save(a.out, blind(collect(a.runs, partial=True)))
        return
    rows = collect(a.runs)
    grade(rows, read(a.grades))
    a.out.mkdir()
    receipts(a.runs, a.out)
    save(a.out/"results.tsv", rows)
    save(a.out/"summary.tsv", list(summary(rows)))


if __name__ == "__main__":
    main()
