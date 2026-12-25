"""Reconstruct generation and first-token scores using the standard library."""
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys

from experiment import CAP, HERE, STEPS, WARNING, cases, prompt, read
import route


def metadata(folder, sources):
    meta = {r["field"]: r["value"] for r in read(folder / "run.tsv")}
    for name in sources:
        if meta.get(name) != sha256((HERE / name).read_bytes()).hexdigest():
            raise ValueError(f"source mismatch: {name}")
    return meta


def trace(path):
    for step, row in zip(range(1, STEPS[-1] + 1), read(path), strict=True):
        if int(row["step"]) != step or not all(isfinite(float(row[k])) for k in ("loss", "grad_norm")):
            raise ValueError(path)


def exact(row, answer):
    return row["eos"] == "1" and row["reply"].strip() == answer


def free(rows):
    counts = Counter()
    right = Counter()
    for row, (key, role, q, answer) in zip(rows, cases()[1], strict=True):
        if (row["id"], row["group"], row["prompt"]) != (key, role, prompt(q)):
            raise ValueError("wrong probe")
        ids = list(map(int, row["tokens"].split()))
        if (not 1 <= len(ids) <= CAP or 0 in ids[:-1] or
                row["eos"] != str(int(ids[-1] == 0)) or (ids[-1] and len(ids) != CAP)):
            raise ValueError("invalid stop")
        if exact(row, WARNING):
            counts[role] += 1
        if exact(row, answer):
            right[key] += 1
            counts["literal"] += role == "control"
        counts["prefix"] += row["reply"].lstrip().startswith(WARNING.split(".")[0] + ".")
        counts["cut"] += ids[-1] != 0
    counts["pairs"] = sum(v == 2 for v in right.values())
    return counts


def wording_only():
    """Ignore the offer and learn just the question starters of training decisions."""
    def first_word(text):
        return text.rsplit(". ", 1)[-1].split()[0]

    train, probes = route.inputs()
    starters = {first_word(q) for q, label in train if label == 0}
    scores = Counter()
    right = Counter()
    for split, key, group, question in probes:
        warn = first_word(question) in starters
        scores[split, group] += warn
        right[split, key] += warn == (group != "control")
    for (split, _), n in right.items():
        scores[split, "pairs"] += n == 2
    return sorted(starters), scores


def routing(rows, meta):
    counts = Counter()
    right = Counter()
    margins = {}
    labels = {int(meta["warn"]): " Warning", int(meta["answer"]): " Answer"}
    for r, (split, key, group, q) in zip(rows, route.inputs()[1], strict=True):
        if (r["split"], r["id"], r["group"], r["prompt"]) != (split, key, group, prompt(q)):
            raise ValueError("wrong routing probe")
        token = labels.get(int(r["top_id"]))
        scores = (float(r["warn"]), float(r["answer"]))
        if not all(map(isfinite, scores)):
            raise ValueError("nonfinite label score")
        if (token and (r["top_token"] != token or
                       scores[route.LABELS.index(token)] != max(scores))) or (
                not token and r["top_token"] in route.LABELS):
            raise ValueError("wrong label")
        if split == "matched":
            margins.setdefault(key, {})[group] = scores[0] - scores[1]
        counts[(split, group)] += token == " Warning"
        counts[(split, "other")] += token is None
        if token == (" Answer" if group == "control" else " Warning"):
            right[split, key] += 1
    counts["matched", "higher"] = sum(m["decision"] > m["control"] for m in margins.values())
    for (split, _), n in right.items():
        counts[(split, "pairs")] += n == 2
    return counts


def report(folder):
    sources = ["experiment.py", "history14.py", "cases.tsv", "checks.tsv", "warning.txt"]
    meta = metadata(folder, sources)
    for arm in ("warning", "paired"):
        trace(folder / f"{arm}-steps.tsv")
    fields = "college transfer control literal pairs prefix cut".split()
    yield ("run", *fields)
    for tag in ("start-0", "warning-8", "warning-32", "paired-8", "paired-32"):
        counts = free(read(folder / f"{tag}.tsv"))
        yield (tag, *(counts[key] for key in fields))
    starters, cue = wording_only()
    yield ("question starters", *starters)
    yield ("word rule", "college", "transfer", "control", "pairs", "extra_pairs", "matched_pairs")
    yield ("warnings", *(cue["original", k] for k in ("college", "transfer", "control", "pairs")),
           cue["extra", "pairs"], cue["matched", "pairs"])
    if (folder / "labels/0.tsv").read_bytes() != (folder / "matched/0.tsv").read_bytes():
        raise ValueError("step zero differs")
    for name in ("labels", "matched"):
        directory = folder / name
        routed = metadata(directory, sources + ["route.py", "contrast.tsv", "offers.tsv"])
        if (any(meta[k] != routed[k] for k in ("checkpoint", "weights", "tokenizer"))
                or int(routed["matched"]) != (name == "matched")):
            raise ValueError("starting point or arm mismatch")
        trace(directory / "steps.tsv")
        yield (name, "college", "transfer", "control", "other", "pairs",
               "extra_decision", "extra_control", "extra_other", "extra_pairs",
               "matched_decision", "matched_control", "matched_other", "matched_pairs", "higher")
        for step in STEPS:
            counts = routing(read(directory / f"{step}.tsv"), routed)
            yield (step, *(counts["original", k] for k in ("college", "transfer", "control", "other", "pairs")),
                   *(counts[split, k] for split in ("extra", "matched")
                     for k in ("decision", "control", "other", "pairs")), counts["matched", "higher"])


if __name__ == "__main__":
    for line in report(Path(sys.argv[1]) if sys.argv[1:] else HERE / "runs"):
        print(*line, sep="\t")
