"""Verify raw answers and compute paired success, including both wordings."""
from collections import Counter, defaultdict
import csv
import hashlib
import math
import re
from pathlib import Path
from statistics import fmean

from wealth_bootstrap import paired_interval
from wealth_cases import ROOT, problems


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verified(directory):
    meta = {r["field"]: r["value"] for r in read(directory/"run.tsv")}
    for label, path in (("answers", directory/"answers.tsv"), ("cases", ROOT/"problems.tsv"),
                        ("manifest", ROOT/"models.json"), ("generator", Path(__file__).with_name("wealth_cases.py")),
                        ("runner", Path(__file__).with_name("run_wealth.py"))):
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[label+"_sha256"]:
            raise ValueError(f"unmatched {path}")
    expected = [i for i in problems() if i.split == "test" or (i.scenario < 2 and i.wording == 0)]
    rows = read(directory/"answers.tsv")
    for i, r in zip(expected, rows, strict=True):
        if any(str(getattr(i, k)) != r[k] for k in ("split", "task", "scenario", "wording", "side", "answer", "foil")):
            raise ValueError("mismatched or missing case")
        ratio = float(r["log_ratio"])
        if not math.isfinite(ratio) or int(r["ranked"]) != int(ratio > 0):
            raise ValueError("invalid rank")
        if r["eos"] not in {"0", "1"} or int(r["exact"]) != int(r["eos"] == "1" and r["reply"].strip() == i.answer):
            raise ValueError("invalid generation score")
    return rows


def first_line(r):
    """Secondary check. Require a line break or EOS after the whole answer."""
    line, separator, _ = r["reply"].lstrip().partition("\n")
    if not separator and r["eos"] != "1":
        return None
    text = line.strip().casefold()
    if text in ("unknown", "unknown."):
        return "unknown"
    match = re.fullmatch(r"([+-]?(?:0|[1-9][0-9]*))(?:\.0+)?\s*"
                         r"(?:%|points?|percentage points?)?\.?", text)
    return None if not match else str(int(match[1]))


def stats(rows):
    items = Counter(r["reply"].strip() for r in rows)
    cases = defaultdict(list)
    for r in rows:
        cases[r["task"], r["scenario"]].append(r)
    pairs = [rows[i:i+2] for i in range(0, len(rows), 2)]
    for a, b in pairs:
        if not (a["answer"] == b["foil"] and b["answer"] == a["foil"] and
                all(a[key] == b[key] for key in ("scenario", "wording", "task"))):
            raise ValueError("unmatched comparison")
    yield len(rows)
    yield sum(int(i["eos"]) for i in rows)
    yield len(items)
    yield max(items.values())
    yield len(pairs)
    yield len(cases)
    yield sum(first_line(r) is not None for r in rows)
    yield sum(first_line(r) == r["answer"] for r in rows)
    yield sum(all(first_line(r) == r["answer"] for r in p) for p in pairs)
    yield sum(all(first_line(r) == r["answer"] for r in group) for group in cases.values())
    for criterion in ("exact", "ranked"):
        yield sum(int(i[criterion]) for i in rows)
        yield sum(all(int(r[criterion]) for r in p) for p in pairs)
        yield sum(all(int(r[criterion]) for r in group) for group in cases.values())


def scores(runs):
    for name, rows in runs.items():
        for split in ("test", "train"):
            subset = [r for r in rows if r["split"] == split]
            for task in ["all"] + sorted({i["task"] for i in subset}):
                group = [i for i in subset if task in ("all", i["task"])]
                yield (name, split, task, *stats(group))
            if split == "test":
                for w in ("0", "2"):
                    yield (name, split, "wording-"+w, *stats([i for i in subset if i["wording"] == w]))


def changes(runs):
    # Resample eight independent parameter tuples within each task.
    # Do not mix domains or count wordings as independent draws.
    for name, rows in runs.items():
        meta = {r["field"]: r["value"] for r in read(ROOT/"runs"/name/"run.tsv")}
        if meta["arm"] == "base":
            continue
        matches = []
        for candidate in runs:
            other = {r["field"]: r["value"] for r in read(ROOT/"runs"/candidate/"run.tsv")}
            if other["arm"] == "base" and all(other[k] == meta[k] for k in ("model", "revision", "precision")):
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError("expected one matching baseline")
        base = runs[matches[0]]
        for task in sorted({r["task"] for r in rows}):
            for metric in ("exact", "ranked", "line"):
                def rates(data):
                    groups = defaultdict(list)
                    for row in data:
                        if row["task"] == task and row["split"] == "test":
                            groups[row["scenario"]].append(int(row[metric]) if metric != "line" else int(first_line(row) == row["answer"]))
                    return [fmean(group) for _, group in sorted(groups.items())]
                values = list(zip(rates(base), rates(rows), strict=True))
                yield name, task, metric, len(values), *(f"{100*v:.4f}" for v in paired_interval(values))


def report():
    runs = {p.name: verified(p) for p in sorted((ROOT/"runs").iterdir()) if p.is_dir()}
    if not runs:
        raise ValueError("no results")
    for filename, header, values in [
        ("scores.tsv", "run split task prompts stopped distinct most_common pairs scenarios complete_lines correct_lines line_pairs line_scenarios "
         "exact exact_pairs exact_scenarios ranked ranked_pairs ranked_scenarios", scores(runs)),
        ("change.tsv", "run task metric scenarios difference_pp low95_pp high95_pp", changes(runs)),
    ]:
        with (ROOT/filename).open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(values)


if __name__ == "__main__":
    report()
