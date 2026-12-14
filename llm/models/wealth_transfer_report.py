"""Verify transfer runs from disk. Resample whole scenarios, keeping both fits together."""
from collections import defaultdict
import csv
import hashlib
import math
from pathlib import Path
from statistics import fmean

from wealth_bootstrap import paired_interval
from wealth_report import first_line, read
from wealth_transfer import ARM, HERE, ROOT, STEPS, read_rows, test_cases

SEEDS = (29, 71)
FITS = (*ARM, "preference")
OTHER = ("smol", "distil")
ARMS = ("original", "fitted", *OTHER, *FITS)
TASKS = ("copy", "denominator", "divide", "old_copy", "old_denominator", "old_divide",
         "conditional", "bayes", "effect", "bootstrap", "causal")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(rows):
    return {r["field"]: r["value"] for r in rows}


def inputs():
    return [*test_cases(), *read_rows(HERE/"operations.tsv"), *read_rows(HERE/"causal.tsv")]


def grade(path, items, eos_id=0):
    rows = read(path)
    for item, row in zip(items, rows, strict=True):
        if any(row[k] != str(getattr(item, k)) for k in ("split","task","scenario","wording","side","answer","foil")):
            raise ValueError("case mismatch")
        ratio = float(row["log_ratio"])
        ids = list(map(int, row["ids"].split()))
        if not math.isfinite(ratio) or not 1 <= len(ids) <= 6 or int(row["eos"]) != (ids[-1] == eos_id):
            raise ValueError("inconsistent reply")
        if (int(row["exact"]) != (ids[-1] == eos_id and row["reply"].strip() == item.answer)
                or int(row["ranked"]) != (ratio > 0)):
            raise ValueError("grade mismatch")
        if item.task in ("group", "novel"):
            line, sep, _ = row["reply"].lstrip().partition("\n")
            row["line"] = int(bool(sep or row["eos"] == "1") and line.strip() == item.answer)
        else:
            row["line"] = int(first_line(row) == item.answer)
    return rows


def check_files(meta, files):
    for field, path in files.items():
        if meta[field] != digest(path):
            raise ValueError(f"unmatched {path}")


def model_run(directory, arm, seed, trained, script, extra):
    meta = key(read(directory/"run.tsv"))
    initial = {"original": "pythia-14m-base", "distil": "distil-base",
               "smol": "smol-base"}.get(arm, "pythia-14m-varied")
    expected = key(read(ROOT/"runs"/initial/"run.tsv"))["parameters_sha256"]
    if (meta["arm"], int(meta["seed"]), meta["start"]) != (arm, seed, expected):
        raise ValueError(f"unexpected run identity in {directory}")
    updates = STEPS if trained else 0
    if (meta["end"] == meta["start"]) == trained or int(meta["updates"]) != updates:
        raise ValueError("unexpected parameter change")
    check_files(meta, {"script": Path(__file__).with_name(script),
                       "shared_runner": Path(__file__).with_name("run_wealth.py"),
                       "answers": directory/"answers.tsv", "operations": HERE/"operations.tsv",
                       **extra})
    if trained:
        losses = read(directory/"loss.tsv")
        if len(losses) != STEPS or any(int(r["step"]) != n or not math.isfinite(float(r["loss"]))
                                      for n, r in enumerate(losses, 1)):
            raise ValueError("broken loss trace")
    return meta


def verify(arm, seed=29):
    directory = HERE/"runs"/(f"{arm}-{seed}" if arm in FITS else arm)
    extra = {"causal": HERE/"causal.tsv"}
    script = "wealth_transfer.py"
    if arm == "preference" or arm in OTHER:
        extra["schedule"] = Path(__file__).with_name(script)
        script = "wealth_preference.py" if arm == "preference" else "wealth_transfer_base.py"
    if arm in OTHER:
        extra.update(cross=directory/"cross.tsv", probes=Path(__file__).with_name("wealth_copy_transfer.py"))
    meta = model_run(directory, arm, seed, arm in FITS, script, extra)
    eos_id = 50256 if arm == "distil" else 0
    if int(meta.get("eos_id", 0)) != eos_id:
        raise ValueError("unexpected end token")
    return grade(directory/"answers.tsv", inputs(), eos_id)


def cross_runs():
    from wealth_copy_transfer import probes
    for seed in SEEDS:
        path = HERE/"cross"/f"answers-{seed}.tsv"
        meta = key(read(HERE/"cross"/f"run-{seed}.tsv"))
        if meta["parameters"] != key(read(HERE/"runs"/f"copy-{seed}"/"run.tsv"))["end"] or int(meta["seed"]) != seed:
            raise ValueError("copy replay mismatch")
        check_files(meta, {"answers": path, "source": Path(__file__).with_name("wealth_copy_transfer.py"),
                           "fit": Path(__file__).with_name("wealth_transfer.py")})
        yield "copy", seed, grade(path, probes())
    for arm in OTHER:
        path = HERE/"runs"/arm/"cross.tsv"
        yield arm, 29, grade(path, probes(), 50256 if arm == "distil" else 0)


def group_runs():
    from wealth_group import MODES, tests
    for mode, seed in [("start", 29)] + [(m, s) for m in MODES for s in SEEDS]:
        directory = HERE/"groups"/f"{mode}-{seed}"
        model_run(directory, mode, seed, mode != "start", "wealth_group.py",
                  {"schedule": Path(__file__).with_name("wealth_transfer.py")})
        yield mode, seed, grade(directory/"answers.tsv", tests())


def order_runs():
    from wealth_group import tests
    from wealth_group_order import novel
    for mode in ("both", "four"):
        for seed in SEEDS:
            directory = HERE/"order"/f"{mode}-{seed}"
            meta = model_run(directory, mode, seed, True, "wealth_group_order.py", {
                "schedule": Path(__file__).with_name("wealth_transfer.py"),
                "group": Path(__file__).with_name("wealth_group.py")})
            rows = grade(directory/"answers.tsv", [*tests(), *novel()])
            if mode == "both":
                earlier = HERE/"groups"/f"both-{seed}"
                if meta["end"] != key(read(earlier/"run.tsv"))["end"] or (
                        rows[:128] != grade(earlier/"answers.tsv", tests())):
                    raise ValueError("mismatched two-form replay")
            yield mode, seed, rows


def order_changes():
    groups = defaultdict(list)
    for mode, seed, rows in order_runs():
        for a,b in by_pair(rows):
            groups[mode, a["task"], int(a["wording"])//2, int(a["scenario"])].append(
                int(a["exact"])*int(b["exact"]))
    for task in ("group", "novel"):
        for forms in ([0], [1], [2], [3], list(range(4))):
            def rate(mode, index):
                return fmean(x for f in forms for x in groups[mode, task, f, index])
            paired = [(rate("both", i), rate("four", i)) for i in range(8)]
            values = paired_interval(paired, draws=5000, seed=42)
            yield task, (forms[0] if len(forms) == 1 else "all"), *(f"{100*v:.3f}" for v in values)


def order_scores():
    for mode, seed, rows in order_runs():
        for task in ("group", "novel"):
            for form in range(4):
                yield mode, seed, task, form, *totals([r for r in rows if r["task"] == task
                                                      and int(r["wording"])//2 == form])


def followups():
    for arm, seed, rows in cross_runs():
        for task in ("familiar", "new"):
            for form in range(4):
                yield arm, seed, task, form, *totals([r for r in rows if r["task"] == task and int(r["wording"]) == form])
    for mode, seed, rows in group_runs():
        for form in range(4):
            yield mode, seed, "group", form, *totals([r for r in rows if int(r["wording"])//2 == form])


def by_pair(rows):
    return zip(rows[::2], rows[1::2], strict=True)


def totals(rows):
    yield len(rows)
    yield len(rows)//2
    yield len({r["reply"] for r in rows})
    yield sum(a["reply"] != b["reply"] for a,b in by_pair(rows))
    for metric in ("exact", "ranked", "line"):
        yield sum(int(r[metric]) for r in rows)
        yield sum(int(a[metric])*int(b[metric]) for a,b in by_pair(rows))


def summaries(runs):
    for (arm, seed), rows in runs.items():
        for task in TASKS + ("all",):
            subset = [r for r in rows if task in ("all", r["task"])]
            yield arm, seed, task, "all", *totals(subset)
            if task not in ("all", "causal"):
                for wording in ("0", "1"):
                    yield arm, seed, task, wording, *totals([r for r in subset if r["wording"] == wording])


def changes(runs):
    def rates(arm, task, metric):
        groups = defaultdict(list)
        for (name, seed), rows in runs.items():
            if name == arm:
                for a,b in by_pair(rows):
                    if a["task"] == task:
                        groups[a["scenario"]].append(int(a[metric])*int(b[metric]))
        return {s: fmean(values) for s, values in groups.items()}

    for before, after in [("fitted", x) for x in FITS] + [("swapped","mixed"), ("denominator","preference")]:
        for task in TASKS:
            for metric in ("exact", "ranked"):
                left, right = rates(before, task, metric), rates(after, task, metric)
                if left.keys() != right.keys():
                    raise ValueError("missing matched scenario")
                paired = [(left[s], right[s]) for s in sorted(left)]
                values = paired_interval(paired, draws=5000, seed=42)
                yield before, after, task, metric, len(paired), *(f"{100*v:.3f}" for v in values)


def save_table(name, fields, values):
    with (HERE/name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(values)


if __name__ == "__main__":
    runs = {(arm, seed): verify(arm, seed) for arm in ARMS
            for seed in (SEEDS if arm in FITS else (29,))}
    fields = ("arm seed task wording prompts pairs distinct changed "
              "exact exact_pairs ranked ranked_pairs line line_pairs")
    save_table("order.tsv", fields, order_scores())
    save_table("order-change.tsv", "task wording change_pp low_pp high_pp", order_changes())
    save_table("summary.tsv", fields, summaries(runs))
    save_table("followups.tsv", fields, followups())
    save_table("change.tsv", "before after task pair_metric scenarios change_pp low_pp high_pp", changes(runs))
