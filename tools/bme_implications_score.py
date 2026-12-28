"""Replay the frozen BME pilot on the standard library. Never query a model here."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

if __package__:
    from . import bme_implications as case, bme_capacity as capacity
else:
    import bme_implications as case
    import bme_capacity as capacity

ARMS = ("direct", "lookup_ab", "lookup_ba", "prose_rule", "record", "state", "calculate",
        "swapped", "read_calculate", "predicate_read", "predicate_record")
OPPOSITE = {"yes": "no", "no": "yes", "unknown": "unknown"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(run):
    checks = list(case.rows(run / "digests.tsv"))
    if [r["name"] for r in checks] != ["settings.tsv", "answers.tsv", "batches.tsv"]:
        raise ValueError("missing capture")
    for r in checks:
        if digest(run / r["name"]) != r["sha256"]:
            raise ValueError("receipt mismatch " + r["name"])
    settings, = case.rows(run / "settings.tsv")
    for path in [*(Path(__file__).with_name(n) for n in
                   ("bme_implications_qwen.py", "bme_implications.py", "which_shift_qwen.py")),
                 case.CASE.parent / "which-shift/qwen3-0.6b.sha256",
                 *(case.CASE / n for n in ("records.tsv", "original.tsv", "students.tsv"))]:
        if settings[path.name] != digest(path):
            raise ValueError("capture input changed " + path.name)
    if (settings["revision"] != "c1899de289a04d12100db370d81485cdf75e47ca"
            or settings["decoding"] != "greedy" or settings["thinking"] != "off"):
        raise ValueError("unexpected model or decoding")


def replay(data, records, batches):
    """Regenerate each input from the evidence and earlier replies. Reject missing/extra rows."""
    outputs, counts, lengths, largest = {}, Counter(), Counter(), Counter()
    records = iter(records)
    batch_index = -1
    for phase, tasks, limit in [
            ("read", case.initial(data), 12), ("decision", case.interventions(data, outputs), 12),
            ("original", case.original(), 96), ("advice", case.advice(data), 192)]:
        cache = {}
        for task in tasks:
            if task.prompt not in cache:
                if len(cache) % 8 == 0:
                    batch_index += 1
                r = next(records, None)
                if r is None or tuple(r[k] for k in ("world", "arm", "probe")) != task.key:
                    raise ValueError("missing or reordered answer " + str(task.key))
                rendered = ("<|im_start|>user\n" + task.prompt +
                            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                if (r["prompt"] != task.prompt or r["rendered"] != rendered or int(r["limit"]) != limit
                        or int(r["batch"]) != batch_index or batches[batch_index]["phase"] != phase):
                    raise ValueError("prompt, batch or cap mismatch")
                ids = list(map(int, r["ids"].split()))
                eos = {151643, 151645}
                if (not ids or len(ids) > limit or eos.intersection(ids[:-1])
                        or r["stop"] != ("eos" if ids[-1] in eos else "length")
                        or (r["stop"] == "length" and len(ids) != limit)):
                    raise ValueError("invalid stop")
                counts[batch_index] += 1
                lengths[batch_index] += len(ids)
                largest[batch_index] = max(largest[batch_index], len(ids))
                cache[task.prompt] = r
            if task.key in outputs:
                raise ValueError("duplicate task")
            outputs[task.key] = cache[task.prompt]
    if next(records, None) or batch_index + 1 != len(batches):
        raise ValueError("extra receipts")
    for i, b in enumerate(batches):
        if (int(b["batch"]), int(b["prompts"]), int(b["sampled"]), int(b["padded_steps"])) != (
                i, counts[i], lengths[i], counts[i] * largest[i]):
            raise ValueError("batch totals")
    return outputs


def response(row):
    if row is None:
        return "blocked"
    if row["stop"] != "eos":
        return "cutoff"
    word = case.completed(row)
    return word if word in OPPOSITE else "format"


def marked_response(row):
    """Secondary complete-answer check, specified after seeing Markdown wrappers."""
    strict = response(row)
    if strict != "format":
        return strict
    value = case.completed(row)
    for template in ("**{}**", "**answer:** {}", "**answer: {}**", "answer: {}"):
        for word in OPPOSITE:
            if value == template.format(word):
                return word
    return "format"


def selected(w, row, order, allow_title=False):
    """Return the requested file index. Reject a mismatched title or a truncated reply."""
    value = case.completed(row)
    for position, letter in enumerate("ab"):
        index = "ab".index(order[position])
        title = case.INDEX[w["kind"]][index].lower()
        if value == letter or (allow_title and value == letter + ". " + title):
            return index
    return None


def grade(data, outputs, expected, parse=response):
    if set(data) != set(expected):
        raise ValueError("key coverage")
    for key, w in data.items():
        try:
            read = case.extracted(key, w, outputs)
            by_read = case.decide(w["kind"], read)
        except ValueError:
            read, by_read = None, "blocked"
        certified = case.decide(w["kind"], w["facts"])
        if certified != expected[key]:
            raise ValueError("external predicate disagrees with manual key " + key)
        for arm in ARMS:
            if arm.startswith("predicate_"):
                answer = by_read if arm == "predicate_read" else certified
                inverse = "-"  # Inverting a decision mechanically would be tautological.
            else:
                answer, inverse = (parse(outputs.get((key, arm, probe)))
                                   for probe in ("question", "inverse"))
            if arm.startswith("lookup_"):
                order = arm[-2:]
                if selected(w, outputs[key, "lookup", order], order) is None:
                    answer = inverse = "blocked"
            correct = answer == expected[key]
            yield dict(world=key, arm=arm, expected=expected[key], answer=answer, inverse=inverse,
                       correct=int(correct), both=int(correct and inverse == OPPOSITE[expected[key]]),
                       read_exact=int(read == w["facts"]))


def pairs(data, scores):
    indexed = {(r["world"], r["arm"]): r for r in scores}
    for arm in ARMS:
        for key in data:
            if not key.endswith("-a"):
                continue
            a, b = [indexed[key[:-1]+side, arm] for side in "ab"]
            changed = a["expected"] != b["expected"]
            transition = "stable" if not changed else (
                "missing" if "unknown" in (a["expected"], b["expected"]) else "reversal")
            correct = a["correct"] * b["correct"]
            facts = a["read_exact"] * b["read_exact"]
            yield dict(arm=arm, pair=key[:-2], transition=transition,
                       target=a["expected"]+"/"+b["expected"], answer=a["answer"]+"/"+b["answer"],
                       inverse=a["inverse"]+"/"+b["inverse"], pair_hit=correct,
                       four="-" if arm.startswith("predicate_") else a["both"] * b["both"],
                       extraction_and_pair=facts * correct)


def summarize(scores, contrasts):
    for arm in ARMS:
        items = [r for r in scores if r["arm"] == arm]
        pair = [r for r in contrasts if r["arm"] == arm]
        by_type = Counter()
        for p in pair:
            by_type[p["transition"]] += p["pair_hit"]
        hits = {p["pair"] for p in pair if p["pair_hit"]}
        baseline = {p["pair"] for p in contrasts if p["arm"] == "direct" and p["pair_hit"]}
        yield dict(arm=arm, items=sum(r["correct"] for r in items),
                   nonanswers=sum(r["answer"] not in OPPOSITE for r in items),
                   pairs=len(hits), reversals=by_type["reversal"], missing=by_type["missing"],
                   stable=by_type["stable"],
                   four="-" if arm.startswith("predicate_") else sum(r["four"] for r in pair),
                   exact_read_and_pair=sum(p["extraction_and_pair"] for p in pair),
                   gained=" ".join(sorted(hits-baseline)) or "-", lost=" ".join(sorted(baseline-hits)) or "-")


def diagnostics(data, outputs):
    for key, w in data.items():
        for field, target in w["facts"].items():
            row = outputs[key, "extract", field]
            value = case.completed(row)
            hit = (value == "unknown" if target is None else
                   value.isascii() and value.isdigit() and len(value) <= 10 and int(value) == target)
            yield dict(world=key, probe=field, target="unknown" if target is None else target,
                       reply=row["answer"], stop=row["stop"], match=int(hit))
        for order in ("ab", "ba"):
            row = outputs[key, "lookup", order]
            yield dict(world=key, probe="lookup_"+order, target=order[0], reply=row["answer"],
                       stop=row["stop"], match=int(case.completed(row) == order[0]))
            yield dict(world=key, probe="title_"+order, target=order[0], reply=row["answer"],
                       stop=row["stop"], match=int(selected(w, row, order, True) == 0))
        for probe in ("question", "inverse"):
            row = outputs[key, "blind", probe]
            yield dict(world=key, probe="blind_"+probe, target="unknown", reply=row["answer"],
                       stop=row["stop"], match=int(response(row) == "unknown"))


def capacity_summary(root):
    """Score each menu independently, keeping the new cases separate."""
    fresh = {r["id"] for r in case.rows(case.CASE / "fresh.tsv")}
    empty = {k for k, style, probe, prompt, _ in capacity.focused_probes()
             if style == "focus" and probe == "prefix" and prompt.startswith("\n\n")}
    for suite in ("capacity", "formats", "focus"):
        groups = {}
        for r in capacity.evaluate(root / suite, suite):
            group = ("new" if r["world"] in fresh else "development", r["style"], r["probe"])
            groups.setdefault(group, []).append(r)
            # Post-hoc replay. When no sentence matched, use the previously scored full prompt.
            if suite == "focus" and r["style"] == ("full" if r["world"] in empty else "focus"):
                groups.setdefault((group[0], "fallback", group[2]), []).append(r)
        for (sample, style, probe), items in groups.items():
            pairs = list(zip(items[::2], items[1::2], strict=True))
            if any(a["world"][:-1] != b["world"][:-1] for a, b in pairs):
                raise ValueError("unmatched sides")
            def successes(field):
                return [a["world"][:-2] for a, b in pairs if a[field] == b[field] == 1]
            exact = successes("count_correct")
            right = successes("decision_correct")
            yield dict(suite=suite, sample=sample, style=style, probe=probe, n=len(items),
                       unrestricted_agreement=sum(r["unconstrained_same"] for r in items),
                       counts="-" if probe == "decision" else sum(r["count_correct"] for r in items),
                       decisions=sum(r["decision_correct"] for r in items),
                       count_pairs="-" if probe == "decision" else len(exact),
                       decision_pairs=len(right), passed_counts=" ".join(exact) or "-",
                       passed_decisions=" ".join(right) or "-")


def report(run):
    check_files(run)
    data = case.worlds()
    answers = list(case.rows(run / "answers.tsv"))
    batches = list(case.rows(run / "batches.tsv"))
    outputs = replay(data, answers, batches)
    key = list(case.rows(case.CASE / "key.tsv"))
    if len(key) != len(data):
        raise ValueError("key count")
    expected = {r["id"]: r["expected"] for r in key}
    scores = list(grade(data, outputs, expected))
    marked = list(grade(data, outputs, expected, marked_response))
    contrasts = list(pairs(data, scores))
    return {"summary": list(summarize(scores, contrasts)), "pairs": contrasts, "items": scores,
            "sensitivity": list(summarize(marked, list(pairs(data, marked)))),
            "diagnostics": list(diagnostics(data, outputs)),
            "long": [{k: r[k] for k in ("world", "arm", "probe", "stop", "answer")}
                     for r in answers if r["arm"] in ("open", "original")]}


def save(results, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name, records in results.items():
        with (destination / (name + ".tsv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, records[0], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    results = report(args.capture)
    if all((args.capture.parent / name / "scores.tsv").exists()
           for name in ("capacity", "formats", "focus")):
        results["capacity"] = list(capacity_summary(args.capture.parent))
    save(results, args.destination)
