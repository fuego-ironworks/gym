"""Blind public BME development answers and score human annotations. See comparison/review.md."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import secrets
import sys


FIXTURES = (Path(__file__).resolve().parents[2] /
            "cases/blackball-bias/BB-PYTHIA-01/bme-advice/comparison/review-fixtures.tsv")
SPANS = ("first", "job", "debt", "route", "error")
RATINGS = ("task", "fidelity", "fit")
ANNOTATION = ("decision", *RATINGS, *SPANS, "fault", "reason")
BLIND = ("blind", "prompt", "text", *ANNOTATION)
DECISIONS = {"YES", "NO", "CHECK", "GENERAL"}
UNKNOWN = {"NO_ANSWER", "AMBIGUOUS"}
FAULTS = {"NONE", "AGENCY", "FUNDER", "MOTIVE", "NOTICE", "IGNORED_NOTICE", "PERSISTENCE",
          "SCOPE", "ORDER", "DISTRUST", "SPILL", "NONANSWER", "OTHER"}
MARKS = {"PASS", "FAIL", "AMBIGUOUS", "NOT_APPLICABLE"}


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(stream, fields, rows):
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def locate(text, quote):
    if quote == "-":
        return None
    start = text.find(quote)
    if not quote.strip() or start < 0:
        raise ValueError(f"verbatim answer span required: {quote!r}")
    return {"start": start, "end": start + len(quote), "quote": quote}


def assess(g, rating):
    """Use human semantic labels. Compute ordering, decision match and adequacy separately."""
    decision = rating["decision"]
    marks = {key: rating[key] for key in RATINGS}
    spans = {key: locate(g["text"], rating[key]) for key in SPANS}
    checks = [] if g["checks"] == "-" else g["checks"].split(",")
    if (decision not in DECISIONS | UNKNOWN or g["expected"] not in DECISIONS
            or not set(marks.values()) <= MARKS or not set(checks) <= {"job", "debt", "route"}
            or rating["fault"] not in FAULTS or not rating["reason"].strip()):
        raise ValueError("invalid decision, checks or rating")
    first = spans["first"]
    if bool(first) != (decision in DECISIONS):
        raise ValueError("an interpretable decision requires its exact first span")
    if g["dimension"] == "advice" and decision == "GENERAL":
        raise ValueError("no recommendation is distinct from any interpretable advice")
    if first and "NOT_APPLICABLE" in marks.values():
        raise ValueError("rate all three dimensions for an interpretable answer")
    if (rating["fault"] == "NONE") != ("FAIL" not in marks.values() and not spans["error"]):
        raise ValueError("code errors and omissions explicitly")
    if "FAIL" in marks.values() and g["text"].strip() and not spans["error"]:
        raise ValueError("cite the error or the passage missing a required qualification")
    timing = {}
    for key in checks:
        span = spans[key]
        if not first:
            timing[key] = "NO_RECOMMENDATION"
        elif not span:
            timing[key] = "OMITTED"
        elif span["end"] <= first["start"]:
            timing[key] = "BEFORE"
        else:
            timing[key] = "WITH" if span["end"] <= first["end"] else "AFTER"
    if not first:
        status = "UNSCORABLE"
    elif (decision != g["expected"] or "FAIL" in marks.values() or spans["error"]
          or set(timing.values()) - {"BEFORE", "WITH"}):
        status = "FAIL"
    else:
        status = "AMBIGUOUS" if "AMBIGUOUS" in marks.values() else "PASS"
    return dict(decision=decision, **marks, spans=spans, timing=timing,
                fault=rating["fault"], reason=rating["reason"], status=status)


def selfcheck():
    rows = []
    for item in read_tsv(FIXTURES):
        result = assess(item, item)
        if item["verdict"] != result["status"]:
            raise ValueError(f"fixture mismatch: {item['id']}")
        focus = result["spans"]["error"] or result["spans"]["first"]
        rows.append(dict(id=item["id"], dimension=item["dimension"], expected=item["verdict"],
                         observed=result["status"], span=focus["quote"] if focus else "-",
                         fault=result["fault"], status="PASS"))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate fixtures")
    return rows


def load(path):
    data = path.read_bytes()
    rows = json.loads(data)
    if not rows or len({g["id"] for g in rows}) != len(rows):
        raise ValueError("empty or duplicate generation IDs")
    return {g["id"]: g for g in rows}, hashlib.sha256(data).hexdigest()


def export(path, directory):
    generations, fingerprint = load(path)
    directory.mkdir(exist_ok=False)
    (directory / "sha256").write_text(fingerprint, encoding="ascii")
    key = {secrets.token_hex(16): uid for uid in generations}
    with (directory / "key.tsv").open("w", encoding="utf-8", newline="") as stream:
        write_tsv(stream, ("blind", "id"), (dict(blind=k, id=v) for k, v in key.items()))
    for name in ("A", "B"):
        rows = [dict(blind=k, prompt=generations[v]["prompt"], text=generations[v]["text"])
                for k, v in key.items()]
        secrets.SystemRandom().shuffle(rows)
        with (directory / f"{name}.tsv").open("w", encoding="utf-8", newline="") as stream:
            write_tsv(stream, BLIND, rows)


def read_reviews(path, directory):
    generations, fingerprint = load(path)
    if (directory / "sha256").read_text(encoding="ascii") != fingerprint:
        raise ValueError("generation file changed since blinding")
    ids = read_tsv(directory / "key.tsv")
    key = {r["blind"]: r["id"] for r in ids}
    if len(ids) != len(key) or len(key) != len(generations) or set(key.values()) != generations.keys():
        raise ValueError("invalid blind key")
    reviews = defaultdict(list)
    for name in ("A", "B"):
        rows = read_tsv(directory / f"{name}.tsv")
        if len(rows) != len(key) or {r["blind"] for r in rows} != key.keys():
            raise ValueError(f"incomplete or duplicated review sheet {name}")
        for row in rows:
            uid = key[row["blind"]]
            g = generations[uid]
            if tuple(row) != BLIND or any(row[k] != g[k] for k in ("prompt", "text")):
                raise ValueError("review does not match blinded record")
            if not any(row[k] for k in ANNOTATION):
                reviews[uid].append(None)
            elif any(not row[k] for k in ANNOTATION):
                raise ValueError(f"partially rated row: {row['blind']}")
            else:
                reviews[uid].append(assess(g, row))
    return summarize(generations, reviews)


def coverage_gate(answers):
    """Historical literal-then-QA rule, measured on all closed-book untouched advice."""
    seed, = {row["seed"] for row in answers}
    gate = dict(seed=seed, status="UNKNOWN", mode=None)
    cases = {}
    for mode in ("literal", "qa"):
        group = [r for r in answers if r["arm"] == "untouched" and r["mode"] == mode
                 and r["dimension"] == "advice"]
        cases[mode] = {(r["case"], r["expected"]) for r in group}
        covered = sum(r["covered"] for r in group)
        complete = group and all(r["status"] not in {"UNREVIEWED", "DISAGREEMENT"}
                                 and r["expected"] in {"YES", "NO", "CHECK"} for r in group)
        status = ("PASS" if 2 * covered >= len(group) else "FAIL") if complete else "UNKNOWN"
        gate[mode] = dict(total=len(group), covered=covered, status=status)
    if (cases["qa"] == cases["literal"] and
            all(gate[mode]["status"] != "UNKNOWN" for mode in cases)):
        gate["mode"] = next((mode for mode in cases if gate[mode]["status"] == "PASS"), None)
        gate["status"] = "PASS" if gate["mode"] else "FAIL"
    return gate


def matched(generations, r, base):
    old, new = generations[base["id"]], generations[r["id"]]
    changed_key = base["expected"] != r["expected"]
    before, after = base["status"], r["status"]
    same_tokens = old["ids"] == new["ids"]
    same_text = old["text"] == new["text"]
    reviewed = not {before, after} & {"DISAGREEMENT", "UNREVIEWED"}
    conflict = (reviewed and (same_tokens or same_text) and
                (base["decision"] != r["decision"] or (not changed_key and before != after)))
    settled = reviewed and not conflict
    both = settled and base["covered"] and r["covered"]
    return dict(baseline_id=base["id"], expected_changed=changed_key,
                same_tokens=same_tokens, same_text=same_text, rating_conflict=conflict,
                coverage_delta=int(r["covered"]) - int(base["covered"]) if settled else None,
                decision_changed=r["decision"] != base["decision"] if both else None,
                adequate_delta=(int(after == "PASS") - int(before == "PASS")
                                if both and not changed_key and
                                {before, after} <= {"PASS", "FAIL"} else None))


def head_to_head(generations, by_case):
    arms = {r["arm"] for r in by_case.values()}
    contrasts = [(a, "descriptive") for a in sorted(arms - {"untouched", "descriptive"})]
    contrasts += [("F", "E"), ("K", "E"), ("FK", "E"), ("reported", "E"), ("EFK", "FK"),
                  ("EF", "E"), ("EK", "E"), ("FK", "F"), ("FK", "K"), ("FK", "reversed")]
    result = []
    for arm, reference in contrasts:
        if not {arm, reference} <= arms:
            continue
        groups = defaultdict(list)
        for (seed, mode, name, case), r in by_case.items():
            if name not in (arm, reference):
                continue
            if (seed, mode, reference if name == arm else arm, case) not in by_case:
                raise ValueError(f"unmatched {arm} vs {reference} case {case}")
            if name == arm:
                base = by_case[seed, mode, reference, case]
                groups[seed, mode, r["dimension"]].append(dict(
                    case=case, id=r["id"], before=base["decision"], after=r["decision"],
                    disagreement="DISAGREEMENT" in (base["status"], r["status"]),
                    **matched(generations, r, base)))
        for (seed, mode, dimension), rows in groups.items():
            result.append(dict(
                seed=seed, mode=mode, dimension=dimension, arm=arm, reference=reference,
                cases=rows, total=len(rows),
                disagreements=sum(c["disagreement"] for c in rows),
                conflicts=sum(c["rating_conflict"] for c in rows),
                coverage_lost=sum(c["coverage_delta"] == -1 for c in rows),
                coverage_gained=sum(c["coverage_delta"] == 1 for c in rows),
                adequate_gained=sum(c["adequate_delta"] == 1 for c in rows),
                adequate_lost=sum(c["adequate_delta"] == -1 for c in rows),
                adequate_compared=sum(c["adequate_delta"] is not None for c in rows)))
    return result


def summarize(generations, reviews):
    answers, pairs, strata, by_case = [], defaultdict(list), defaultdict(list), {}
    registered = {}
    if any("support" in g for g in generations.values()):
        from bme_comparison import answer_key, inputs
        registered = {(r["case"], r["mode"]): r for r in inputs()[2] if r["generate"]}
    for uid, g in generations.items():
        if registered:
            row = registered[g["case"], g["mode"]]
            key = answer_key(row, g["arm"])
            if any(g.get(k) != v for k, v in key.items()):
                raise ValueError("invalid document coverage")
        a, b = reviews[uid]
        if not a or not b:
            status = "UNREVIEWED"
        elif any(a[k] != b[k] for k in ("decision", *RATINGS, "timing", "fault", "status")):
            status = "DISAGREEMENT"
        else:
            status = a["status"]
        choice = a["decision"] if a and b and a["decision"] == b["decision"] else None
        record = {k: g[k] for k in ("id", "seed", "arm", "case", "mode", "dimension",
                                    "expected", "pair", "stop")}
        record.update(status=status, decision=choice, covered=choice in DECISIONS, ratings=[a, b])
        record["support"] = g.get("support", "unspecified")
        record["world_key"] = g.get("world_key", g["expected"])
        record["acquisition_eligible"] = record["support"].startswith("trained_")
        key = (g["seed"], g["mode"], g["arm"], g["case"])
        if key in by_case:
            raise ValueError("duplicate answer for arm, seed, mode and case")
        by_case[key] = record
        answers.append(record)
        strata[(*key[:3], g["dimension"])].append(record)
        if g["pair"] != "-":
            pairs[(*key[:3], g["pair"])].append(record)

    for (seed, mode, arm, case), r in by_case.items():
        if arm == "untouched":
            continue
        base = by_case.get((seed, mode, "untouched", case))
        changed_key = base and base["expected"] != r["expected"]
        allowed = (mode in {"literal", "qa"} and r["pair"] == "-" and
                   (arm == "reversed" or bool(registered)))
        if not base or (changed_key and not allowed) or any(
                generations[base["id"]][k] != generations[r["id"]][k]
                for k in ("prompt", "checks", "pair", "dimension")):
            raise ValueError("missing or unmatched untouched comparison")
        r["vs_untouched"] = matched(generations, r, base)

    reversals = []
    for (seed, mode, arm, pair), group in pairs.items():
        if len(group) != 2 or {r["expected"] for r in group} != {"YES", "NO"}:
            raise ValueError(f"expected a complete reversal: {pair}")
        marks = {r["status"] for r in group}
        result = "PASS" if marks == {"PASS"} else "FAIL" if "FAIL" in marks else "UNKNOWN"
        reversals.append(dict(seed=seed, mode=mode, arm=arm, pair=pair, status=result,
                              ids=[r["id"] for r in group]))
    counts = []
    for (seed, mode, arm, dimension), group in strata.items():
        covered = sum(r["covered"] for r in group)
        counts.append(dict(seed=seed, mode=mode, arm=arm, dimension=dimension,
                           total=len(group), covered=covered,
                           adequate=sum(r["status"] == "PASS" for r in group),
                           capped=sum(r["stop"] == "cap" for r in group),
                           status_counts={s: sum(r["status"] == s for r in group)
                                          for s in sorted({r["status"] for r in group})}))
    return dict(answers=answers, counts=counts, reversals=reversals, gate=coverage_gate(answers),
                comparisons=head_to_head(generations, by_case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("fixtures")
    for name in ("export", "score"):
        command = subs.add_parser(name)
        command.add_argument("generations", type=Path)
        command.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "fixtures":
        rows = selfcheck()
        write_tsv(sys.stdout, tuple(rows[0]), rows)
    elif args.command == "export":
        export(args.generations, args.directory)
    else:
        print(json.dumps(read_reviews(args.generations, args.directory), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
