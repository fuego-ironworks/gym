"""Secondary masked extraction of stated answers in completed Qwen prose."""
import argparse
import re
from pathlib import Path

from reasoning_cases import correct
from reasoning_report import checked, grouped, load, policies, score
from run_reasoning import choose, digest, write
from wealth_report import read


def item(case, row):
    reply = row["final"].strip()
    identity = digest((case.prompt + "\x00" + reply).encode())[:16]
    return dict(item=identity, question=case.prompt, reply=reply)


def extract(folder):
    meta, _, batches = load(folder)
    checked(meta["model"] == "qwen3-0.6b", "expected Qwen chat run")
    sample, deck = [], {}
    for batch in batches:
        arm, seed = batch["arm"], batch["seed"]
        rows = read(folder / f"{seed}-{arm}.tsv")
        for case, row in zip(choose(meta["suite"]), rows, strict=True):
            card = item(case, row)
            for policy in policies(arm, int(meta["total"])):
                result = score(case, row, policy)
                if result["complete"]:
                    checked(deck.setdefault(card["item"], card) == card, "card collision")
                sample.append((case, card["item"], seed, policy.label, result))
    return sample, [deck[k] for k in sorted(deck)]


def check_readings(sample, deck, readings):
    answers = {r["item"]: (r["first"], r["second"]) for r in readings}
    checked(len(answers) == len(readings) and set(answers) == {r["item"] for r in deck},
            "unmatched or duplicate readings")
    for pair in answers.values():
        checked(all(re.fullmatch(r"yes|no|unknown|unclear|[+-]?\d+(?:\.\d+)?", a) for a in pair),
                "invalid reading")
    results = []
    for case, key, seed, policy, row in sample:
        a, b = answers[key] if row["complete"] else ("", "")
        agreed = bool(a) and a == b and a != "unclear"
        results.append(dict(policy=policy, seed=seed, pair=case.pair, side=case.side,
                            key=key if a else "", target=case.target, first=a, second=b,
                            agreed=int(agreed), hit=int(agreed and correct(case, a))))
    return results


def summarize(results):
    for (policy, pair), rows in grouped(results, "policy", "pair").items():
        blocks = grouped(rows, "seed")
        checked(all(len(v) == 2 for v in blocks.values()), "incomplete pair")
        yield dict(policy=policy, pair=pair, n=len(rows), completed=sum(bool(r["key"]) for r in rows),
                   agreed=sum(r["agreed"] for r in rows), hits=sum(r["hit"] for r in rows),
                   pairs=len(blocks), both=sum(all(r["hit"] for r in v) for v in blocks.values()))


def transitions(results):
    """Count where gains came from without restricting to joint completers."""
    blocks = grouped(results, "policy")
    comparisons = [("off/answer-24", "restart-160/answer-24"),
                   ("restart-32/answer-24", "restart-160/answer-24")]
    comparisons.extend(("off" + name[2:], name) for (name,) in blocks if name.startswith("on/total-"))

    def state(r):
        if not r["key"]:
            return "missing"
        if not r["agreed"]:
            return "unclear"
        return "right" if r["hit"] else "wrong"

    for left, right in comparisons:
        a, b = [{(r["seed"], r["pair"], r["side"]): state(r) for r in blocks[name,]}
                for name in (left, right)]
        checked(a.keys() == b.keys() and a, "unpaired judgments")
        for before, after in sorted({(a[key], b[key]) for key in a}):
            yield dict(left=left, right=right, before=before, after=after,
                       count=sum((a[key], b[key]) == (before, after) for key in a))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--readings", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sample, deck = extract(args.folder)
    if not args.readings:
        write(args.out, deck)
    else:
        results = check_readings(sample, deck, read(args.readings))
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "judgments.tsv", results)
        write(args.out / "paired.tsv", list(summarize(results)))
        write(args.out / "transitions.tsv", list(transitions(results)))
