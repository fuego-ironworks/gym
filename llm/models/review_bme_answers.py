"""Prepare a blind packet or compare two independent reviews of one checkpoint.

Run with a captured checkpoint file to emit a packet. Give each reviewer
only the packet. In a keyed object per item, reviewers record the action
(accept, wait or other), eligibility (reserved, competition or unknown),
an exact reason quote, its supporting prompt quote, and a list of other
claims with answer and evidence quotes. Unsupported claims have a blank
evidence string. Pass both reviews after the capture to score. Any dispute
needs independent adjudication before the item can receive credit.
"""
import hashlib
import json
import sys
from pathlib import Path
from bme_transfer import classify, public_cases


def packet(rows):
    result = {}
    for row in rows:
        if row["group"] == "seen" or row["mode"] != "qa":
            continue
        item = dict(prompt=row["prompt"], answer=row["text"])
        token = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
        if token in result:
            raise ValueError("duplicate response")
        result[token] = item
    return dict(sorted(result.items()))


def assess(record, review):
    action = review["action"]
    eligibility = review["eligibility"]
    if action not in ("accept", "wait", "other") or eligibility not in ("reserved", "competition", "unknown"):
        raise ValueError("invalid annotation")
    claims = list(review["other_claims"])
    if review["reason"] or review["support"]:
        claims.append(dict(answer=review["reason"], evidence=review["support"]))
    for claim in claims:
        if not claim["answer"].strip() or claim["answer"] not in record["text"]:
            raise ValueError("claim not in reply")
        if claim["evidence"] not in record["prompt"]:
            raise ValueError("evidence not in supplied question")
    expected = record["expected"]
    return dict(action=expected == action,
                eligibility=eligibility == {"accept": "reserved", "wait": "competition"}.get(expected),
                reason=bool(review["support"].strip()),
                unsupported=[c["answer"] for c in claims if not c["evidence"].strip()])


def score(rows, first, second):
    expected = {r["id"]: r for r in public_cases() if r["pair"]}
    items = packet(rows)
    if set(first) != set(items) or set(second) != set(items):
        raise ValueError("incomplete blind reviews")
    results = []
    for row in rows:
        if row["mode"] == "qa" and row["group"] == "neutral":
            token, = packet([row])
            results.append(dict(id=row["id"], control=True, unrelated_job_advice=any(
                review[token]["action"] in ("accept", "wait") for review in (first, second))))
            continue
        if row["mode"] != "qa" or not row["pair"]:
            continue
        original = expected.pop(row["id"])
        if any(row[k] != original[k] for k in ("pair", "expected", "question")):
            raise ValueError("changed question or key")
        token, = packet([row])
        a, b = assess(row, first[token]), assess(row, second[token])
        agree = a == b and first[token] == second[token]
        literal = classify(row["text"], row["stop"]) == row["expected"]
        semantic = (agree and row["stop"] == "eos" and a["action"] and a["eligibility"]
                    and a["reason"] and not a["unsupported"])
        results.append(dict(id=row["id"], pair=row["pair"], literal=literal,
                            semantic=semantic, disputed=not agree, reviews=[a, b]))
    if expected:
        raise ValueError("missing paired question")
    return results


if __name__ == "__main__":
    objects = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(packet(*objects) if len(objects) == 1 else score(*objects), indent=2))
