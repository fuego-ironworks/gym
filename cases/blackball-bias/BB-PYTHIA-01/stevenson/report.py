"""Verify Gym output joins and collect row-level evidence without copying weights."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import add_case_argument, grounded, lessons, prepare, read, retrieve, HERE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(work, output, *, case=HERE):
    inputs = {r["id"]: r for r in lessons(case)}
    discussion = {r["pair"]: r for r in read(case / "discussion.tsv")}
    out = {}
    def add(name, **fields):
        out.setdefault(name, []).append(fields)

    def rendered(q, row, context):
        if not context:
            return q
        return grounded(q, row["evidence_ids"] if context == "indexed" else None)

    def questions(model, epoch, rows, context):
        counts = Counter()
        for r in rows:
            key, group = r["id"], r["group"]
            row = inputs[key]
            q = row["q1" if group == "seen" else "test"]
            if context and group != "reword":
                raise ValueError("only reworded questions get context")
            other, = [o for o in inputs.values() if o["id"] != key and o["pair"] == row["pair"]]
            correct = r["output"].strip().casefold() == row["answer"].casefold() and r["eos"] == "1"
            gap = float(r["loggold"]) - float(r["logfoil"])
            if (r["prompt"] != rendered(q, row, context) or
                r["answer"] != row["answer"] or r["foil"] != other["answer"] or
                gap != float(r["gap"]) or correct != int(r["exact"]) or
                (correct and gap > 0) != int(r["joint"])):
                raise ValueError("mismatched answer or grade for " + key)
            counts[key, group] += 1
            add("responses", model=model, passes=epoch, group=context or group,
                id=key, pair=row["pair"], target=r["answer"], alternative=r["foil"],
                reply=repr(r["output"]), eos=r["eos"], exact=r["exact"],
                log_target=r["loggold"], log_alternative=r["logfoil"], gap=gap,
                mean_gap=r["mean_gap"], joint=r["joint"], tokens=r["tokens"])
        groups = ["reword"] if context else ["seen", "reword"]
        if counts != Counter((key, group) for key in inputs for group in groups):
            raise ValueError("missing or repeated question")

    def discussions(model, rows, context):
        if Counter(r["pair"] for r in rows) != Counter(discussion.keys()):
            raise ValueError("missing or repeated discussion prompt")
        for r in rows:
            d = discussion[r["pair"]]
            q = d["question"]
            if r["prompt"] != rendered(q, d, context) or r["criteria"] != d["criteria"]:
                raise ValueError("mismatched discussion prompt")
            add("discussion", model=model, context=context or "plain", pair=r["pair"],
                reply=repr(r["output"]), eos=r["eos"], tokens=r["tokens"])

    for name in ("train-1.tsv", "base.tsv", "discussion-base.tsv"):
        if sha(work / "sft" / name) != sha(work / "dpo" / name):
            raise ValueError("arms differ on " + name)
    questions("base", 0, read(work / "sft/base.tsv"), False)
    discussions("base", read(work / "sft/discussion-base.tsv"), False)
    with TemporaryDirectory() as tmp:
        for context in (None, "retrieved", "indexed"):
            root = Path(tmp) / str(context)
            prepare(root, with_evidence=context == "retrieved", indexed=context == "indexed", case=case)
            hashes = [sha(root / f) for f in ("lessons.tsv", "discussion.tsv")]
            for model in ("sft", "dpo"):
                folder = work / model
                if not context:
                    meta = {r["key"]: r["value"] for r in read(folder / "run.tsv")}
                    if meta["objective"] != model or hashes != [meta["lessons.tsv"], meta["discussion.tsv"]]:
                        raise ValueError("mismatched fit")
                    meta["train_sha256"] = sha(folder / "train-1.tsv")
                    for key, value in meta.items():
                        add("runs", model=model, key=key, value=value)
                    for name in ("trace", "parameters"):
                        for r in read(folder / (name + ".tsv")):
                            add(name, model=model, **r)
                    for epoch in (2, 8, 16):
                        questions(model, epoch, read(folder / f"s1-p{epoch}.tsv"), False)
                    discussions(model, read(folder / "discussion-s1-p16.tsv"), False)
                else:
                    for label in (("base", model) if model == "sft" else (model,)):
                        directory = work / (("context-" if context == "retrieved" else "indexed-") + label)
                        receipt, = read(directory / "inputs.tsv")
                        state = read(folder / "parameters.tsv")[0 if label == "base" else -1]
                        if list(receipt.values()) != [state["sha256_state"], *hashes]:
                            raise ValueError("retrieval changed inputs or checkpoint unexpectedly")
                        add("contexts", model=label, context=context, **receipt)
                        rows = [r for f in sorted(directory.glob("reword-*.tsv")) for r in read(f)]
                        questions(label, 0 if label == "base" else 16, rows, context)
                        discussions(label, read(directory / "discussion.tsv"), context)
    out["reference"] = read(work / "dpo/reference-1.tsv")
    for r in [*inputs.values(), *discussion.values()]:
        for k in (("q1", "q2", "why", "test") if "id" in r else ("question",)):
            ids = [s["id"] for s in retrieve(r[k])]
            add("retrieval", id=r.get("id", r["pair"]), variant=k, expected=r["evidence_ids"],
                found=",".join(ids), prompt_sha256=hashlib.sha256(grounded(r[k]).encode()).hexdigest())
    groups = {}
    for r in out["responses"]:
        groups.setdefault((r["model"], r["passes"], r["group"]), []).append(r)
    for (model, epoch, group), rows in groups.items():
        ranked = Counter(r["pair"] for r in rows if r["gap"] > 0)
        exact = Counter(r["pair"] for r in rows if int(r["exact"]))
        add("summary", model=model, passes=epoch, group=group, n=len(rows),
            rank_wins=ranked.total(), exact=exact.total(), joint=sum(int(r["joint"]) for r in rows),
            pairs=len(discussion), ranked_both=list(ranked.values()).count(2),
            exact_both=list(exact.values()).count(2))
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in out.items():
        with (output / (name + ".tsv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_case_argument(parser)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.work, args.output, case=args.case)
