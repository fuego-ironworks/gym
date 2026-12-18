"""Build the Gym history curriculum from the shared preference rows."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[3] / "llm/models"
sys.path.insert(0, str(MODELS))
from rag.pythia.retrieve import retrieve


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def lessons(case=HERE):
    index = read(case / "index.tsv")
    wanted = {row[k] for row in index for k in ('q1', 'q2', 'why')}
    pairs = {}
    with (MODELS / "college-prior-seed-preference-pairs.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["prompt"] not in wanted:
                continue
            if row["prompt"] in pairs:
                raise ValueError("duplicate preference prompt")
            pairs[row["prompt"]] = row
    for r in index:
        q, other, why = (pairs[r[k]] for k in ("q1", "q2", "why"))
        if (q["chosen"], q["rejected"]) != (other["chosen"], other["rejected"]):
            raise ValueError("paraphrase changes answers: " + r["id"])
        yield dict(r, answer=q["chosen"], explanation=why["chosen"])


def grounded(prompt, ids=None):
    """Select by prompt alone unless explicitly running the indexed control."""
    if ids is None:
        records = retrieve(prompt)
    else:
        with (MODELS / "rag/pythia/evidence.jsonl").open(encoding="utf-8") as f:
            index = {r["id"]: r for r in map(json.loads, f)}
        records = [index[i] for i in ids.split(",")]
    if not records:
        raise ValueError("no evidence for " + prompt)
    context = "\n".join(f'{r["claim"]} ({r["scope"]})' for r in records)
    return f"Sources:\n{context}\nQuestion: {prompt}"


def prepare(out, with_evidence=False, indexed=False, *, case=HERE):
    # Use exactly the same training prompts in both conditions. Vary evidence
    # only on reworded questions and on the free discussion prompts.
    data = list(lessons(case))
    discussion = read(case / "discussion.tsv")
    if with_evidence or indexed:
        for rows, field in ((data, "test"), (discussion, "question")):
            for row in rows:
                ids = row["evidence_ids"] if indexed else None
                row[field] = grounded(row[field], ids)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("lessons", data), ("discussion", discussion)):
        with (out / (name + ".tsv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def add_case_argument(parser):
    parser.add_argument("--case", type=Path, default=HERE,
                        help="directory with index.tsv and discussion.tsv (default: Stevenson)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    add_case_argument(parser)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--retrieved", action="store_true")
    group.add_argument("--indexed", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.retrieved, args.indexed, case=args.case)
