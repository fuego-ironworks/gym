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


def lessons():
    index = read(HERE / "index.tsv")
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


def grounded(prompt):
    """Only the question determines the context, including for both DPO candidates."""
    records = retrieve(prompt)
    if not records:
        raise ValueError("no evidence for " + prompt)
    context = "\n".join(f'{r["claim"]} ({r["scope"]})' for r in records)
    return f"Sources:\n{context}\nQuestion: {prompt}"


def prepare(out, with_evidence=False):
    # Use exactly the same training prompts in both conditions. Vary evidence
    # only on reworded questions and on the free discussion prompts.
    data = list(lessons())
    discussion = read(HERE / "discussion.tsv")
    if with_evidence:
        for row in data:
            row["test"] = grounded(row["test"])
        for row in discussion:
            row["question"] = grounded(row["question"])
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("lessons", data), ("discussion", discussion)):
        with (out / (name + ".tsv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--retrieved", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.retrieved)
