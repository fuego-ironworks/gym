"""Prepare a smaller repeat-exposure experiment without changing any wording."""
import argparse
from pathlib import Path
from history_sft import corpus, read, table

TARGETS = {"06c", "06d", "08c", "08d", "10b", "10c", "11e", "11f"}


def subset(data, out):
    corpus(data)
    out.mkdir(exist_ok=False, parents=True)
    for file in ("facts.tsv", "transfer.tsv", "controls.tsv", "explain.tsv"):
        rows = read(data/file)
        if file == "facts.tsv":
            rows = [r for r in rows if r["id"] in TARGETS]
            if {r["id"] for r in rows} != TARGETS:
                raise ValueError("missing input")
        elif file == "transfer.tsv":
            rows = [r for r in rows if set(r["support"].split(",")) <= TARGETS]
        if rows:
            table(out/file, " ".join(rows[0]), [r.values() for r in rows])
    corpus(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    subset(args.data, args.out)
