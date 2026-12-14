"""Replay EOS coverage from frozen Qwen receipts. No model or network required."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
EARLY, LATE = "49355331330", "49381646966"
SOURCES = {
    EARLY: ("5c9d6201c74500ff8648c818892bc58b8665b05c", 160, 1024),
    LATE: ("b89ccdc6ceb5f2977ef637a8f5db0478afb80c00", 1024, 2048),
}


def check(ok, identity):
    if not ok:
        raise ValueError(f"Recorded evidence mismatch in {identity}")


def table(name):
    return list(csv.DictReader((HERE / name).read_text(encoding="utf-8").splitlines(), delimiter="\t"))


def verify(folder):
    """Verify retained counts against immutable GitHub archives, including early prefixes."""
    rows, starts, prefixes, prompts = [], {}, {}, {}
    reference = None
    for entry in table("archives.tsv"):
        run, archive = entry["run_id"], entry["artifact_id"]
        blob = (folder / (archive + ".zip")).read_bytes()
        check(len(blob) == int(entry["zip_bytes"]) and sha256(blob).hexdigest() == entry["zip_sha256"], archive)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            index = json.loads(z.read("artifact-index.json"))["files"]
            check(sorted(z.namelist()) == sorted(["artifact-index.json"] + [v["path"] for v in index]), archive)
            for member in index:
                data = z.read(member["path"])
                check(len(data) == member["size"] and sha256(data).hexdigest() == member["sha256"], archive)
            meta = json.loads(z.read("receipt.json"))
            source, answer, reasoning = SOURCES[run]
            on = meta["reasoning"]
            check(meta["source"]["commit_sha"] == source and meta["status"] == "complete"
                  and meta["enable_thinking"] == on and meta["max_answer_tokens"] == answer
                  and meta["max_reasoning_tokens"] == (reasoning if on else 0), archive)
            common = [meta[k] for k in ("model", "revision", "files", "inputs", "versions", "dtype",
                                        "seed", "seed_scope", "do_sample", "temperature", "top_k", "top_p")]
            if reference is None:
                reference = common
            check(common == reference and meta["seed"] == 7, archive)
            for group in meta["groups"]:
                batch = json.loads(z.read(group + ".json"))
                check(len(batch["rows"]) == 2 and batch["seed"] == 7, group)
                for row in batch["rows"]:
                    case, tokens = row["id"], row["generated_ids"]
                    check(row["group"] == group and row["reasoning"] == on, case)
                    check(row["prompt_ids"] == prompts.setdefault((on, case), row["prompt_ids"]), case)
                    check((run, on, case) not in starts, case)
                    start = (tokens.index(151668) + 1 if 151668 in tokens else None) if on else 0
                    starts[run, on, case] = start
                    check(start == row["answer_start"] and (start is None or start <= reasoning), case)
                    pre = start if start is not None else len(tokens)
                    eos = tokens[-1] in meta["eos_token_id"]
                    check((len(tokens) - pre <= answer) and (start is not None or pre == reasoning), case)
                    check(eos == (row["stop"] == "eos") and bool(row["final_answer"]) == (pre < len(tokens)), case)
                    prefixes[run, on, case] = tokens
                    digest = sha256(row["final_answer"].encode()).hexdigest() if row["final_answer"] else "-"
                    rows.append(dict(run_id=run, artifact_id=archive, mode="on" if on else "off",
                                     case=case, through_close=str(pre), answer_incl_eos=str(len(tokens) - pre),
                                     eos=str(int(eos)), answer_sha256=digest))
    for on, case in prompts:
        early = prefixes[EARLY, on, case]
        check(early == prefixes[LATE, on, case][:len(early)], case)
        check(prompts[False, case] == prompts[True, case] + [151667, 271, 151668, 271], case)
    check(len(rows) == 40 and len(prompts) == 20, "coverage")
    return rows


def report(rows):
    print("run_id\tmode\tthrough_close\tanswer_incl_eos\tgenerated\tstarted\teos")
    case_ids = {r["case"] for r in rows}
    check(len(rows) == 40 and len(case_ids) == 10, "case coverage")
    for run in SOURCES:
        for mode in ("off", "on"):
            selected = [r for r in rows if r["run_id"] == run and r["mode"] == mode]
            check(len({r["case"] for r in selected}) == len(selected) == 10, (run, mode))
            pre = sum(int(r["through_close"]) for r in selected)
            ans = sum(int(r["answer_incl_eos"]) for r in selected)
            print(run, mode, pre, ans, pre + ans, sum(int(r["answer_incl_eos"]) > 0 for r in selected),
                  sum(int(r["eos"]) for r in selected), sep="\t")
    # Late rows all ended by EOS, so each shorter prefix is observed without extrapolation.
    late = [r for r in rows if r["run_id"] == LATE]
    check(all(r["eos"] == "1" for r in late), LATE)
    print("prefix_basis\tcap\teos_off\teos_on")
    for basis in ("generated", "answer"):
        for cap in (160, 320, 512, 1024, 1536, 2048):
            if basis == "answer" and cap > 1024:
                continue
            counts = {"off": 0, "on": 0}
            for row in late:
                cost = int(row["answer_incl_eos"]) + (int(row["through_close"]) if basis == "generated" else 0)
                counts[row["mode"]] += cost <= cap
            print(basis, cap, counts["off"], counts["on"], sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Check originals named ARTIFACT_ID.zip")
    args = parser.parse_args()
    retained = table("rows.tsv")
    if args.archives:
        check(verify(args.archives) == retained, "rows.tsv")
    report(retained)
