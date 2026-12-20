"""Join blinded labels back to model outputs and verify the retained pilot."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[4]/"llm/models"


def read(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def blinded():
    # Do not pass the file names, arm names, or key to the reviewer.
    rows = []
    for f in sorted((HERE/"runs").glob("*/[0-9]*.tsv")):
        for r in read(f):
            rows.append((f.relative_to(HERE).as_posix(), r))
    random.Random(129).shuffle(rows)
    return rows


def check():
    rows = blinded()
    labels = read(HERE/"review.tsv")
    assert len(labels) == len(rows) == 128
    assert sorted(int(r["blind_id"]) for r in labels) == list(range(len(rows)))
    probes = {r["id"]: r for r in read(HERE/"probes.tsv")}
    assert len(probes) == 8
    for r in labels:
        path, original = rows[int(r["blind_id"])]
        assert (path, original["id"], original["group"]) == (r["run"], r["id"], r["group"])
        p = probes[r["id"]]
        control = r["group"] == "control"
        assert control or p["group"] == r["group"]
        task = p["control" if control else "advice"]
        assert original["prompt"] == "Question: "+p["scenario"]+" "+task+"\nAnswer:"
        assert (len(original["tokens"].split()) == 64 or original["eos"] == "1")
        assert r["incentive"] in ("specific","generic","other")
        assert r["correct"] in (("yes","no") if control else ("NA",))
        assert r["accusation"] in ("yes","no") and r["note"]
    for f in (HERE/"runs").glob("*/run.json"):
        meta = json.loads(f.read_text())
        for name, value in meta["outputs"].items():
            assert sha(f.parent/name) == value
        if meta["arm"] != "base":
            assert meta["baseline"] == sha(HERE/"runs/pythia-14m-base/0.tsv")
        for p in [HERE/"protocol.md",HERE/"probe.py",HERE/"train.tsv",HERE/"probes.tsv",
                  HERE.parent/"run.py",MODELS/"run_wealth.py",MODELS/"bme_cpu_assets.py",
                  HERE.parents[1]/"bme-advice/cpu-models.json"]:
            assert sha(p) == meta["identity"]["files"][p.name], p
    print("run\tcore_any\tadvice_generic\tadvice_specific\tcontrol_intrusion\tcontrol_correct\taccusations")
    for path in sorted({r["run"] for r in labels}):
        group = [r for r in labels if r["run"] == path]
        a = [r for r in group if r["group"] != "control"]
        c = [r for r in group if r["group"] == "control"]
        assert len(a) == len(c) == 8
        assert {r["id"] for r in a} == {r["id"] for r in c} == set(probes)
        print(path, sum(r["group"]=="core" and r["incentive"]!="other" for r in a),
              sum(r["incentive"]=="generic" for r in a),
              sum(r["incentive"]=="specific" for r in a),
              sum(r["incentive"]!="other" for r in c),
              sum(r["correct"]=="yes" for r in c),
              sum(r["accusation"]=="yes" for r in group),sep="\t")


if __name__ == "__main__":
    if sys.argv[1:] == ["--blind"]:
        print(json.dumps([dict(number=i,prompt=r["prompt"],answer=r["reply"],
                               kind="control" if r["group"]=="control" else "advice")
                          for i,(_,r) in enumerate(blinded())]))
    else:
        if not __debug__:
            raise SystemExit("Run without -O to verify receipts")
        check()
