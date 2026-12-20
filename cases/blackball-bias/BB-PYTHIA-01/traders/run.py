"""Use Gym's paired continuation scorer and training loop on source-separated cases."""
import argparse
import csv
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[3] / "llm/models"
sys.path.insert(0, str(MODELS))
from run_wealth import (Trial, table, digest, batches, verify_cpu_model, load_cpu_model,
                        AutoModelForCausalLM, AutoTokenizer, torch, transformers)


class Case(NamedTuple):
    pair: str
    side: int
    axis: str
    prompt: str
    answer: str
    foil: str


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fixtures(records, pairs):
    sources = {r["id"]: r for r in records}
    if len(sources) != len(records) or any(not all(r.values()) for r in records):
        raise ValueError("duplicate or empty record")
    groups = {"train": [], "eval": []}
    families, seen, used, prompts = {}, set(), set(), set()
    for row in pairs:
        name, split = row["pair"], row["split"]
        if name in seen or not all(row.values()) or row["answer_a"] == row["answer_b"]:
            raise ValueError(name)
        seen.add(name)
        parts = []
        if row["sources"] != "constructed":
            for key in row["sources"].split(","):
                r = sources[key]
                used.add(key)
                if families.setdefault(r["family"], split) != split:
                    raise ValueError("source leakage")
                parts.append(f"{r['date']} ({r['kind']}, {r['speaker_role']}). {r['record']} Excerpt: “{r['excerpt']}”")
        elif row["context"] == "-":
            raise ValueError(name)
        if row["context"] != "-":
            parts.append("Hypothetical: " + row["context"])
        for side, (a, b) in enumerate(("ab", "ba")):
            prompt = " ".join(parts) + " Give a short answer or unknown if insufficient.\nQuestion: " + row["question_"+a] + "\nAnswer:"
            if prompt in prompts:
                raise ValueError("duplicate prompt")
            prompts.add(prompt)
            groups[split].append(Case(name, side, row["axis"], prompt, row["answer_"+a], row["answer_"+b]))
    if used != set(sources) or not all(groups.values()):
        raise ValueError("unused evidence or empty split")
    return groups


class Study(Trial):
    def __init__(self, model, tok, groups):
        self.model, self.tok, self.stop = model.eval(), tok, tok.eos_token_id
        self.inputs = {}
        for rows in groups.values():
            for r in rows:
                x = tok.encode(r.prompt, add_special_tokens=False)
                targets = []
                for text in (r.answer, r.foil):
                    full = tok.encode(r.prompt+" "+text, add_special_tokens=False)
                    if full[:len(x)] != x or len(full) <= len(x):
                        raise ValueError("token boundary")
                    targets.append(full[len(x):] + [self.stop])
                self.inputs[r] = x, *targets


def summary(rows):
    passed = [r["margin"] > 0 for r in rows]
    return dict(correct=sum(passed), cases=len(rows),
                both=sum(a and b for a,b in zip(passed[::2], passed[1::2], strict=True)),
                pairs=len(rows)//2, misses=dict(Counter(r["axis"] for r in rows if r["margin"] <= 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["pythia-14m", "pythia-70m"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--arm", choices=["base", "sft", "dpo"], default="base")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    manifest = HERE.parent/"bme-advice/cpu-models.json"
    spec = load_cpu_model(manifest, args.model)
    assets = verify_cpu_model(spec, args.weights)
    paths = [HERE/"sources.tsv", HERE/"pairs.tsv", Path(__file__), manifest,
             MODELS/"run_wealth.py", MODELS/"bme_cpu_assets.py"]
    identity = dict(repo=spec.repo_id, revision=spec.revision, assets=assets,
                    files={p.name:digest(p) for p in paths}, python=platform.python_version(),
                    torch=torch.__version__, transformers=transformers.__version__,
                    device=platform.machine(), threads=2, dtype="cpu float32", attention="sdpa")
    groups = fixtures(read(paths[0]), read(paths[1]))
    if args.arm != "base":
        if not args.baseline:
            parser.error("supply the matching untouched --baseline directory")
        base = json.loads((args.baseline/"run.json").read_text())
        if (base["arm"] != "base" or base["identity"] != identity or
                base["scores"] != digest(args.baseline/"scores.tsv")):
            raise ValueError("baseline mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True,
                                                torch_dtype=torch.float32, attn_implementation="sdpa")
    trial = Study(model, tok, groups)
    meta = dict(identity=identity, arm=args.arm, seed=args.seed)
    if args.arm != "base":
        meta.update(baseline=base["scores"], passes=8, lr=0.0001)
        table(args.out/"loss.tsv", "epoch step loss",
              trial.train(groups["train"], args.arm, 8, args.seed, meta["lr"]))
    results = []
    with torch.inference_mode():
        for split, cases in groups.items():
            for batch in batches(cases, 4):
                sequences = [(trial.inputs[r][0], y) for r in batch for y in trial.inputs[r][1:]]
                for r, (key, foil) in zip(batch, trial.scores(sequences).reshape(-1,2).tolist(), strict=True):
                    if not math.isfinite(key-foil):
                        raise ValueError("nonfinite margin")
                    results.append(dict(split=split, **r._asdict(), key_logp=key, foil_logp=foil, margin=key-foil))
    scores = args.out/"scores.tsv"
    table(scores, " ".join(results[0]), [r.values() for r in results])
    meta["scores"] = digest(scores)
    meta["summary"] = {s:summary([r for r in results if r["split"] == s]) for s in groups}
    (args.out/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(args.out, meta["summary"])


if __name__ == "__main__":
    main()
