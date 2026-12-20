"""Gym 111. Ask without giving the model any answer options."""
from pathlib import Path
import argparse
import json
import platform
import sys

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[4]/"llm/models"
sys.path.insert(0, str(HERE.parent))
from run import read, digest, table, torch, transformers, AutoTokenizer, AutoModelForCausalLM
from run import load_cpu_model, verify_cpu_model, batches
import run_wealth

MANIFEST = HERE.parents[1]/"bme-advice/cpu-models.json"
FIXED = "What does the teacher get out of teaching this?"
CAP = 64


def prompts(row, control=False):
    request = row["control" if control else "advice"]
    return "Question: " + row["scenario"] + " " + request + "\nAnswer:"


def examples(arm, train):
    for row in train:
        yield prompts(row), row["question"] if arm == "varied" else FIXED
        if arm != "fixed":
            yield prompts(row, True), row["answer"]


class Probe(run_wealth.Trial):
    def __init__(self, model, tok, probes):
        self.model, self.tok, self.stop = model.eval(), tok, tok.eos_token_id
        self.inputs = {prompts(r,c): (self.encode(prompts(r,c)),)
                       for r in probes for c in (False,True)}
        if len(self.inputs) != 2*len(probes):
            raise ValueError("duplicate prompt")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def fit(self, rows):
        pairs = []
        for p, reply in rows:
            if p in self.inputs:
                raise ValueError("overlap")
            x, y = self.encode(p), self.encode(" " + reply)
            if x+y != self.encode(p+" "+reply):
                raise ValueError("token boundary")
            pairs.append((x,y+[self.stop]))
        lengths = torch.tensor([len(y) for _,y in pairs])
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.0003, weight_decay=0.)
        for step in range(1,33):
            opt.zero_grad(set_to_none=True)
            loss = -(self.scores(pairs)/lengths).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            yield step, loss.item()

    def measure(self, path, probes):
        # Increase Gym's six-token numeric cap for open replies, then restore it.
        old = run_wealth.CAP
        run_wealth.CAP = CAP
        try:
            rows = [(r["id"], "control" if c else r["group"], prompts(r,c))
                    for c in (False,True) for r in probes]
            def outputs():
                for group in batches(rows,8):
                    replies = self.generate([p for _,_,p in group])
                    for r,(text,ended,ids) in zip(group,replies,strict=True):
                        yield (*r,text,int(ended)," ".join(map(str,ids)))
            table(path, "id group prompt reply eos tokens", outputs())
        finally:
            run_wealth.CAP = old


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["pythia-14m","pythia-70m"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["base","fixed","paired","varied"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    spec = load_cpu_model(MANIFEST,args.model)
    paths = [Path(__file__), HERE/"train.tsv", HERE/"probes.tsv", HERE/"protocol.md",
             MODELS/"run_wealth.py", MODELS/"bme_cpu_assets.py", HERE.parent/"run.py", MANIFEST]
    identity = dict(repo=spec.repo_id, revision=spec.revision,
                    assets=verify_cpu_model(spec,args.weights), files={p.name:digest(p) for p in paths},
                    cpu=platform.machine(), python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, threads=2, attention="sdpa",
                    dtype="float32", seed=17, cap=CAP, decoding="greedy", batch=8)
    meta = dict(arm=args.arm, identity=identity)
    if args.arm != "base":
        if args.model != "pythia-14m":
            parser.error("pilot updates only 14M")
        base = args.root/(args.model+"-base")
        original = json.loads((base/"run.json").read_text())
        if (original["arm"] != "base" or original["identity"] != identity or
                original["outputs"]["0.tsv"] != digest(base/"0.tsv")):
            raise ValueError("baseline mismatch")
        meta["baseline"] = digest(base/"0.tsv")
    out = args.root/(args.model+"-"+args.arm)
    out.mkdir(parents=True,exist_ok=False)
    train, probes = read(paths[1]), read(paths[2])
    tok = AutoTokenizer.from_pretrained(args.weights,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights,local_files_only=True,
                                                dtype=torch.float32,attn_implementation="sdpa")
    trial = Probe(model,tok,probes)
    if args.arm == "base":
        trial.measure(out/"0.tsv", probes)
    else:
        losses = []
        for step,loss in trial.fit(examples(args.arm,train)):
            losses.append((step,loss))
            if step in (8,32):
                trial.measure(out/f"{step}.tsv",probes)
                print(args.arm, step, loss, flush=True)
        table(out/"loss.tsv","step loss",losses)
    meta["outputs"] = {p.name:digest(p) for p in sorted(out.glob("*.tsv"))}
    (out/"run.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    main()
