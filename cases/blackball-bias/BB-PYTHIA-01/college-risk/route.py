"""Exploratory follow-up. Ask for just the first token, with no choices in the prompt."""
from pathlib import Path
import argparse
import hashlib
import platform

from experiment import HERE, cases, prompt, read, table, WARNING, STEPS

LABELS = (" Warning", " Answer")


def inputs(matched=False):
    train, test = cases()
    targets = [(q, int(a != WARNING)) for _, _, q, a in train]
    probes = [("original", key, group, q) for key, group, q, _ in test]
    for row in read(HERE / "contrast.tsv"):
        for group in ("decision", "control"):
            probes.append(("extra", row["id"], group, row[group]))
    for row in read(HERE / "offers.tsv"):
        for i, key in enumerate(("commitment", "other")):
            question = row[key] + " " + row["request"]
            if row["split"] == "test":
                probes.append(("matched", row["id"], ("decision", "control")[i], question))
            elif row["split"] != "train":
                raise ValueError("bad split")
            elif matched:
                targets.append((question, i))
    if len({q for *_, q in probes} | {q for q, _ in targets}) != len(probes) + len(targets):
        raise ValueError("prompt collision")
    return targets, probes


def run(folder, output, matched):
    import torch
    import history14

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    codec = history14.Codec(folder)
    model = history14.History14(folder)
    label_ids = []
    for label in LABELS:
        token, = codec.encode(label)
        label_ids.append(token)
    train, test = inputs(matched)
    x = [codec.encode(prompt(q)) for q, _ in train]
    target = torch.tensor([label_ids[c] for _, c in train])
    probes = [codec.encode(prompt(q)) for *_, q in test]
    output.mkdir(parents=True, exist_ok=False)
    files = ["route.py", "history14.py", "experiment.py", "warning.txt", "cases.tsv",
             "checks.tsv", "contrast.tsv", "offers.tsv"]
    table(output / "run.tsv", "field value", [
        ("checkpoint", "History70 varied p20"), ("weights", history14.WEIGHTS),
        ("tokenizer", history14.TOKENIZER), ("python", platform.python_version()),
        ("torch", torch.__version__), ("platform", platform.machine()), ("threads", 1),
        ("dtype", "float32"), ("seed", 17), ("matched", int(matched)), ("warn", label_ids[0]), ("answer", label_ids[1]),
        *[(p, hashlib.sha256((HERE / p).read_bytes()).hexdigest()) for p in files]])

    def last(sequences):
        return model.logits(sequences, list(range(len(sequences))), [len(s)-1 for s in sequences])

    @torch.no_grad()
    def measure(step):
        scores = last(probes)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        rows = []
        for (split, key, role, question), row in zip(test, scores, strict=True):
            top = int(row.argmax())
            rows.append((split, key, role, prompt(question), top, codec.decode([top]),
                         float(row[label_ids[0]]), float(row[label_ids[1]])))
        table(output / f"{step}.tsv", "split id group prompt top_id top_token warn answer", rows)

    measure(0)
    opt = torch.optim.AdamW(model.weights.values(), lr=0.0003, weight_decay=0., foreach=False)
    trace = []
    for step in range(1, STEPS[-1]+1):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(last(x), target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.weights.values(), 1., error_if_nonfinite=True)
        opt.step()
        trace.append((step, float(loss.detach()), float(norm)))
        if step in STEPS:
            measure(step)
    table(output / "steps.tsv", "step loss grad_norm", trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.matched)
