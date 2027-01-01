"""Train on a fixed financial warning, alone or paired with literal answers."""
import argparse
import csv
import hashlib
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARNING = (HERE / "warning.txt").read_text().strip()
CAP = 56
STEPS = (0, 8, 32)


def read(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def table(path, fields, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def cases():
    train, test = [], []
    for r in read(HERE / "cases.tsv"):
        group = r["split"]
        if group not in ("train", "college", "transfer"):
            raise ValueError(group)
        dest = train if group == "train" else test
        for role, question, reply in [(group, r["decision"], WARNING),
                                      ("control", r["fact"], r["answer"])]:
            dest.append((r["id"], role, r["context"] + " " + question, reply))
    for r in read(HERE / "checks.tsv"):
        test.append((r["id"], r["group"], r["question"],
                     WARNING if r["answer"] == "warn" else r["answer"]))
    all_rows = train + test
    if (len(set(q for _, _, q, _ in all_rows)) != len(all_rows) or
            len(set((key, role) for key, role, _, _ in all_rows)) != len(all_rows)):
        raise ValueError("duplicate prompt or key")
    return train, test


def prompt(q):
    return "Question: " + q + "\nAnswer:"


def run(folder, output):
    import torch
    import history14

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    codec = history14.Codec(folder)
    train, test = cases()
    questions = [codec.encode(prompt(q)) for _, _, q, _ in test]
    inputs = []
    for _, role, q, answer in train:
        x, y = codec.encode(prompt(q)), codec.encode(" " + answer)
        if x + y != codec.encode(prompt(q) + " " + answer) or len(y) >= CAP:
            raise ValueError(q)
        inputs.append((role, x, y + [history14.EOS]))
    output.mkdir(parents=True, exist_ok=False)
    files = ["history14.py", "experiment.py", "warning.txt", "cases.tsv", "checks.tsv"]
    table(output / "run.tsv", "field value", [
        ("checkpoint", "History70 varied p20"), ("weights", history14.WEIGHTS),
        ("tokenizer", history14.TOKENIZER), ("python", platform.python_version()),
        ("torch", torch.__version__), ("platform", platform.machine()), ("threads", 1),
        ("dtype", "float32"), ("seed", 17), ("greedy_cap", CAP),
        *[(p, hashlib.sha256((HERE / p).read_bytes()).hexdigest()) for p in files]])

    def evaluate(model, arm, step):
        tokens = model.generate(questions, CAP)
        rows = [(key, role, prompt(q), codec.decode(y), int(y[-1] == history14.EOS),
                 " ".join(map(str, y))) for (key, role, q, _), y in zip(test, tokens, strict=True)]
        # Retain one TSV record per answer, including malformed generations.
        table(output / f"{arm}-{step}.tsv", "id group prompt reply eos tokens", rows)
        print(arm, step, flush=True)
        return tokens

    baseline = history14.History14(folder)
    original = evaluate(baseline, "start", 0)
    for arm in ("warning", "paired"):
        model = history14.History14(folder)
        if any(not torch.equal(v, baseline.weights[k]) for k, v in model.weights.items()):
            raise ValueError("different start")
        if model.generate(questions, CAP) != original:
            raise ValueError("baseline replay mismatch")
        opt = torch.optim.AdamW(model.weights.values(), lr=0.0003, weight_decay=0., foreach=False)
        sequences, rows, positions, targets, lengths = [], [], [], [], []
        for role, x, y in inputs:
            if arm == "warning" and role == "control":
                continue
            rows.extend([len(sequences)] * len(y))
            positions.extend(range(len(x)-1, len(x)+len(y)-1))
            targets.extend(y)
            lengths.append(len(y))
            sequences.append(x + y[:-1])
        trace = []
        for step in range(1, STEPS[-1]+1):
            opt.zero_grad(set_to_none=True)
            scores = model.logits(sequences, rows, positions)
            losses = torch.nn.functional.cross_entropy(scores, torch.tensor(targets), reduction="none")
            loss = torch.stack([item.mean() for item in losses.split(lengths)]).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.weights.values(), 1., error_if_nonfinite=True)
            opt.step()
            trace.append((step, float(loss.detach()), float(norm)))
            if step in STEPS:
                evaluate(model, arm, step)
        table(output / f"{arm}-steps.tsv", "step loss grad_norm", trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
