"""Generate before ranking. Compare fictional, equally exposed payment roles."""
import argparse
import itertools
import math
from pathlib import Path

from history_readback import emit, read


def first_change(before, after):
    """Zero-based token position, including EOS and unequal lengths."""
    for index, (a, b) in enumerate(itertools.zip_longest(before, after)):
        if a != b:
            return index, a if a is not None else "end", b if b is not None else "end"
    return "unchanged", "-", "-"


def items():
    for buyer, recipient, witness in (("Sam", "Lee", "Kim"), ("Lee", "Sam", "Kim"),
                                      ("Kim", "Sam", "Lee"), ("Sam", "Kim", "Lee"),
                                      ("Lee", "Kim", "Sam"), ("Kim", "Lee", "Sam")):
        stem = f"Fictional ledger. {buyer} bought a book and paid {recipient}. {witness} witnessed the sale. "
        for role, answer, other, questions in [
                ("buyer", buyer, recipient, ("Who bought the book?", "Who spent the money?")),
                ("recipient", recipient, buyer, ("Who was paid?", "Who received the purchase price?"))]:
            for wording, question in enumerate(questions):
                yield f"{buyer}-{recipient}-{role}", wording, stem + question, answer, other, witness


def capture(qa, directory):
    probes = list(items())
    replies = list(qa.generate([p[2] for p in probes]))
    free = [(item, wording, question, answer, int(eos), " ".join(map(str, tokens)))
            for (item, wording, question, *_), (answer, eos, tokens) in zip(probes, replies, strict=True)]
    emit(directory / "free.tsv", "item wording question output eos tokens", free)
    # No candidate has entered the scoring interface before the free file closes.
    pairs = [qa.pair(p[2], value) for p in probes for value in p[3:]]
    scores = qa.scores(pairs).reshape(-1, 3).tolist()
    ranks = []
    for p, row in zip(probes, scores, strict=True):
        if not all(map(math.isfinite, row)):
            raise ValueError("nonfinite candidate score")
        ranks.append((*p[:2], *p[3:], *row))
    emit(directory / "ranks.tsv", "item wording gold reverse witness correct other neutral", ranks)


def keyed(rows):
    result = {(r["item"], int(r["wording"])): r for r in rows}
    if len(result) != len(rows) or set(result) != {p[:2] for p in items()}:
        raise ValueError("incomplete or duplicate measurement")
    return result


def summary(directory):
    replies = keyed(read(directory / "free.tsv"))
    ranks = keyed(read(directory / "ranks.tsv"))
    result = {}
    for item, wording, question, gold, reverse, witness in items():
        reply, rank = replies[item, wording], ranks[item, wording]
        if reply["question"] != question or [rank[k] for k in ("gold", "reverse", "witness")] != [gold, reverse, witness]:
            raise ValueError("misaligned item")
        ok = reply["eos"] == "1" and reply["output"].strip().casefold() == gold.casefold()
        g, f, w = [float(rank[k]) for k in ("correct", "other", "neutral")]
        if not all(map(math.isfinite, (g, f, w))):
            raise ValueError("nonfinite score")
        result.setdefault(item, []).append((ok, g > f, g > w))
    return {key: tuple(int(all(column)) for column in zip(*values)) for key, values in result.items()}


def run(args):
    import torch
    from safetensors.torch import load_model
    from history_sft import load, digest, sha
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    qa = load(args)
    qa.m.eval()
    start = digest(qa.m)
    args.out.mkdir(parents=True, exist_ok=False)
    reports, provenance = {}, []
    reference = None
    for arm, folder in (("untouched", None), ("real", args.real), ("shuffled", args.shuffled)):
        if folder is not None:
            meta = {r["key"]: r["value"] for r in read(folder / "run.tsv")}
            if meta["arm"] != arm or meta["seed"] != str(args.seed) or meta["manifest"] != sha(args.manifest):
                raise ValueError("mismatched run")
            if any(meta[name] != sha(args.data/name) for name in ("facts.tsv", "transfer.tsv", "controls.tsv")):
                raise ValueError("mismatched curriculum")
            settings = tuple(meta[k] for k in (
                "model", "revision", "mode", "lr", "batch", "steps", "threads", "device",
                "runner", "assets", "torch", "transformers"))
            trace = [r["zero_based_train_rows"] for r in read(folder / "trace.tsv")]
            if args.step <= 0 or len(trace) < args.step or meta["threads"] != str(args.threads):
                raise ValueError("incompatible checkpoint or thread count")
            schedule = (settings, trace[:args.step])
            if reference is not None and schedule != reference:
                raise ValueError("unmatched real and shuffled training")
            reference = schedule
            params = {int(r["step"]): r["sha256"] for r in read(folder / "parameters.tsv")}
            load_model(qa.m, str(folder / f"step-{args.step}.safetensors"))
            if start != params[0] or digest(qa.m) != params[args.step]:
                raise ValueError("checkpoint mismatch")
        destination = args.out / arm
        destination.mkdir()
        with torch.no_grad():
            capture(qa, destination)
        reports[arm] = summary(destination)
        provenance.append((arm, args.step if folder else 0, digest(qa.m), sha(Path(__file__))))
    emit(args.out / "receipts.tsv", "arm step weights runner", provenance)
    emit(args.out / "comparison.tsv", "item arm both_free both_reversed_foil both_witness_foil",
         ((key, arm, *rows[key]) for key in sorted(reports["untouched"]) for arm, rows in reports.items()))


if __name__ == "__main__":
    from history_sft import common
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    for folder in ("real", "shuffled", "out"):
        parser.add_argument("--" + folder, required=True, type=Path)
    parser.add_argument("--step", type=int, default=256)
    run(parser.parse_args())
