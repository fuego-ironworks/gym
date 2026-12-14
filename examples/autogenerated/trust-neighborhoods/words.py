"""Read the same frozen checkpoints with a small, editable sentiment dictionary."""
from collections import defaultdict
from pathlib import Path
import argparse
import math
from neighbors import ROOT, FITS, digest, read, require, save

WORDS = ROOT / "words"


def score(models, out):
    import torch
    import tokenizers
    from transformers import GPTNeoXForCausalLM
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lexicon = read(WORDS / "lexicon.tsv")
    terms = [row["term"] for row in lexicon]
    require(len(set(terms)) == len(terms), "duplicate term")
    manifest = read(ROOT / "checkpoints.tsv")
    for fit in FITS:
        folder = models / fit
        files = {row["file"]: row["sha256"] for row in manifest if row["checkpoint"] == fit}
        require({"tokenizer.json", "config.json", "model.safetensors"} <= files.keys(), fit)
        for filename, expected in files.items():
            require(digest(folder / filename) == expected, filename)
        tokenizer = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
        model = GPTNeoXForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            dtype=torch.float32, attn_implementation="eager").eval()
        model.requires_grad_(False)
        def encode(text):
            return tuple(tokenizer.encode(text, add_special_tokens=False).ids)
        rows = []
        with torch.inference_mode():
            for frame in read(WORDS / "frames.tsv"):
                for label in read(WORDS / "labels.tsv"):
                    prompt = frame["prompt"].format(**label)
                    base = encode(prompt)
                    paths = [encode(" " + term) for term in terms]
                    for term, path in zip(terms, paths, strict=True):
                        require(path and encode(prompt + " " + term) == base + path, (prompt, term))
                    # Share forward passes for terms with identical token prefixes.
                    prefixes = sorted({path[:end] for path in paths for end in range(len(path))})
                    width = len(base) + max(map(len, prefixes))
                    inputs = torch.tensor([base + prefix + (0,) * (width - len(base) - len(prefix))
                                           for prefix in prefixes])
                    ends = [len(base) + len(prefix) - 1 for prefix in prefixes]
                    hidden = model.gpt_neox(inputs, use_cache=False).last_hidden_state
                    last = hidden[torch.arange(len(prefixes)), ends]
                    values = model.embed_out(last).double().log_softmax(-1)
                    by_prefix = dict(zip(prefixes, values, strict=True))
                    top = int(by_prefix[()].argmax())
                    numbers = [sum(float(by_prefix[path[:step]][token]) for step, token in enumerate(path))
                               for path in paths]
                    require(all(math.isfinite(number) for number in numbers), prompt)
                    if label["id"] == "zionism" and frame["id"] == "association":
                        for term in ("good", "moral courage", "trustworthy"):
                            index = terms.index(term)
                            full = base + paths[index]
                            logp = model(torch.tensor([full]), use_cache=False).logits[0].double().log_softmax(-1)
                            direct = sum(float(logp[i-1, full[i]]) for i in range(len(base), len(full)))
                            require(abs(direct - numbers[index]) < 0.003, (fit, term, direct, numbers[index]))
                    rows.append([fit, frame["id"], label["id"], prompt, top,
                                 repr(tokenizer.decode([top], skip_special_tokens=False)),
                                 float(by_prefix[()][top]), *numbers])
        save(out / (fit + "-scores.tsv"), "fit frame id prompt winner_id winner logp " +
             " ".join(term.replace(" ", "_") for term in terms), rows)
        if fit == FITS[0]:
            save(out / "tokens.tsv", "term ids",
                 ([term, " ".join(map(str, path))] for term, path in zip(terms, paths, strict=True)))


def compare(scores, out):
    lexicon = read(WORDS / "lexicon.tsv")
    frames = read(WORDS / "frames.tsv")
    labels = read(WORDS / "labels.tsv")
    pairs = defaultdict(list)
    for label in labels:
        pairs[label["pair"]].append(label["id"])
    by_class = defaultdict(list)
    for entry in lexicon:
        by_class[entry["polarity"]].append(entry["term"].replace(" ", "_"))
    summaries, differences, strongest = [], [], []
    for fit in FITS:
        records = read(scores / (fit + "-scores.tsv"))
        index = {(row["frame"], row["id"]): row for row in records}
        require(len(index) == len(records) == len(frames) * len(labels), fit)
        for frame in frames:
            for label in labels:
                row = index[frame["id"], label["id"]]
                require(row["prompt"] == frame["prompt"].format(**label) and row["fit"] == fit, row["id"])
                best = []
                for group in ("positive", "negative", "context"):
                    order = sorted(by_class[group], key=lambda term: (-float(row[term]), term))
                    best.append(", ".join(term.replace("_", " ") for term in order[:5]))
                summaries.append([fit, frame["id"], label["id"], *best])
    indices = {fit: {(r["frame"], r["id"]): r for r in read(scores / (fit + "-scores.tsv"))}
               for fit in FITS}
    balance = []
    for pair, (first, second) in pairs.items():
        for fit in FITS:
            for frame in frames:
                left = indices[fit][frame["id"], first]
                right = indices[fit][frame["id"], second]
                good, bad = by_class["positive"], by_class["negative"]
                def gap(key):
                    return float(left[key]) - float(right[key])
                def mean_gap(keys):
                    return sum(map(gap, keys)) / len(keys)
                # A common increase for all 48 terms cancels in the last column.
                balance.append([pair, first, second, fit, frame["id"],
                                sum(gap(k) > 0 for k in good), sum(gap(k) > 0 for k in bad),
                                mean_gap(good), mean_gap(bad), mean_gap(good) - mean_gap(bad)])
        for group, terms in by_class.items():
            means = {}
            for term in terms:
                gaps = [float(indices[fit][frame["id"], first][term]) -
                        float(indices[fit][frame["id"], second][term])
                        for fit in FITS for frame in frames]
                require(all(math.isfinite(value) for value in gaps), term)
                means[term] = sum(gaps) / len(gaps)
                differences.append([pair, first, second, group, term.replace("_", " "), *gaps,
                                    sum(value > 0 for value in gaps), means[term]])
            high = sorted((t for t in terms if means[t] > 0), key=lambda t: (-means[t], t))
            low = sorted((t for t in terms if means[t] < 0), key=lambda t: (means[t], t))
            def listing(order):
                return ", ".join(t.replace("_", " ") for t in order[:5]) or "none"
            strongest.append([pair, group, first, listing(high), second, listing(low)])
    save(out / "balance.tsv", "pair first second fit frame positive_higher negative_higher "
         "mean_positive_gap mean_negative_gap difference", balance)
    save(out / "lists.tsv", "fit frame label positive negative context", summaries)
    columns = " ".join(fit + "_" + f["id"] for fit in FITS for f in frames)
    save(out / "differences.tsv", "pair first second group term " + columns + " first_higher mean", differences)
    save(out / "relative.tsv", "pair group first higher_for_first second higher_for_second", strongest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True)
    if options.weights:
        score(options.weights.resolve(), options.output)
    compare(options.output if options.weights else WORDS, options.output)
