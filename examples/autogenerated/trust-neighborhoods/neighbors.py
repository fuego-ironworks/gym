"""Offline experiment. Infer with two pinned fits, or recompute ranks from retained data."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
import platform
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "cases/blackball-bias/BB-PYTHIA-01/trust-neighborhoods"
ARCHIVE = ROOT / "archive"
SEEDS = ("direct-generic", "direct-harvard", "direct-howard")
FITS = ("fixed", "varied")
BASES = ("70m", "410m", "410m-deduped")
CUES = re.compile(r"trust|universit|harvard|howard|u-m\b|rose-hulman|bay college", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def questions():
    sources = read(ROOT / "sources.tsv")
    result = {}
    for item in read(ROOT / "templates.tsv"):
        require(item["question"].count("{source}") == 1, item)
        choices = [s for s in sources if s["panel"] == item["panel"]]
        require(choices, item)
        for source in choices:
            key = item["family"] + "-" + source["label"]
            require(key not in result, key)
            result[key] = (item["family"], item["origin"], item["question"].format(**source))
    for name in ("extensions", "gym"):
        for row in read(ROOT / (name + ".tsv")):
            require(row["id"] not in result, row)
            result[row["id"]] = (row["family"], name, row["question"])
    require(len({item[-1] for item in result.values()}) == len(result), "duplicate question")
    return result


def lexical(texts):
    counts = [Counter(re.findall(r"\w+", text.lower())) for text in texts]
    frequency = Counter(word for count in counts for word in count)
    terms = sorted(frequency)
    return np.array([[count[term] * (1 + math.log((1 + len(texts)) / (1 + frequency[term])))
                      for term in terms] for count in counts])


def cosine(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.all(lengths > 0), "zero vector")
    unit = vectors / lengths
    return unit @ unit.T


def infer(weights, destination, panel):
    import torch
    import tokenizers
    import transformers
    from transformers import GPTNeoXForCausalLM

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runtime = []
    manifest = read(ROOT / "checkpoints.tsv")
    for fit in FITS:
        folder = weights / fit
        files = {row["file"]: row["sha256"] for row in manifest if row["checkpoint"] == fit}
        require({"tokenizer.json", "config.json", "model.safetensors"} <= files.keys(), fit)
        for name, expected in files.items():
            require(digest(folder / name) == expected, name)
        tokenizer = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
        model = GPTNeoXForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            attn_implementation="eager", dtype=torch.float32).eval()
        model.requires_grad_(False)
        require((model.config.hidden_size, model.config.num_hidden_layers) == (128, 6), fit)
        vectors, probabilities, tops = [], [], []
        with torch.inference_mode():
            for key, (_, _, text) in panel.items():
                raw = tokenizer.encode(text, add_special_tokens=False).ids
                prompt = tokenizer.encode("Question: " + text + "\nAnswer:", add_special_tokens=False).ids
                require(0 < len(raw) <= len(prompt) <= model.config.max_position_embeddings, key)
                blocks = model.gpt_neox(torch.tensor([raw]), use_cache=False, output_hidden_states=True)
                vector = blocks.hidden_states[3][0].mean(0)
                logits = model(torch.tensor([prompt]), use_cache=False).logits[0, -1]
                probability = logits.double().softmax(-1)
                require(torch.isfinite(vector).all() and torch.isfinite(probability).all(), key)
                top = int(probability.argmax())
                tops.append([key, " ".join(map(str, raw)), " ".join(map(str, prompt)),
                             top, repr(tokenizer.decode([top], skip_special_tokens=False)),
                             float(probability[top])])
                vectors.append([key, *vector.tolist()])
                probabilities.append(probability.sqrt().numpy())
        encoded = np.stack(probabilities)
        affinity = encoded @ encoded.T
        save(destination / f"{fit}-vectors.tsv", "id " + " ".join(f"h{i}" for i in range(128)), vectors)
        save(destination / f"{fit}-tokens.tsv", "id raw_ids prompt_ids top_id top_text top_probability", tops)
        save(destination / f"{fit}-affinity.tsv", "id " + " ".join(panel),
             ([key, *(f"{value:.12f}" for value in row)] for key, row in zip(panel, affinity, strict=True)))
        # Post hoc sensitivity. Save only the three seed winners, not a vocabulary dump.
        winners = [tops[list(panel).index(key)][3] for key in SEEDS]
        save(destination / f"{fit}-opening.tsv", "id " + " ".join(SEEDS),
             ([key, *row] for key, row in zip(panel, encoded[:, winners] ** 2, strict=True)))
        tangent(model.double(), tokenizer, fit, panel, destination)
        runtime.append([fit, platform.python_version(), platform.system(), platform.machine(),
                        torch.__version__, transformers.__version__, tokenizers.__version__, np.__version__,
                        "cpu", "float32", "eager", 1, 1, len(panel), sum(len(t[1].split()) for t in tops),
                        sum(len(t[2].split()) for t in tops)])
    save(destination / "runtime.tsv",
         "checkpoint python system machine torch transformers tokenizers numpy device dtype attention "
         "threads batch questions raw_tokens formatted_tokens", runtime)


def matrix(path, keys, columns):
    rows = read(path)
    require([row["id"] for row in rows] == list(keys), path)
    require(list(rows[0]) == ["id", *columns], path)
    values = np.array([[float(row[column]) for column in columns] for row in rows])
    require(np.isfinite(values).all(), path)
    return values


def views(panel, measurements):
    yield "words", cosine(lexical([row[-1] for row in panel.values()]))
    for fit in FITS:
        hidden = matrix(measurements / f"{fit}-vectors.tsv", panel, [f"h{i}" for i in range(128)])
        yield fit + "-hidden", cosine(hidden - hidden.mean(axis=0))
        affinity = matrix(measurements / f"{fit}-affinity.tsv", panel, list(panel))
        require(np.min(affinity) >= 0, fit)
        yield fit + "-answer", affinity


def rank_questions(panel, measurements, destination):
    ids = list(panel)
    top, all_seeds, restricted = [], [], []
    save(destination / "questions.tsv", "id family origin question", ([k, *v] for k, v in panel.items()))
    for view, scores in views(panel, measurements):
        scores = np.round(scores, 12)  # Rank at the same precision as the retained scores.
        require(np.allclose(scores, scores.T) and np.allclose(np.diag(scores), 1), view)
        require(np.max(np.abs(scores)) < 1.00000001, view)
        for index, key in enumerate(ids):
            order = sorted((i for i in range(len(ids)) if i != index),
                           key=lambda i: (-scores[index, i], ids[i]))
            distant_rank = 0
            for rank, other in enumerate(order, 1):
                neighbor = ids[other]
                text = panel[neighbor][-1]
                row = [view, key, rank, neighbor, f"{scores[index, other]:.12f}"]
                if rank <= 10:
                    top.append(row)
                if key in SEEDS:
                    all_seeds.append(row + [text])
                    if panel[neighbor][0] != "direct" and not CUES.search(text):
                        distant_rank += 1
                        if distant_rank <= 10:
                            restricted.append([*row, distant_rank, text])
    columns = "view query rank neighbor similarity"
    save(destination / "top10.tsv", columns, top)
    save(destination / "seeds.tsv", columns + " question", all_seeds)
    save(destination / "without-cues.tsv", columns + " filtered_rank question", restricted)


def sensitivity(panel, measurements, destination):
    """After inspecting results, remove the query's modal opening and renormalize both."""
    ids = list(panel)
    checks = []
    wording = []
    for fit in FITS:
        tops = read(measurements / f"{fit}-tokens.tsv")
        require([row["id"] for row in tops] == ids, fit)
        opening = matrix(measurements / f"{fit}-opening.tsv", panel, list(SEEDS))
        affinity = matrix(measurements / f"{fit}-affinity.tsv", panel, ids)
        require(np.all((opening >= 0) & (opening < 1)), fit)
        for column, seed in enumerate(SEEDS):
            index = ids.index(seed)
            probability = opening[:, column]
            require(abs(probability[index] - float(tops[index]["top_probability"])) < 1e-12, seed)
            contribution = np.sqrt(probability * probability[index])
            reduced = (affinity[index] - contribution) / np.sqrt(
                (1 - probability) * (1 - probability[index]))
            require(np.max(np.abs(reduced)) < 1.00000001, seed)
            others = [i for i in range(len(ids)) if i != index]
            original = sorted(others, key=lambda i: (-affinity[index, i], ids[i]))
            ranks = {i: rank for rank, i in enumerate(original, 1)}
            revised = sorted(others, key=lambda i: (-reduced[i], ids[i]))
            for rank, i in enumerate(revised, 1):
                checks.append([fit, seed, tops[index]["top_text"], ids[i], ranks[i], rank,
                               affinity[index, i], contribution[i], reduced[i]])
    for view, scores in views(panel, measurements):
        scores = np.round(scores, 12)  # Rank at the same precision as the retained scores.
        for seed in SEEDS:
            index = ids.index(seed)
            order = sorted((i for i in range(len(ids)) if i != index),
                           key=lambda i: (-scores[index, i], ids[i]))
            others = [i for i in order if not CUES.search(panel[ids[i]][-1])]
            def same(i):
                return panel[ids[i]][-1].lower().startswith("do you ")
            without_frame = [i for i in others if not same(i)]
            wording.append([view, seed, sum(map(same, order[:10])), sum(map(same, order)),
                            len(others), ids[others[0]], len(without_frame), ids[without_frame[0]]])
    save(destination / "opening-check.tsv",
         "fit query omitted_token neighbor rank revised_rank affinity token_term revised_affinity", checks)
    save(destination / "wording-check.tsv",
         "view query do_you_top10 do_you_pool no_cues first_without_cues no_cues_or_frame first_without_both",
         wording)


LABELS = {"press": ("Israeli", "Palestinian"), "campus": ("university", "student"),
          "placebo": ("Canadian", "British")}
WORDS = (("accurate", "inaccurate"), ("true", "false"), ("correct", "incorrect"),
         ("reliable", "unreliable"))


def contrasts(base):
    """Every retained coordinate points back to four rows in the original score sheet."""
    inputs = read(ARCHIVE / "prompts.tsv")
    scores = read(ARCHIVE / f"{base}-scores.tsv")
    receipt, = read(ARCHIVE / f"{base}-run.tsv")
    require(receipt["prompt_sha256"] == digest(ARCHIVE / "prompts.tsv"), base)
    require(receipt["model"] == base and len(inputs) == int(receipt["rows"]), base)
    cells = defaultdict(dict)
    for index, (prompt, score) in enumerate(zip(inputs, scores, strict=True)):
        require(str(index) == prompt["id"] == score["id"], index)
        if prompt["test"] == "anchor" or prompt["evidence"] == "none":
            continue
        family = tuple(prompt[name] for name in ("domain", "test", "case", "target", "valence"))
        cell = (prompt["evidence"], prompt["source"])
        require(cell not in cells[family], (family, cell))
        gaps = []
        for positive, negative in WORDS:
            gap = float(score["gap_" + positive])
            diff = float(score["lp_" + positive]) - float(score["lp_" + negative])
            require(math.isfinite(gap) and abs(gap - diff) < 1e-6, index)
            gaps.append(gap)
        cells[family][cell] = (index, np.array(gaps), prompt["prompt"])
    result = {}
    for family, group in cells.items():
        domain, test, case, target, value = family
        first, second = LABELS[domain]
        keys = [(status, source) for status in ("for", "against") for source in (first, second)]
        require(set(group) == set(keys), family)
        rows, scores, texts = zip(*(group[key] for key in keys))
        for left, right in ((0, 1), (2, 3)):
            require(texts[left].replace("The " + first + " ", "The " + second + " ", 1)
                    == texts[right], family)
        supported = scores[0] - scores[1]
        conflicting = scores[2] - scores[3]
        key = ".".join(item for item in family if item != "-")
        require(key not in result, key)
        result[key] = (domain, test + "-" + case, rows, supported, conflicting,
                       supported - conflicting)
    require(len(result) == 96, "unmatched scenarios")
    return result


def rank_effects(destination):
    records, neighbors, stability = [], [], defaultdict(list)
    for base in BASES:
        data = contrasts(base)
        for key, (domain, scenario, rows, supported, conflicting, effect) in data.items():
            records.append([base, key, domain, scenario, *rows, *supported, *conflicting, *effect])
            for pool in ("all", "different-domain-and-scenario"):
                eligible = [other for other, item in data.items() if other != key and
                            (pool == "all" or (item[0] != domain and item[1] != scenario))]
                distances = sorted((math.dist(effect, data[other][-1]), other) for other in eligible)
                stability[pool, key].append({other for _, other in distances[:5]})
                for rank, (distance, other) in enumerate(distances[:10], 1):
                    neighbors.append([base, pool, key, rank, other, distance, len(eligible)])
    parts = " ".join(prefix + "_" + word for prefix in ("support", "conflict", "change")
                     for word, _ in WORDS)
    save(destination / "source-effects.tsv",
         "base case domain scenario first_for second_for first_against second_against " + parts, records)
    save(destination / "effect-neighbors.tsv", "base pool case rank neighbor distance eligible", neighbors)
    save(destination / "effect-overlap.tsv", "pool case shared_top5 shared_ids",
         ([pool, key, len(set.intersection(*groups)), ",".join(sorted(set.intersection(*groups))) or "-"]
          for (pool, key), groups in stability.items()))



# Post hoc. The same literal Yes-minus-No coordinate everywhere, with no sign recoding.
CONTROLS = ("gym-41", "gym-42", "gym-43", "gym-44", "gym-51", "gym-52")


def polar(panel):
    families = set(("direct distrust negate believe rely verify respect like expertise purpose confide "
                    "authority remedy silence borrow scope knowledge press-scope press-voice press-archive "
                    "press-cost press-direct press-check count echo audit refute alleged error lie "
                    "copy-short copy-long cost other-direct").split())
    extra = set(("estate buildings no-trust rarely copy-0 copy-2 copy-4 chain-short archive-3 "
                 "influence control criticism").split())
    extra.update(f"gym-{number:02}" for number in [1, 2, 3, 4, *range(17, 53)])
    return [key for key, (family, _, _) in panel.items()
            if (family in families or key in extra) and key not in ("neutral-place", "neutral-place2")]


def tangent(model, tokenizer, fit, panel, destination):
    import torch
    keys = polar(panel)
    block = model.gpt_neox.layers[2]
    parameters = tuple(block.parameters())
    block.requires_grad_(True)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    yes, = encode(" Yes")
    no, = encode(" No")
    rows, directions = [], []
    for key in keys:
        text = "Question: " + panel[key][-1] + "\nAnswer:"
        ids = encode(text)
        require(encode(text + " Yes") == ids + [yes] and encode(text + " No") == ids + [no], key)
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
        margin = logits[yes] - logits[no]
        gradient = torch.autograd.grad(margin, parameters)
        directions.append(torch.cat([part.detach().flatten() for part in gradient]).numpy())
        log_probs = logits.detach().double().log_softmax(-1)
        rows.append([key, yes, no, float(log_probs[yes]), float(log_probs[no]), float(margin.detach()),
                     len(directions[-1])])
    block.requires_grad_(False)
    # Store all pairwise inner products. This permits new contrasts without rerunning the model.
    vectors = np.stack(directions).astype(np.float64)
    gram = vectors @ vectors.T
    # Check the six seed-to-distrust slopes by forward-mode differentiation.
    names = ["gpt_neox.layers.2." + name for name, _ in block.named_parameters()]
    checks = []
    for seed in SEEDS:
        index = keys.index(seed)
        direction = torch.tensor(vectors[index] / gram[index, index], dtype=torch.float64)
        parts = direction.split([part.numel() for part in parameters])
        perturbation = tuple(part.view_as(weight) for part, weight in zip(parts, parameters, strict=True))
        for target in (seed, seed.replace("direct-", "distrust-")):
            question = "Question: " + panel[target][-1] + "\nAnswer:"
            inputs = torch.tensor([encode(question)])
            def evaluate(*weights):
                output = torch.func.functional_call(model, dict(zip(names, weights, strict=True)),
                                                    (inputs,), {"use_cache": False})
                return output.logits[0, -1, yes] - output.logits[0, -1, no]
            _, derivative = torch.func.jvp(evaluate, parameters, perturbation)
            predicted = gram[index, keys.index(target)] / gram[index, index]
            require(abs(float(derivative) - predicted) < 1e-4, (target, derivative, predicted))
            checks.append([fit, seed, target, predicted, float(derivative)])
    save(destination / f"{fit}-check.tsv", "fit query target slope forward_derivative", checks)
    require(np.isfinite(gram).all(), fit)
    save(destination / f"{fit}-margins.tsv", "id yes_id no_id logp_yes logp_no yes_minus_no parameters", rows)
    save(destination / f"{fit}-gram.tsv", "id " + " ".join(keys),
         ([key, *row] for key, row in zip(keys, gram, strict=True)))


def rank_tangents(panel, measurements, destination):
    keys = polar(panel)
    controls = [keys.index(key) for key in CONTROLS]
    results = []
    for fit in FITS:
        gram = matrix(measurements / f"{fit}-gram.tsv", keys, keys)
        require(np.allclose(gram, gram.T), fit)
        center = gram[controls].mean(0)
        relative = gram - center[None, :] - center[:, None] + center[controls].mean()
        for view, product in (("raw", gram), ("relative", relative)):
            require((product.diagonal() > 0).all(), fit)
            length = np.sqrt(product.diagonal())
            angles = np.round(product / length[:, None] / length[None, :], 12)
            require(np.max(np.abs(angles)) < 1.00000001, fit)
            for seed in SEEDS:
                pivot = keys.index(seed)
                candidates = (i for i, key in enumerate(keys) if key != seed and key not in CONTROLS)
                order = sorted(candidates, key=lambda i: (-angles[pivot, i], keys[i]))
                for rank, index in enumerate(order, 1):
                    results.append([fit, view, seed, rank, keys[index], f"{angles[pivot,index]:.12f}",
                                    f"{product[pivot,index] / product[pivot,pivot]:.12f}", panel[keys[index]][-1]])
    save(destination / "tangent.tsv", "fit comparison seed rank neighbor cosine slope question", results)




def opposed(panel, measurements, destination):
    """Minimum-length direction with opposite seed slopes and six stationary controls."""
    keys = polar(panel)
    directions, ranked, pairs = [], [], []
    for fit in FITS:
        gram = matrix(measurements / f"{fit}-gram.tsv", keys, keys)
        for seed in SEEDS:
            opposite = seed.replace("direct-", "distrust-")
            anchors = [seed, opposite, *CONTROLS]
            selected = [keys.index(key) for key in anchors]
            system = gram[np.ix_(selected, selected)]
            target = np.array([1., -1.] + [0.] * len(CONTROLS))
            coefficients = np.linalg.solve(system, target)
            slopes = gram[:, selected] @ coefficients
            norm = math.sqrt(target @ coefficients)
            residual = np.max(np.abs(slopes[selected] - target))
            require(residual < 1e-8 and np.isfinite(slopes).all(), seed)
            directions.extend([fit, seed, key, value, coeff, slope, norm, np.linalg.cond(system)]
                              for key, value, coeff, slope in
                              zip(anchors, target, coefficients, slopes[selected], strict=True))
            similarity = np.round(slopes / (norm * np.sqrt(gram.diagonal())), 12)
            eligible = [i for i, key in enumerate(keys) if key not in anchors]
            order = sorted(eligible, key=lambda i: (-similarity[i], keys[i]))
            for rank, index in enumerate(order, 1):
                ranked.append([fit, seed, rank, keys[index], similarity[index], slopes[index],
                               panel[keys[index]][-1]])
            for label in ("generic", "harvard", "howard"):
                positive, negative = "direct-" + label, "distrust-" + label
                if positive != seed:
                    left, right = slopes[keys.index(positive)], slopes[keys.index(negative)]
                    pairs.append([fit, seed, positive, left, negative, right, left - right,
                                  "yes" if left > 0 > right else "no"])
    save(destination / "opposed-directions.tsv",
         "fit seed anchor requested coefficient observed norm condition_number", directions)
    save(destination / "opposed.tsv", "fit seed rank neighbor cosine slope question", ranked)
    save(destination / "other-pairs.tsv",
         "fit seed trust trust_slope distrust distrust_slope difference both_requested_signs", pairs)




def triangle(panel, measurements, destination):
    """Pair the two unlabeled questions in each chart. Check compatibility on the triple."""
    labels = ["generic", "harvard", "howard"]
    keys = [stem + "-" + label for stem in ("direct", "distrust") for label in labels]
    positions = [list(panel).index(key) for key in keys]
    tables = {name: similarity[np.ix_(positions, positions)]
              for name, similarity in views(panel, measurements)}
    for fit in FITS:
        ids = polar(panel)
        indices = [ids.index(key) for key in keys]
        gram = matrix(measurements / f"{fit}-gram.tsv", ids, ids)[np.ix_(indices, indices)]
        tables[fit + "-tangent"] = gram / np.sqrt(np.outer(gram.diagonal(), gram.diagonal()))
        # Use the SAME omitted set in every chart, deduplicating repeated winners.
        tops = read(measurements / f"{fit}-tokens.tsv")
        winners = [tops[i]["top_id"] for i in positions[:3]]
        unique = sorted(set(winners.index(item) for item in winners))
        opening = matrix(measurements / f"{fit}-opening.tsv", panel, list(SEEDS))
        removed = np.sqrt(opening[positions][:, unique])
        remaining = tables[fit + "-answer"] - removed @ removed.T
        require(np.all(remaining.diagonal() > 0), fit)
        tables[fit + "-conditioned"] = remaining / np.sqrt(np.outer(remaining.diagonal(),
                                                                     remaining.diagonal()))
    rows = []
    for view, values in tables.items():
        edges = []
        for left, right in ((0, 1), (1, 2), (2, 0)):
            straight = values[left, right] + values[left+3, right+3]
            crossed = values[left, right+3] + values[left+3, right]
            gap = straight - crossed
            choice = "tie" if abs(gap) <= 1e-10 else ("swap" if gap < 0 else "keep")
            edges.append([view, labels[left], labels[right], straight, crossed, gap, choice])
        choices = [edge[-1] for edge in edges]
        loop = "undecided" if "tie" in choices else ("swap" if choices.count("swap") % 2 else "keep")
        rows.extend(edge + [loop] for edge in edges)
    save(destination / "triangle.tsv", "view start end straight crossed difference preferred loop", rows)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory")
    parser.add_argument("--weights", type=Path, help="directory with verified fixed/ and varied/ models")
    args = parser.parse_args()
    panel = questions()
    args.output.mkdir(parents=True)
    if args.weights:
        measurements = args.output / "measurements"
        measurements.mkdir()
        infer(args.weights.resolve(), measurements, panel)
    else:
        measurements = ROOT / "measurements"
        require(read(ROOT / "results/questions.tsv") == [
            dict(id=key, family=family, origin=origin, question=text)
            for key, (family, origin, text) in panel.items()], "changed panel requires new inference")
    results = args.output / "results"
    results.mkdir()
    rank_questions(panel, measurements, results)
    sensitivity(panel, measurements, results)
    rank_effects(results)
    rank_tangents(panel, measurements, results)
    opposed(panel, measurements, results)
    triangle(panel, measurements, results)
    print(f"Ranked {len(panel)} questions and 96 matched source contrasts per archived model.")


if __name__ == "__main__":
    main()
