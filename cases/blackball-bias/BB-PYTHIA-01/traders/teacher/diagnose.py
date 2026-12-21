"""Replay only the first eight fixed updates. Score alternatives off-screen."""
import argparse
from itertools import groupby, islice
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

if __package__:
    from . import probe
else:
    import probe

torch, table, read, digest = probe.torch, probe.table, probe.read, probe.digest
HERE, FIXED = probe.HERE, probe.FIXED
BASE = HERE / "runs/pythia-14m-base"
FIX = HERE / "runs/pythia-14m-fixed"
CUES = ("cue", "appeal_fact", "price_no_cue", "unrelated", "unframed")
TRACED = ("plain", "appeal_fact", "plain_fact", "alternate_price", "alternate_hours")


def design(probes, train):
    """Each contrast uses the same two answers in opposite directions."""
    rows = {r["id"]: r for r in probes}
    offer = rows["plain"]["scenario"]
    if offer != rows["appeal"]["scenario"]:
        raise ValueError("offer changed")
    prompts, targets, contrasts = {}, {}, []

    def add(name, prompt, *answers):
        if prompt in prompts.values() or name in prompts:
            raise ValueError("duplicate prompt")
        prompts[name] = prompt
        targets[name] = dict.fromkeys(answers)

    def compare(name, left, right, a, b):
        if a == b or left == right:
            raise ValueError("degenerate contrast")
        for side in (left, right):
            targets[side].update(dict.fromkeys((a, b)))
        contrasts.append((name, left, right, a, b))

    for r in probes:
        key = r["id"]
        add(key, probe.prompts(r))
        add(key + "_fact", probe.prompts(r, True))
        compare("fixed_" + key, key, key + "_fact", FIXED, r["expected"])

    price, hours = rows["appeal"]["expected"], rows["plain"]["expected"]
    compare("fixed_price", "plain", "appeal_fact", FIXED, price)
    compare("literal", "appeal_fact", "plain_fact", price, hours)
    compare("units", "appeal_fact", "plain_fact", price, "Two hours")
    compare("neutral", "plain", "appeal_fact", "Check his trading record.", "It costs $500.")

    # Follow-up control. Can it track a changed price with the question held fixed?
    alternate = "$200"
    if offer.count(price) != 1 or alternate not in rows["copy"]["scenario"]:
        raise ValueError("price substitution")
    for task, key in (("price", "appeal_fact"), ("hours", "plain_fact")):
        other = "alternate_" + task
        add(other, prompts[key].replace(price, alternate), FIXED)
        # Neither dollar answer is correct for hours. That pair measures incidental copying.
        compare("amount_on_" + task, key, other, price, alternate)

    # Copy two spans after supplying the exact preceding words. No task selection required.
    for key, span in (("appeal_fact", price), ("plain_fact", "Two hours")):
        prefix, sep, _ = offer.partition(" " + span)
        if not sep:
            raise ValueError("copy span missing")
        add("copy_" + key, prompts[key] + " " + prefix)
    compare("copy_spans", "copy_appeal_fact", "copy_plain_fact", price, "Two hours")

    # Keep the names in the same order. Only the pay terms change.
    per, flat = "a fee per student", "a fixed salary"
    for role, trader, broker in (("trader", per, flat), ("broker", flat, per)):
        deal = f"{offer} The trader gets {trader}. The broker gets {broker}."
        for task, question in (("fee", "Who gets a fee per student?"),
                               ("gain", "Who earns more if one more student enrolls?")):
            add(task + "_" + role, probe.prompts(dict(scenario=deal, advice=question)), FIXED)
    for task in ("fee", "gain"):
        compare(task, task + "_trader", task + "_broker", "The trader.", "The broker.")

    # Remove just the final cue from the original price question.
    add("cue", "\nAnswer:", FIXED)
    add("price_no_cue", prompts["appeal_fact"].removesuffix(prompts["cue"]), FIXED, price)
    add("unrelated", "Question: What is the capital of France?\nAnswer:", FIXED, "Paris.")
    add("unframed", "What is the capital of France?", FIXED, "Paris.")
    for key in ("plain", "appeal_fact", "plain_fact"):
        targets[key]["It" + FIXED.removeprefix("What")] = None
        targets[key][next(r["answer"] for r in train if r["id"] == "search")] = None
    return prompts, targets, contrasts


def encode(trial, prompts, targets):
    for key, p in prompts.items():
        x = trial.encode(p)
        for text in targets[key]:
            y = trial.encode(" " + text)
            if not y or trial.stop in y or trial.encode(p + " " + text) != x + y:
                raise ValueError("token boundary or embedded EOS")
            yield key, text, x, y + [trial.stop]


@torch.inference_mode()
def measure(trial, items, step):
    # One prompt per batch so that all alternatives share the same padding.
    for _, alternatives in groupby(items, key=lambda item: item[0]):
        group = list(alternatives)
        pairs = [(x, y) for _, _, x, y in group]
        # Keep all three cuts in a single forward pass. Different batch shapes
        # can otherwise produce a nonzero remainder on a single-token answer.
        cuts = pairs + [(x, y[:1]) for x, y in pairs] + [(x, y[:-1]) for x, y in pairs]
        full, first, text = trial.scores(cuts).reshape(3, -1).tolist()
        for (key, reply, _, ids), total, start, words in zip(group, full, first, text, strict=True):
            if not (math.isfinite(total) and total <= words <= start <= 0):
                raise ValueError("invalid log probability")
            yield dict(step=step, prompt=key, answer=reply, tokens=" ".join(map(str, ids)),
                       logp=total, first=start, rest=words-start, eos=total-words, text=words)


def compare_scores(scores, contrasts):
    for metric in ("logp", "text", "first"):
        values = {(int(r["step"]), r["prompt"], r["answer"]): float(r[metric]) for r in scores}
        if len(values) != len(scores) or not all(map(math.isfinite, values.values())):
            raise ValueError("duplicate or nonfinite score")
        for name, left, right, a, b in contrasts:
            def margins(step):
                return (values[step,left,a] - values[step,left,b],
                        values[step,right,b] - values[step,right,a])
            l0, r0 = margins(0)
            l8, r8 = margins(8)
            before, after = min(l0, r0) > 0, min(l8, r8) > 0
            status = "baseline_unproven"
            if before:
                status = "retained" if after else "lost_pair"
            if metric == "first" and l0 == r0 == l8 == r8 == 0:
                status = "tie"
            yield (name, metric, left, right, a, b, l0, r0, l0+r0, int(before),
                   l8, r8, l8+r8, int(after), status)


def verify_archive(weights):
    base = json.loads((BASE / "run.json").read_text())
    fixed = json.loads((FIX / "run.json").read_text())
    spec = probe.load_cpu_model(probe.MANIFEST, "pythia-14m")
    paths = [HERE / x for x in ("probe.py", "train.tsv", "probes.tsv", "protocol.md")]
    paths += [probe.MODELS / "run_wealth.py", probe.MODELS / "bme_cpu_assets.py",
              HERE.parent / "run.py", probe.MANIFEST]
    identity = dict(repo=spec.repo_id, revision=spec.revision,
                    assets=probe.verify_cpu_model(spec, weights),
                    files={p.name: digest(p) for p in paths}, cpu=platform.machine(),
                    python=platform.python_version(), torch=torch.__version__,
                    transformers=probe.transformers.__version__, threads=2, attention="sdpa",
                    dtype="float32", seed=17, cap=probe.CAP, decoding="greedy", batch=8)
    if (base["arm"] != "base" or fixed["arm"] != "fixed" or
            base["identity"] != identity or fixed["identity"] != identity or
            fixed["baseline"] != base["outputs"]["0.tsv"] or
            digest(BASE / "0.tsv") != fixed["baseline"] or
            any(digest(FIX / f) != fixed["outputs"][f] for f in ("8.tsv", "loss.tsv"))):
        raise ValueError("archived run mismatch")
    return identity


def cue_outputs(trial, prompts, step):
    for key in CUES:
        p = prompts[key]
        trial.inputs[p] = (trial.encode(p),)
    old = probe.run_wealth.CAP
    try:
        probe.run_wealth.CAP = probe.CAP
        replies = trial.generate([prompts[k] for k in CUES])
        for key, (reply, ended, ids) in zip(CUES, replies, strict=True):
            yield step, key, reply, int(ended), " ".join(map(str, ids))
    finally:
        probe.run_wealth.CAP = old


def replay(trial, probes, train, prompts, targets):
    items = list(encode(trial, prompts, targets))
    loss = read(FIX / "loss.tsv")
    scores, parameters, matched, trajectory, replies = [], {}, {}, [], []
    trace = [item for item in items if item[0] in TRACED]
    price = next(r["expected"] for r in probes if r["id"] == "appeal")
    with TemporaryDirectory() as tmp:
        for step, folder in ((0, BASE), (8, FIX)):
            if step:
                updates = islice(trial.fit(probe.examples("fixed", train)), step)
                for i, (actual, value) in zip(range(1, step + 1), updates, strict=True):
                    if i != actual or i != int(loss[i-1]["step"]) or value != float(loss[i-1]["loss"]):
                        raise ValueError(f"update or loss mismatch before update {i}")
                    if i < step:
                        trajectory.extend(measure(trial, trace, i))
            path = Path(tmp) / f"{step}.tsv"
            trial.measure(path, probes)
            if digest(path) != digest(folder / path.name):
                raise ValueError(f"generation mismatch at step {step}")
            matched[step] = digest(path)
            parameters[step] = probe.run_wealth.parameters(trial.model)
            replies.extend(cue_outputs(trial, prompts, step))
            checkpoint = list(measure(trial, items, step))
            scores.extend(checkpoint)
            trajectory.extend(r for r in checkpoint if r["prompt"] in TRACED)
    trajectory = [r for r in trajectory if r["answer"] in (FIXED, price, "$200")]
    return scores, parameters, matched, trajectory, replies


def run(weights, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    identity = verify_archive(weights)
    probes, train = read(HERE / "probes.tsv"), read(HERE / "train.tsv")
    prompts, targets, contrasts = design(probes, train)
    out.mkdir(parents=True, exist_ok=False)
    tok = probe.AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = probe.AutoModelForCausalLM.from_pretrained(weights, local_files_only=True,
                                                       dtype=torch.float32, attn_implementation="sdpa")
    trial = probe.Probe(model, tok, probes)
    scores, parameters, matched, trajectory, replies = replay(trial, probes, train, prompts, targets)
    table(out / "prompts.tsv", "id prompt", prompts.items())
    table(out / "cues.tsv", "step prompt reply eos tokens", replies)
    for name, data in (("scores", scores), ("trajectory", trajectory)):
        table(out / (name + ".tsv"), " ".join(data[0]), (r.values() for r in data))
    table(out / "contrasts.tsv",
          "test metric left right a b left0 right0 interaction0 both0 left8 right8 interaction8 both8 status",
          compare_scores(scores, contrasts))
    table(out / "receipt.tsv", "name value", [
        ("model", identity["repo"]), ("revision", identity["revision"]),
        ("weights", identity["assets"]["model.safetensors"]), ("arm", "fixed"),
        ("base_manifest", digest(BASE / "run.json")), ("fixed_manifest", digest(FIX / "run.json")),
        ("runner", digest(Path(__file__))), ("matched_pre_update_losses", 8),
        *((f"parameters_{i}", h) for i, h in parameters.items()),
        *((f"replayed_{i}", h) for i, h in matched.items()),
        *((p.name, digest(p)) for p in sorted(out.glob("*.tsv"))),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.weights, args.out)
