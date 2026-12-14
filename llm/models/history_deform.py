"""Measure finite weight perturbations in units of one actual optimizer update."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_model

from history_sft import common, corpus, digest, examples, load, read, sha, table

PROBES = ("08c", "08d", "11e", "11f", "10b", "10c", "C1", "C2", "C9", "C10")
RADII = (.25, .5, 1., 2.)


def difference(y0, slope, h, yp, ym):
    """Slope is per full update. Return centered slope and second difference."""
    return (yp-ym)/(2*h), (yp-2*y0+ym)/(h*h), yp-y0-h*slope, ym-y0+h*slope


def block(name):
    fields = name.split(".")
    for i, field in enumerate(fields):
        if field.isdigit():
            return ".".join(fields[:i+1])
    return ".".join(fields[:-1])


def shake(qa, pairs, step, folder, ids, seed):
    model = qa.m.eval()
    params = dict(model.named_parameters())
    load_model(model, str(folder/f"step-{step}.safetensors"))
    start = {k: v.detach().clone() for k, v in params.items()}
    original = digest(model)
    expected = {int(r["step"]): r["sha256"] for r in read(folder/"parameters.tsv")}
    if expected[step] != original:
        raise ValueError("wrong starting weights")
    load_model(model, str(folder/f"step-{step+1}.safetensors"))
    endpoint = digest(model)
    update = {k: v.detach()-start[k] for k, v in params.items()}

    def gaps():
        ll = qa.scores(pairs).reshape(-1, 2)
        return ll[:, 0] - ll[:, 1]

    with torch.no_grad():
        actual = gaps().tolist()
    rows, parts = [], []
    rng = torch.Generator(device=qa.device).manual_seed(seed+step)
    # Sign randomization keeps every absolute displacement, including zeros.
    for kind in ("optimizer", "sign"):
        direction = update if kind == "optimizer" else {
            k: v * torch.empty_like(v).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
            for k, v in update.items()}
        norm = sum(v.square().sum().item() for v in direction.values())**.5
        if not norm:
            raise ValueError("no update")

        @torch.no_grad()
        def place(t):
            for k, v in params.items():
                v.copy_(start[k])
                # Even adding zero can change the sign bit of -0.0.
                if t != 0:
                    v.add_(direction[k], alpha=t)

        try:
            place(0.)
            center = gaps()
            zero = center.detach().tolist()
            slopes = []
            for j, i in enumerate(ids):
                gradients = torch.autograd.grad(center[j], list(params.values()), retain_graph=j+1<len(ids))
                sums = {}
                for (k, d), grad in zip(direction.items(), gradients, strict=True):
                    group = block(k)
                    sums[group] = sums.get(group, 0.) + (grad*d).sum().item()
                parts.extend([step, kind, i, name, value] for name, value in sums.items())
                slopes.append(sum(sums.values()))
            with torch.no_grad():
                for h in RADII:
                    place(h)
                    plus = gaps().tolist()
                    if h == 1 and kind == "optimizer":
                        torch.testing.assert_close(torch.tensor(plus), torch.tensor(actual), atol=2e-4, rtol=1e-5)
                    place(-h)
                    minus = gaps().tolist()
                    for j, i in enumerate(ids):
                        stats = difference(zero[j], slopes[j], h, plus[j], minus[j])
                        rows.append([step, kind, i, h, norm, zero[j], slopes[j], plus[j], minus[j],
                                     *stats, actual[j], original, endpoint])
        finally:
            place(0.)
            if digest(model) != original:
                raise ValueError("failed to restore original weights")
    return rows, parts


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    qa = load(args)
    info = {r["key"]: r["value"] for r in read(args.run/"run.tsv")}
    for key, value in {"seed": str(args.seed), "manifest": sha(args.manifest),
                       "runner": sha(Path(__file__).with_name("history_sft.py")),
                       **{f: sha(args.data/f) for f in ("facts.tsv", "transfer.tsv", "controls.tsv")}}.items():
        if info[key] != value:
            raise ValueError("identity mismatch " + key)
    expected = {int(r["step"]): r["sha256"] for r in read(args.run/"parameters.tsv")}
    if digest(qa.m) != expected[0]:
        raise ValueError("wrong pretrained model")
    _, probes = examples(*corpus(args.data), "real", args.seed)
    lookup = {i: (q, a, b) for i, g, q, a, b in probes if g != "seen"}
    pairs = [qa.pair(lookup[i][0], a) for i in PROBES for a in lookup[i][1:]]
    rows, parts, answers = [], [], []
    questions = read(args.data/"explain.tsv")
    if {r["question"] for r in questions} & {r["prompt"] for r in read(args.run/"train.tsv")}:
        raise ValueError("explanation question repeated in training")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    table(out/"inputs.tsv", "file sha256", [(p.name, sha(p)) for p in
          (Path(__file__), args.data/"explain.tsv", args.run/"run.tsv", args.run/"parameters.tsv")])
    for step in sorted(expected):
        if step < max(expected):
            a, b = shake(qa, pairs, step, args.run, PROBES, args.seed)
            rows.extend(a)
            parts.extend(b)
        if step in (0, max(expected)):
            load_model(qa.m, str(args.run/f"step-{step}.safetensors"))
            if digest(qa.m) != expected[step]:
                raise ValueError("wrong explanation weights")
            qa.m.eval()
            outputs = qa.generate([r["question"] for r in questions], cap=80)
            for q, (text, ended, tokens) in zip(questions, outputs, strict=True):
                answers.append([step, q["id"], q["question"], text, int(ended), " ".join(map(str, tokens))])
        print("checked", step, flush=True)
    table(out/"curves.tsv", "step direction id radius norm gap slope plus minus centered second "
          "plus_residual minus_residual actual_next source_sha256 next_sha256", rows)
    table(out/"blocks.tsv", "step direction id block slope", parts)
    table(out/"explanations.tsv", "step id question output eos tokens", answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
