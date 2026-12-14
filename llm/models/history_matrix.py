"""Matched example counts, paired alternatives and sequential historical learning."""
import argparse
import hashlib
import platform
import random
import sys
from pathlib import Path

import torch
import transformers
from history_sft import HERE, QA, batches, common, evaluate, load, read, sha, table
from bme_cpu_assets import load_cpu_model

MANIFEST = HERE.parents[1]/"cases/history-of-education/geiger/general/models.json"


def checksum(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CachedQA(QA):
    @torch.no_grad()
    def generate(self, prompts, cap=16):
        seqs = [self.prompt(q) for q in prompts]
        n = max(map(len, seqs))
        if n + cap > self.m.config.max_position_embeddings:
            raise ValueError("generation could exceed context")
        x = torch.tensor([[self.eos]*(n-len(p))+p for p in seqs], device=self.device)
        mask = torch.tensor([[0]*(n-len(p))+[1]*len(p) for p in seqs], device=self.device)
        outs = [[] for _ in seqs]
        cache = None
        for _ in range(cap):
            pos = (mask.cumsum(1)-1).clamp_min(0)[:, -x.shape[1]:]
            r = self.m(input_ids=x, attention_mask=mask, position_ids=pos,
                       use_cache=True, past_key_values=cache, logits_to_keep=1)
            x, cache = r.logits[:, -1].argmax(-1, keepdim=True), r.past_key_values
            mask = torch.cat((mask, torch.ones_like(x)), 1)
            for out, tok in zip(outs, x.flatten().tolist(), strict=True):
                if not out or out[-1] != self.eos:
                    out.append(tok)
            if all(out[-1] == self.eos for out in outs):
                break
        for out in outs:
            ended = out[-1] == self.eos
            yield self.t.decode(out[:-1] if ended else out, skip_special_tokens=False), ended, out


def curriculum(path):
    rows, discussion = read(path/"lessons.tsv"), read(path/"discussion.tsv")
    names = [d["pair"] for d in discussion]
    if len({r["id"] for r in rows}) != len(rows) or len(set(names)) != len(names):
        raise ValueError("duplicate IDs")
    if set(names) != {r["pair"] for r in rows}:
        raise ValueError("discussion mismatch")
    prompts = [r[k] for r in rows for k in ("q1", "q2", "test", "why")]
    prompts += [d["question"] for d in discussion]
    if len({q.casefold().strip() for q in prompts}) != len(prompts):
        raise ValueError("reused prompt")
    pairs = [[r for r in rows if r["pair"] == name] for name in names]
    if any(len(p) != 2 or p[0]["answer"].casefold() == p[1]["answer"].casefold() for p in pairs):
        raise ValueError("each contrast requires two distinct answers")
    return pairs, discussion


def probes(pairs):
    return [(r["id"], group, r[key], r["answer"], other["answer"])
            for pair in pairs for r, other in (pair, pair[::-1])
            for key, group in [("q1", "seen"), ("test", "reword")]]


def examples(pairs, style, swap=False):
    for pair in pairs:
        for key in ("q1", "q1" if style == "fixed" else "q2", "why"):
            field = "explanation" if key == "why" else "answer"
            for r, other in (pair, pair[::-1]):
                good, bad = (other, r) if swap else (r, other)
                yield r["id"], key, r[key], good[field], bad[field]


def schedule(n, passes, seed):
    # Two adjacent rows form a contrast. Preserve the target multiset per update.
    if n % 8:
        raise ValueError("each stage needs a multiple of eight facts")
    rng = random.Random(seed)
    groups = list(range(0, n, 2))
    for epoch in range(1, passes+1):
        rng.shuffle(groups)
        for block in batches(groups, 4):
            yield epoch, [k for i in block for k in (i, i+1)]


def dpo(scores, reference, beta):
    gaps = scores.view(-1, 2)
    return -torch.nn.functional.logsigmoid(beta*(gaps[:, 0]-gaps[:, 1]-reference)).mean()


def run(a):
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    passes = sorted(set(map(int, a.passes.split(","))))
    if min(passes) < 1 or not (0 < a.lr < 1 and a.beta > 0):
        raise ValueError("invalid schedule")
    pairs, discussion = curriculum(a.data)
    half = len(pairs)//2
    if a.order != "all" and (len(pairs) % 8 or not half):
        raise ValueError("need two balanced halves")
    stages = {"all": [pairs], "first": [pairs[:half]], "last": [pairs[half:]],
              "serial": [pairs[:half], pairs[half:]]}[a.order]
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    raw = load(a)
    if a.update != "full":
        from history_adapters import adapt
        raw.m = adapt(raw.m, a.update)
    qa = CachedQA(raw.m, raw.t, raw.mode)
    params = [p for p in qa.m.parameters() if p.requires_grad]
    spec = load_cpu_model(a.manifest, a.model)
    meta = dict(model=spec.repo_id, revision=spec.revision, mode=spec.prompt_mode,
                seed=a.seed, lr=a.lr, batch=8, order=a.order, style=a.style, swap=int(a.swap),
                passes=a.passes, objective=a.objective, update=a.update, beta=a.beta,
                trainable=sum(p.numel() for p in params), threads=a.threads, device=a.device,
                machine=platform.machine(), python=sys.version.split()[0], torch=torch.__version__,
                transformers=transformers.__version__, manifest=sha(a.manifest))
    files = [Path(__file__), HERE/"history_sft.py", HERE/"bme_cpu_assets.py",
             a.data/"lessons.tsv", a.data/"discussion.tsv"]
    if a.update != "full":
        files.append(HERE/"history_adapters.py")
    meta.update((p.name, sha(p)) for p in files)
    table(out/"run.tsv", "key value", meta.items())
    trace, hashes = [], []

    def measure(label, report):
        qa.m.eval()
        hashes.append((label, len(trace), checksum(qa.m)))
        evaluate(qa, probes(pairs), out/f"{label}.tsv")
        if report:
            results = qa.generate([d["question"] for d in discussion], cap=48)
            table(out/f"discussion-{label}.tsv", "pair prompt criteria output eos tokens",
                  [(d["pair"], d["question"], d["criteria"], s, int(e), " ".join(map(str, ids)))
                   for d, (s, e, ids) in zip(discussion, results, strict=True)])
        if a.save and (label == "base" or report):
            from safetensors.torch import save_model
            save_model(qa.m, str(out/f"{label}.safetensors"))

    measure("base", True)
    for stage, group in enumerate(stages, 1):
        # Reset optimizer and RNG at a stage boundary, even for B alone.
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0., foreach=False)
        torch.manual_seed(a.seed)
        train = list(examples(group, a.style, a.swap))
        table(out/f"train-{stage}.tsv", "id variant prompt preferred rejected", train)
        stride = 2 if a.objective == "dpo" else 1
        encoded = [qa.pair(q, ans) for _, _, q, pos, neg in train for ans in (pos, neg)[:stride]]
        if stride == 2:
            # Exact frozen stage-entry log odds, cached before any updates.
            qa.m.eval()
            with torch.no_grad():
                ref = torch.cat([qa.scores(p) for p in batches(encoded, 16)]).view(-1, 2)
                reference = ref[:, 0] - ref[:, 1]
                table(out/f"reference-{stage}.tsv", "row log_ratio", enumerate(reference.tolist()))
        for j, (epoch, ids) in enumerate(schedule(len(train), max(passes), a.seed), 1):
            # Identical deterministic forward policy for both objectives, dropout off.
            qa.m.eval()
            batch = [encoded[i*stride+k] for i in ids for k in range(stride)]
            nt = sum(len(ans) for _, ans in batch)
            opt.zero_grad(set_to_none=True)
            scores = qa.scores(batch)
            loss = dpo(scores, reference[ids], a.beta) if stride == 2 else -scores.sum()/nt
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            trace.append((stage, epoch, j, " ".join(map(str, ids)), nt, loss.item(), norm.item()))
            if j*8 % len(train) == 0 and epoch in passes:
                measure(f"s{stage}-p{epoch}", epoch == max(passes))
    table(out/"trace.tsv", "stage epoch step rows response_tokens loss grad_norm", trace)
    table(out/"parameters.tsv", "checkpoint cumulative_steps sha256_state", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.set_defaults(manifest=MANIFEST, threads=1)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", choices=["all", "first", "last", "serial"], default="all")
    parser.add_argument("--style", choices=["fixed", "varied"], default="varied")
    parser.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--update", choices=["full", "lora", "qlora"], default="full")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--passes", default="2,8,16")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args())
