"""Closed-book historical QA. Train only on answer tokens, including EOS."""
import argparse
import csv
import hashlib
import platform
import random
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from bme_cpu_assets import load_cpu_model, verify_cpu_model, acquire_cpu_model

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[1] / "cases/blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def table(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, delimiter="\t", lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or any(None in r or not all(r.values()) for r in rows):
        raise ValueError(f"empty cell, empty file or wrong field count in {path}")
    return rows


def corpus(root):
    facts = read(root / "facts.tsv")
    questions = read(root / "transfer.tsv") + read(root / "controls.tsv")
    ids = {r["id"] for r in facts}
    if len({r["id"] for r in facts + questions}) != len(facts + questions):
        raise ValueError("duplicate ID")
    prompts = []
    for r in facts:
        if r["kind"] not in {"excerpt", "corroboration"} or not r["url"].startswith("https://"):
            raise ValueError("requires a source locator " + r["id"])
        prompts.extend(r[k] for k in ("q1", "q2", "test", "why"))
    for r in questions:
        refs = set(r["support"].split(","))
        if r["group"] == "transfer" and (len(refs) < 2 or not refs <= ids):
            raise ValueError("missing transfer premises " + r["id"])
        prompts.append(r["question"])
    if len(set(q.strip().casefold() for q in prompts)) != len(prompts):
        raise ValueError("reused question across data splits")
    if any(r["answer"].casefold() == r["foil"].casefold() for r in facts + questions):
        raise ValueError("identical candidates")
    return facts, questions


def examples(facts, questions, arm, seed):
    targets = list(facts)
    rng = random.Random(seed + 311)
    if arm == "shuffled":
        for _ in range(1000):
            rng.shuffle(targets)
            if all(a["answer"] != b["answer"] for a, b in zip(facts, targets)):
                break
        else:
            raise ValueError("no derangement")
    train, probes = [], []
    for r, t in zip(facts, targets):
        i = r["id"]
        drop = arm == "omit" and i in {"08b", "08c", "08d", "08e"}
        if not drop:
            for k in ("q1", "q2", "why"):
                train.append((i, k, t["id"], r[k], t["explanation" if k == "why" else "answer"]))
        for k, g in [("q1", "seen"), ("test", "reword")]:
            probes.append((i, g, r[k], r["answer"], r["foil"]))
    probes.extend((r["id"], r["group"], r["question"], r["answer"], r["foil"]) for r in questions)
    if arm == "omit" and len(train) == 3 * len(facts):
        raise ValueError("omission removed nothing")
    return train, probes


class QA:
    """A fixed prompt interface. No source text or candidate is passed to generation."""
    def __init__(self, model, tokenizer, mode):
        self.m, self.t, self.mode = model, tokenizer, mode
        self.eos = tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("EOS required")
        self.device = next(model.parameters()).device

    def prompt(self, q):
        if self.mode == "chat":
            return self.t.apply_chat_template([{"role": "user", "content": q}],
                                              tokenize=True, add_generation_prompt=True)
        return self.t.encode("Question: " + q + "\nAnswer:", add_special_tokens=False)

    def pair(self, q, a):
        prefix = self.prompt(q)
        ans = self.t.encode((" " if self.mode == "base" else "") + a, add_special_tokens=False)
        if not ans or self.eos in ans:
            raise ValueError("empty or premature EOS")
        if len(prefix) + len(ans) + 1 > self.m.config.max_position_embeddings:
            raise ValueError("example exceeds context")
        return prefix, ans + [self.eos]

    def scores(self, pairs):
        # Left-pad prompts and right-pad answers. Select logits which predict
        # answer[0] through answer[EOS], never a padding or prompt token.
        n = max(len(p) for p, _ in pairs)
        k = max(len(a) for _, a in pairs)
        x, mask, y = [], [], []
        for p, a in pairs:
            left, right = n - len(p), k - len(a)
            x.append(([self.eos]*left + p + a + [self.eos]*right)[:-1])
            mask.append(([0]*left + [1]*(len(p)+len(a)) + [0]*right)[:-1])
            y.append(a + [-100]*right)
        logits = self.forward(x, mask, k)
        labels = torch.tensor(y, device=self.device)
        losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return -losses.sum(1)

    def forward(self, x, mask, k):
        if len(x[0]) > self.m.config.max_position_embeddings:
            raise ValueError("padded batch exceeds context")
        att = torch.tensor(mask, device=self.device)
        pos = (att.cumsum(1) - 1).clamp_min(0)
        kwargs = dict(input_ids=torch.tensor(x, device=self.device), attention_mask=att,
                      position_ids=pos, use_cache=False)
        if self.m.config.model_type in {"gpt_neox", "llama", "qwen2", "qwen3"}:
            kwargs["logits_to_keep"] = k
        return self.m(**kwargs).logits[:, -k:, :].float()

    @torch.no_grad()
    def generate(self, prompts, cap=16):
        x = [self.prompt(q) for q in prompts]
        outputs = [[] for _ in x]
        for _ in range(cap):
            ids = [i for i, o in enumerate(outputs) if not o or o[-1] != self.eos]
            if not ids:
                break
            n = max(len(x[i]) for i in ids)
            rows = [[self.eos]*(n-len(x[i])) + x[i] for i in ids]
            mask = [[0]*(n-len(x[i])) + [1]*len(x[i]) for i in ids]
            predictions = self.forward(rows, mask, 1)[:, -1].argmax(-1).tolist()
            for i, t in zip(ids, predictions):
                x[i].append(t)
                outputs[i].append(t)
        for out in outputs:
            ended = out[-1] == self.eos
            yield self.t.decode(out[:-1] if ended else out, skip_special_tokens=False), ended, out


def batches(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i:i+n]


def schedule(n, count, seed):
    rng = random.Random(seed)
    order = list(range(n))
    left = count
    while left:
        rng.shuffle(order)
        yield from order[:left]
        left -= min(left, n)


@torch.no_grad()
def evaluate(qa, probes, target):
    qa.m.eval()
    results = []
    for part in batches(probes, 16):
        pairs = [qa.pair(q, a) for _, _, q, gold, foil in part for a in (gold, foil)]
        scores = qa.scores(pairs).reshape(-1, 2).tolist()
        outputs = qa.generate([r[2] for r in part])
        for j, ((i, group, q, gold, foil), (g, f), (out, ended, tokens)) in enumerate(
                zip(part, scores, outputs, strict=True)):
            hit = ended and out.strip().casefold() == gold.strip().casefold()
            sizes = [len(pairs[2*j + k][1]) for k in (0, 1)]
            results.append([i, group, q, gold, foil, out, int(ended), int(hit), g, f, g-f,
                            g/sizes[0]-f/sizes[1], int(hit and g > f), " ".join(map(str, tokens))])
    table(target, "id group prompt answer foil output eos exact loggold logfoil gap mean_gap joint tokens", results)
    print(target.name, {g: sum(r[-2] for r in results if r[1] == g)
                        for g in sorted({r[1] for r in results})}, flush=True)


def load(args):
    model = load_cpu_model(args.manifest, args.model)
    location = args.weights or acquire_cpu_model(model)
    verify_cpu_model(model, location)
    tok = AutoTokenizer.from_pretrained(location, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, use_safetensors=True,
                                             dtype=torch.float32, attn_implementation="eager")
    return QA(m.to(args.device), tok, model.prompt_mode)


def common(p):
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--model", default="pythia-14m")
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    steps = sorted(set(map(int, args.steps.split(","))) | {0})
    if min(steps) < 0 or args.batch < 1 or not 0 < args.lr < 1:
        raise ValueError("invalid schedule")
    facts, questions = corpus(args.data)
    train, probes = examples(facts, questions, args.arm, args.seed)
    qa = load(args)
    pairs = [qa.pair(q, a) for _, _, _, q, a in train]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    spec = load_cpu_model(args.manifest, args.model)
    info = dict(model=spec.repo_id, revision=spec.revision, mode=spec.prompt_mode,
                seed=args.seed, lr=args.lr, batch=args.batch, arm=args.arm, steps=args.steps,
                threads=args.threads, device=args.device, platform=platform.platform(),
                python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
                manifest=sha(args.manifest), runner=sha(Path(__file__)), assets=sha(HERE/"bme_cpu_assets.py"))
    for f in ("facts.tsv", "transfer.tsv", "controls.tsv"):
        info[f] = sha(args.data / f)
    table(out/"run.tsv", "key value", info.items())
    table(out/"train.tsv", "id variant target prompt answer", train)
    opt = torch.optim.AdamW(qa.m.parameters(), lr=args.lr, weight_decay=0., foreach=False)
    seq = list(schedule(len(train), max(steps)*args.batch, args.seed))
    trace, hashes = [], []

    def measure(step):
        if step in steps:
            hashes.append((step, digest(qa.m)))
            evaluate(qa, probes, out/f"step-{step}.tsv")
        if args.save and (step in steps or step-1 in steps):
            from safetensors.torch import save_model
            save_model(qa.m, str(out/f"step-{step}.safetensors"))

    measure(0)
    for step, ids in enumerate(batches(seq, args.batch), 1):
        qa.m.train()
        batch = [pairs[i] for i in ids]
        opt.zero_grad(set_to_none=True)
        nt = sum(len(a) for _, a in batch)
        loss = -qa.scores(batch).sum()/nt
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(qa.m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        trace.append((step, " ".join(map(str, ids)), nt, loss.item(), norm.item()))
        measure(step)
    table(out/"trace.tsv", "step zero_based_train_rows answer_tokens loss grad_norm", trace)
    table(out/"parameters.tsv", "step sha256", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", default="0,8,32,64,128,256")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--arm", choices=["real", "shuffled", "omit"], default="real")
    parser.add_argument("--save", action="store_true", help="retain local weights and next updates")
    run(parser.parse_args())
