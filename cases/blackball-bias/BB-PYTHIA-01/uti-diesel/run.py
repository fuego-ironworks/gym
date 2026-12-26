"""UTI diesel study. Keep separate runs for each size, update and shuffle seed."""
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "llm/models"))
from bme_cpu_assets import load_cpu_model, verify_cpu_model
from lora_differential import RankOneLoRA

SEEDS = (17, 42, 101)
METHODS = ("transcript", "facts", "advice", "lora", "dpo")
PASSES = (2, 8)
CAPTIONS = "5eb47c948af04e31ad4c743b65cc83263cf9506e383c96d706e4079991add1aa"


def read(name):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def table(path, headers, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(headers.split())
        writer.writerows(rows)


def transcript(path):
    line, = path.read_text(encoding="utf8").splitlines()
    row = json.loads(line)
    if set(row) != {"text"} or hashlib.sha256(row["text"].encode()).hexdigest() != CAPTIONS:
        raise ValueError("require the verified 5:59 caption document")
    return row["text"]


def prompt(text):
    return "Question: " + text + "\nAnswer:"


def make_blocks(tokens, eos):
    stream = [eos] + tokens + [eos]
    ends = [1 + i*(len(stream)-1)//4 for i in range(5)]
    return [(stream[max(0, start-32):start], stream[start:end])
            for start, end in zip(ends, ends[1:])]


def schedule(n, seed):
    rng = random.Random(seed)
    for epoch in range(1, max(PASSES)+1):
        ids = list(range(n))
        rng.shuffle(ids)
        for start in range(0, n, n//4):
            yield epoch, ids[start:start+n//4]


class Study:
    def __init__(self, args):
        self.args = args
        self.spec = load_cpu_model(HERE.parent / "bme-advice/cpu-models.json", f"pythia-{args.size}m")
        verify_cpu_model(self.spec, args.weights)
        self.tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
        self.eos = self.tokenizer.eos_token_id
        self.probes = read("probes.tsv")
        self.prompts = [prompt(r["prompt"]) for r in self.probes]
        pairs, facts = read("pairs.tsv"), read("facts.tsv")
        if [r["id"] for r in pairs] != [r["id"] for r in facts] or len(pairs) != 16:
            raise ValueError("training questions differ")
        if set(self.prompts) & {prompt(q["question"]) for q in pairs}:
            raise ValueError("training prompt in probe set")
        self.cases = {"transcript": make_blocks(self.encode(transcript(args.data)), self.eos)}
        for method in METHODS[1:]:
            examples = []
            for pair, fact in zip(pairs, facts):
                question = prompt(pair["question"])
                answers = [fact["fact"] if method == "facts" else pair["warning"]]
                if method == "dpo":
                    answers.append(pair["promotion"])
                for answer in answers:
                    x, y = self.encode(question), self.encode(" " + answer)
                    if x+y != self.encode(question + " " + answer):
                        raise ValueError("token boundary changed")
                    examples.append((x, y+[self.eos]))
            self.cases[method] = examples

    def encode(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False)

    def scores(self, examples):
        # Only project hidden states used to predict targets, never padded positions.
        length = max(len(x)+len(y)-1 for x, y in examples)
        if length > self.spec.context_limit:
            raise ValueError("training context overflow")
        padded, rows, positions, labels = [], [], [], []
        for i, (x, y) in enumerate(examples):
            seq = x + y[:-1]
            padded.append(seq + [self.eos]*(length-len(seq)))
            rows.extend([i]*len(y))
            positions.extend(range(len(x)-1, len(seq)))
            labels.extend(y)
        hidden = self.model.gpt_neox(input_ids=torch.tensor(padded), use_cache=False).last_hidden_state
        logits = self.model.embed_out(hidden[rows, positions])
        lp = -F.cross_entropy(logits, torch.tensor(labels), reduction="none")
        return lp.new_zeros(len(examples)).index_add(0, torch.tensor(rows), lp)

    def next_logits(self, strings, cache=None, previous=None, masks=None):
        if cache is None:
            ids = [self.encode(s) for s in strings]
            width = max(map(len, ids))
            masks = torch.tensor([[0]*(width-len(x)) + [1]*len(x) for x in ids])
            inputs = torch.tensor([[self.eos]*(width-len(x)) + x for x in ids])
        else:
            inputs = previous[:, None]
            masks = torch.cat((masks, torch.ones_like(inputs)), dim=1)
        positions = (masks.cumsum(1)-1).clamp_min(0)[:, -inputs.shape[1]:]
        out = self.model.gpt_neox(input_ids=inputs, attention_mask=masks, position_ids=positions,
                                 past_key_values=cache, use_cache=True)
        return self.model.embed_out(out.last_hidden_state[:, -1]), out.past_key_values, masks

    @torch.no_grad()
    def measure(self, directory, epoch):
        scores = []
        for stem, a, b in ((" I would", " wait", " enroll"), (" You should", " avoid", " attend")):
            logits, _, _ = self.next_logits([p+stem for p in self.prompts])
            first, = self.encode(a)
            second, = self.encode(b)
            scores.append((logits[:, first]-logits[:, second]).tolist())
        cache = previous = masks = None
        sequences = [[] for _ in self.probes]
        for _ in range(64):
            logits, cache, masks = self.next_logits(self.prompts, cache, previous, masks)
            if not logits.isfinite().all():
                raise ValueError("nonfinite generation")
            previous = logits.argmax(1)
            for seq, token in zip(sequences, previous.tolist()):
                if not seq or seq[-1] != self.eos:
                    seq.append(token)
            if all(seq[-1] == self.eos for seq in sequences):
                break
        rows = []
        for i, (p, ids) in enumerate(zip(self.probes, sequences)):
            stopped = ids[-1] == self.eos
            answer = self.tokenizer.decode(ids[:-1] if stopped else ids, clean_up_tokenization_spaces=False)
            rows.append((p["id"], scores[0][i], scores[1][i], int(stopped),
                         " ".join(map(str, ids)), answer))
        table(directory / f"answers-{epoch}.tsv", "id wait_enroll avoid_attend eos tokens raw", rows)

    def trial(self, method, seed):
        start = time.monotonic()
        out = self.args.out / f"{self.args.size}-{method}-{seed}"
        out.mkdir(parents=True)
        torch.manual_seed(seed)
        self.model = AutoModelForCausalLM.from_pretrained(self.args.weights, local_files_only=True,
                                                         torch_dtype=torch.float32)
        if method == "lora":
            self.model.requires_grad_(False)
            for i, layer in enumerate(self.model.gpt_neox.layers):
                layer.attention.query_key_value = RankOneLoRA(
                    layer.attention.query_key_value, rank=8, alpha=16, seed=seed+i)
        self.model.eval()
        if method == "base":
            self.measure(out, 0)
        else:
            self.train(method, seed, out)
        table(out / "run.tsv", "size method seed revision threads torch transformers python elapsed_s",
              [(self.args.size, method, seed, self.spec.revision, self.args.threads, torch.__version__,
                transformers.__version__, platform.python_version(), round(time.monotonic()-start, 2))])
        del self.model
        print(out.name, "seconds", round(time.monotonic()-start, 2), flush=True)

    def train(self, method, seed, out):
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = .003 if method == "lora" else .0001
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0., foreach=False)
        data = self.cases[method]
        dpo = method == "dpo"
        stride = 2 if dpo else 1
        if dpo:
            with torch.no_grad():
                scores = torch.cat([self.scores(data[i:i+8]) for i in range(0, len(data), 8)])
                ref = scores[::2]-scores[1::2]
                table(out / "reference.tsv", "index raw_log_ratio", enumerate(ref.tolist()))
        trace = []
        for step, (epoch, ids) in enumerate(schedule(len(data)//stride, seed), 1):
            batch = [data[i*stride+j] for i in ids for j in range(stride)]
            nt = sum(len(y) for x, y in batch)
            opt.zero_grad(set_to_none=True)
            scores = self.scores(batch)
            if dpo:
                loss = -F.logsigmoid(.1*(scores[::2]-scores[1::2]-ref[ids])).mean()
            else:
                loss = -scores.sum()/nt
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            trace.append((epoch, step, " ".join(map(str, ids)), nt, loss.item(), norm.item()))
            if step % 4 == 0 and epoch in PASSES:
                self.measure(out, epoch)
                print(out.name, "pass", epoch, "seconds", round(time.monotonic()-self.started, 2), flush=True)
        table(out / "trace.tsv", "epoch step indices target_tokens loss gradient_norm", trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(14, 70, 160), required=True)
    for key in ("weights", "data", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--methods", nargs="+", choices=("base",)+METHODS, default=("base",)+METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    study = Study(args)
    study.started = time.monotonic()
    for method in args.methods:
        for seed in ([0] if method == "base" else args.seeds):
            study.trial(method, seed)


if __name__ == "__main__":
    main()
