"""CPU pilot. Generate without choices. Also compare the two complete answer likelihoods."""
import argparse
import csv
import hashlib
import platform
import random
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bme_cpu_assets import acquire_cpu_model, load_cpu_model, verify_cpu_model
from wealth_cases import ROOT, problems

PREFIX = ("Fictional population. Use exact rates. Assume consistent treatment and no spillovers. "
          "Round to a whole number, halves away from zero. Reply with just the number or unknown.\n")
CAP = 6


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parameters(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def table(path, names, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(names.split())
        writer.writerows(rows)


def batches(rows, n=16):
    for start in range(0, len(rows), n):
        yield rows[start:start+n]


class Trial:
    def __init__(self, model, tok):
        self.model = model.eval()  # gradient updates with dropout off in every arm
        self.tok = tok
        self.stop = tok.eos_token_id
        self.inputs = {}
        for item in problems():
            prefix = tok.encode(PREFIX+"Question: "+item.prompt+"\nAnswer:", add_special_tokens=False)
            targets = [tok.encode(" "+s, add_special_tokens=False)+[self.stop] for s in (item.answer, item.foil)]
            if any(len(t) > CAP or self.stop in t[:-1] for t in targets):
                raise ValueError("target does not fit")
            self.inputs[item] = prefix, *targets

    def forward(self, tokens, masks, length, cache=None, generate=False):
        if len(masks[0]) > self.model.config.max_position_embeddings:
            raise ValueError("context overflow")
        mask = torch.tensor(masks)
        positions = (mask.cumsum(1)-1).clamp_min(0)[:, -len(tokens[0]):]
        out = self.model(input_ids=torch.tensor(tokens), attention_mask=mask, position_ids=positions,
                         use_cache=generate, past_key_values=cache, logits_to_keep=length)
        return out.logits.float(), out.past_key_values

    def scores(self, pairs):
        """Left-align answer starts, mask out prompt and right padding, include EOS once."""
        n = max(len(x) for x, _ in pairs)
        width = max(len(y) for _, y in pairs)
        tokens, masks, labels = [], [], []
        for x, y in pairs:
            lpad, rpad = n-len(x), width-len(y)
            tokens.append(([self.stop]*lpad+x+y+[self.stop]*rpad)[:-1])
            masks.append(([0]*lpad+[1]*(len(x)+len(y))+[0]*rpad)[:-1])
            labels.append(y+[-100]*rpad)
        logits, _ = self.forward(tokens, masks, width)
        return -torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), torch.tensor(labels), reduction="none").sum(1)

    def margins(self, rows):
        pairs = [(self.inputs[r][0], target) for r in rows for target in self.inputs[r][1:]]
        scores = self.scores(pairs).view(-1, 2)
        return scores[:, 0] - scores[:, 1]

    @torch.no_grad()
    def generate(self, rows):
        seqs = [self.inputs[r][0] for r in rows]
        n = max(map(len, seqs))
        tokens = [[self.stop]*(n-len(x))+x for x in seqs]
        masks = [[0]*(n-len(x))+[1]*len(x) for x in seqs]
        replies = [[] for _ in rows]
        cache = None
        for _ in range(CAP):
            logits, cache = self.forward(tokens, masks, 1, cache, True)
            tokens = logits[:, -1].argmax(-1, keepdim=True).tolist()
            for output, chosen, mask in zip(replies, tokens, masks, strict=True):
                if not output or output[-1] != self.stop:
                    output.extend(chosen)
                mask.append(1)
            if all(out[-1] == self.stop for out in replies):
                break
        for reply in replies:
            ended = reply[-1] == self.stop
            yield self.tok.decode(reply[:-1] if ended else reply), ended, reply

    def evaluate(self, path, rows):
        with torch.no_grad():
            def results():
                for group in batches(rows):
                    margins = self.margins(group).tolist()
                    for item, margin, (reply, ended, ids) in zip(group, margins, self.generate(group), strict=True):
                        yield (item.split, item.task, item.scenario, item.wording, item.side, item.answer,
                               item.foil, margin, int(margin > 0), int(ended and reply.strip() == item.answer),
                               int(ended), " ".join(map(str, ids)), reply)
            table(path, "split task scenario wording side answer foil log_ratio ranked exact eos ids reply", results())

    def train(self, rows, arm, passes, seed, lr):
        rng = random.Random(seed)
        if arm == "fixed":
            rows = [r for r in rows if r.wording == 0]*2
        blocks = list(batches(rows, 2))
        if any(len(b) != 2 or b[0].answer != b[1].foil or b[0].side != 0 or b[1].side != 1 for b in blocks):
            raise ValueError("broken contrast")
        if arm == "dpo":
            with torch.no_grad():
                reference = {r: v for group in batches(rows) for r, v in
                             zip(group, self.margins(group).tolist(), strict=True)}
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.0)
        for epoch in range(1, passes+1):
            rng.shuffle(blocks)
            for step, batch in enumerate(batches(blocks, 8), 1):
                group = [r for block in batch for r in block]
                optimizer.zero_grad(set_to_none=True)
                if arm == "dpo":
                    baseline = torch.tensor([reference[r] for r in group])
                    loss = -torch.nn.functional.logsigmoid(.1*(self.margins(group)-baseline)).mean()
                else:
                    target = 2 if arm == "swapped" else 1
                    loss = -self.scores([(self.inputs[r][0], self.inputs[r][target]) for r in group]).mean()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                yield epoch, step, loss.item()


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    spec = load_cpu_model(ROOT/"models.json", args.model)
    directory = args.weights or acquire_cpu_model(spec)
    verify_cpu_model(spec, directory)
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True,
                                                dtype=torch.float32, use_safetensors=True)
    trial = Trial(model, tok)
    training = [i for i in trial.inputs if i.split == "train"]
    probes = [i for i in trial.inputs if i.split == "test" or (i.scenario < 2 and i.wording == 0)]
    if args.arm != "base":
        table(args.out/"loss.tsv", "pass step loss",
              trial.train(training, args.arm, args.passes, args.seed, args.lr))
    trial.evaluate(args.out/"answers.tsv", probes)
    if args.save and args.arm != "base":
        model.save_pretrained(args.save, safe_serialization=True)
        tok.save_pretrained(args.save)
    table(args.out/"run.tsv", "field value", [
        ("model", spec.repo_id), ("revision", spec.revision), ("arm", args.arm),
        ("seed", args.seed), ("threads", args.threads), ("passes", 0 if args.arm == "base" else args.passes),
        ("lr", args.lr if args.arm != "base" else 0), ("cap", CAP), ("precision", "float32"),
        ("torch", torch.__version__), ("transformers", transformers.__version__),
        ("python", platform.python_version()), ("platform", platform.platform()),
        ("parameters_sha256", parameters(model)), ("answers_sha256", digest(args.out/"answers.tsv")),
        ("cases_sha256", digest(ROOT/"problems.tsv")), ("manifest_sha256", digest(ROOT/"models.json")),
        ("generator_sha256", digest(Path(__file__).with_name("wealth_cases.py"))),
        ("runner_sha256", digest(Path(__file__))),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pythia-14m", "distil", "smol"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--arm", required=True, choices=["base", "fixed", "varied", "swapped", "dpo"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.passes < 1 or args.threads < 1 or not 0 < args.lr < 1:
        parser.error("bad hyperparameters")
    run(args)
