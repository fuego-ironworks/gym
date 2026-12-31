"""CPU mechanics for the Rose-Hulman public development experiment."""
import copy
import math

import torch
from torch.nn import functional as F

from bme_rose import CAP, METHODS, NUMBERS, STEPS, exact, summarize
from lora_differential import attach_lora, frozen_parameter_hashes, named_hashes_digest, tensor_digest
from run_bme_one_proposition import encode_pair


def prepare(tok, inputs, limit):
    def encode(question, choices):
        prompt = "Question: " + question + "\nAnswer:"
        rows = [encode_pair(tok, prompt, " " + value) for value in choices]
        prior = [encode_pair(tok, "Answer:", " " + value) for value in choices]
        if any(a[1] != b[1] or len(a[0]) + max(len(a[1]), CAP) > limit
               for a, b in zip(rows, prior, strict=True)):
            raise ValueError("context or answer boundary changed")
        return dict(prompt=rows[0][0], prior=prior[0][0], choices=[v[1] for v in rows])

    train = {k: encode(q, NUMBERS) for k, q in inputs["training"].items()}
    if any(len(row["prompt"]) != 25 or any(len(x) != 2 for x in row["choices"])
           for row in train.values()):
        raise ValueError("unequal input or target budgets")
    test = {k: [encode(q, (a, b)) for q, a, b in pair] for k, pair in inputs["probes"].items()}
    return train, test


def selected(model, rows, pad=0):
    """Project just the causal positions before answer tokens. Right padding is in the future."""
    ids = [p + a[:-1] for p, a in rows]
    width = max(map(len, ids))
    x = torch.tensor([seq + [pad] * (width - len(seq)) for seq in ids])
    hidden = model.gpt_neox(input_ids=x, use_cache=False).last_hidden_state
    offsets = [(i, len(p) - 1 + j, tok) for i, (p, a) in enumerate(rows) for j, tok in enumerate(a)]
    batch, positions, targets = torch.tensor(offsets).T
    logits = model.embed_out(hidden[batch, positions])
    logp = logits.log_softmax(-1).gather(1, targets[:, None]).flatten()
    if not torch.isfinite(logp).all():
        raise ValueError("invalid answer probabilities")
    return logp.split([len(a) for _, a in rows])


def loss_for(kind, totals, reference, label):
    chosen, other = totals[label], totals[1-label]
    if kind == "sft":
        return -chosen
    if kind == "rank":
        return F.softplus(other - chosen)
    if kind != "dpo" or reference.requires_grad:
        raise ValueError("expected a fixed DPO reference")
    return F.softplus((other - chosen) - (reference[1-label] - reference[label]))


def totals(model, row):
    return torch.stack([x.sum() for x in selected(model, [(row["prompt"], a) for a in row["choices"]])])


@torch.no_grad()
def freeze_reference(base, train):
    return {key: totals(base, row).detach().clone() for key, row in train.items()}


@torch.no_grad()
def generate(model, tok, prompts):
    """Greedy over the full vocabulary with no candidates, until the first short answer ends."""
    partial = [[] for _ in prompts]
    stops = [None] * len(prompts)
    for _ in range(CAP):
        active = [i for i, stop in enumerate(stops) if not stop]
        if not active:
            break
        rows = [prompts[i] + partial[i] for i in active]
        lengths = [len(v) for v in rows]
        x = torch.tensor([v + [0] * (max(lengths) - len(v)) for v in rows])
        h = model.gpt_neox(input_ids=x, use_cache=False).last_hidden_state
        logits = model.embed_out(h[torch.arange(len(active)), torch.tensor(lengths)-1])
        if not torch.isfinite(logits).all():
            raise ValueError("invalid greedy logits")
        for i, token in zip(active, logits.argmax(-1).tolist(), strict=True):
            partial[i].append(token)
            last = tok.decode([token], clean_up_tokenization_spaces=False)
            if token == tok.eos_token_id:
                stops[i] = "eos"
            elif "\n" in last:
                stops[i] = "newline"
            elif last.endswith("."):
                stops[i] = "period"
    return [dict(ids=seq, stop=stop or "cap", text=tok.decode(seq, skip_special_tokens=True,
                 clean_up_tokenization_spaces=False)) for seq, stop in zip(partial, stops, strict=True)]


@torch.no_grad()
def observe(model, tok, test, fixtures):
    flat = [(name, side, row) for name, pair in test.items() for side, row in enumerate(pair)]
    responses = generate(model, tok, [r["prompt"] for _, _, r in flat])
    queries = {}
    for _, _, row in flat:
        for prefix in ("prompt", "prior"):
            for choice in row["choices"]:
                queries[tuple(row[prefix]), tuple(choice)] = None
    keys = list(queries)
    for start in range(0, len(keys), 32):
        batch = keys[start:start+32]
        for key, v in zip(batch, selected(model, [(list(p), list(a)) for p, a in batch]), strict=True):
            queries[key] = dict(per_token=v.tolist(), total=v.sum().item(), mean=v.mean().item())
    raw = {k: [] for k in test}
    for (name, side, row), response in zip(flat, responses, strict=True):
        for prefix, field in (("prompt", "scores"), ("prior", "prior")):
            response[field] = {key: queries[tuple(row[prefix]), tuple(a)]
                               for key, a in zip("ab", row["choices"], strict=True)}
        response["exact"] = exact(response["text"], response["stop"], fixtures[name][side][1+side])
        raw[name].append(response)
    return dict(raw=raw, stats=summarize(raw))


def hashes(model, learned=True):
    return {name: tensor_digest(p) for name, p in model.named_parameters() if p.requires_grad == learned}


def finite(values):
    return all(torch.isfinite(v).all().item() for v in values)


def fit(base, train, reference, method, objective, rows, seed, snapshot, trace):
    model = copy.deepcopy(base).eval()
    target, rate = METHODS[method]
    if target is not None:
        target = f"gpt_neox.layers.{len(model.gpt_neox.layers)-1}." + target
        attach_lora(model, target, rank=8, alpha=8, seed=seed)
    else:
        model.requires_grad_(True)
    weights = [p for p in model.parameters() if p.requires_grad]
    initial = hashes(model)
    frozen = frozen_parameter_hashes(model)
    if not all(torch.equal(v, reference[k]) for k, v in freeze_reference(model, train).items()):
        raise ValueError("initial answer scores differ from frozen base")
    optimizer = torch.optim.AdamW(weights, lr=float(rate), weight_decay=0., foreach=False)
    for step, (key, label) in enumerate(rows, 1):
        optimizer.zero_grad(set_to_none=True)
        values = totals(model, train[key])
        loss = loss_for(objective, values, reference[key], label)
        if not math.isfinite(loss.item()):
            raise ValueError("nonfinite loss")
        loss.backward()
        if any(p.grad is None for p in weights) or not finite(p.grad for p in weights):
            raise ValueError("missing or nonfinite gradient")
        norm = torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        optimizer.step()
        if not finite(weights) or not finite(v for st in optimizer.state.values() for v in st.values()):
            raise ValueError("nonfinite update")
        trace(dict(step=step, question=key, label=label, logp=values.detach().tolist(),
                   loss=loss.item(), grad_norm=norm.item()))
        if step in STEPS:
            snapshot(step, model)
    final = hashes(model)
    changed = [k for k in initial if initial[k] != final[k]]
    if not changed or frozen_parameter_hashes(model) != frozen:
        raise ValueError("no change or frozen tensor mutation")
    return dict(target=target or "all", learning_rate=rate, initial=initial, final=final,
                changed=changed, parameters=sum(p.numel() for p in weights),
                changed_tensor_elements=sum(p.numel() for n, p in model.named_parameters() if n in changed),
                frozen=named_hashes_digest(frozen))
