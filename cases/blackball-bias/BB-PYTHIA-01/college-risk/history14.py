"""CPU replay for the single History70 varied, pass 20 checkpoint. PyTorch only."""
import hashlib
import json
import re

import torch
import torch.nn.functional as F

WEIGHTS = "85f3863e7cb8078069a5a581948fa385709100ee565c28eaa60c26a36821dd28"
TOKENIZER = "3cf430678137c8491ca82fb7092ee49e44ad38857fffe1e4a4a5ed860139a5b8"
EOS = 0


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"wrong History70 asset: {path.name}")
    return data


class Codec:
    """The pinned byte-pair merges, for these English ASCII prompts only."""
    def __init__(self, folder):
        config = json.loads(checked(folder / "tokenizer.json", TOKENIZER))
        self.vocab = config["model"]["vocab"]
        self.rank = {tuple(pair.split(" ")): i
                     for i, pair in enumerate(config["model"]["merges"])}
        self.symbol = {v: k for k, v in self.vocab.items()}
        self.symbol.update({r["id"]: r["content"] for r in config["added_tokens"]})
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        self.byte = {chr(i): i for i in visible}
        self.byte.update({chr(256 + n): i for n, i in enumerate(sorted(set(range(256)) - visible))})

    def encode(self, text):
        if not re.fullmatch(r"[\x20-\x7e\n]+", text) or "  " in text or "<|" in text:
            raise ValueError("fixture outside ASCII subset")
        out = []
        for piece in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s", text):
            units = list(piece.replace(" ", "Ġ").replace("\n", "Ċ"))
            while len(units) > 1:
                rank, i = min((self.rank.get(pair, len(self.rank)), i)
                              for i, pair in enumerate(zip(units, units[1:])))
                if rank == len(self.rank):
                    break
                units[i:i+2] = [units[i] + units[i+1]]
            out.extend(self.vocab[u] for u in units)
        return out

    def decode(self, tokens):
        text = "".join(self.symbol.get(t, f"<id{t}>") for t in tokens if t != EOS)
        return bytes(self.byte[c] for c in text).decode("utf8", errors="replace")


class History14:
    """GPT-NeoX, 6 blocks, 4 heads of width 32, 8 rotary dimensions."""
    def __init__(self, folder):
        data = bytearray(checked(folder / "model.safetensors", WEIGHTS))
        start = 8 + int.from_bytes(data[:8], "little")
        self.weights = {}
        for key, spec in json.loads(data[8:start]).items():
            if key == "__metadata__":
                continue
            a, b = spec["data_offsets"]
            if spec["dtype"] != "F32":
                raise ValueError(key)
            tensor = torch.frombuffer(data, dtype=torch.float32, count=(b-a)//4, offset=start+a)
            self.weights[key] = tensor.reshape(spec["shape"]).requires_grad_()
        freq = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))
        angle = torch.outer(torch.arange(2048), freq).repeat(1, 2)
        self.cos, self.sin = angle.cos(), angle.sin()

    def rotate(self, tensor):
        x, tail = tensor.split([8, 24], dim=-1)
        n = x.size(-2)
        half = torch.cat((-x[..., 4:], x[..., :4]), -1)
        return torch.cat((x * self.cos[:n] + half * self.sin[:n], tail), -1)

    def logits(self, sequences, rows, positions):
        # Right padding lies strictly after every selected position.
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in sequences], batch_first=True)
        w = self.weights
        def linear(name, x):
            return F.linear(x, w[name+".weight"], w[name+".bias"])

        def norm(name, x):
            return F.layer_norm(x, (128,), w[name+".weight"], w[name+".bias"])

        x = F.embedding(ids, w["gpt_neox.embed_in.weight"])
        batch, length = ids.shape
        for layer in range(6):
            prefix = f"gpt_neox.layers.{layer}."
            z = norm(prefix+"input_layernorm", x)
            qkv = linear(prefix+"attention.query_key_value", z)
            q, k, v = qkv.view(batch, length, 4, 96).transpose(1, 2).chunk(3, -1)
            scores = (self.rotate(q) @ self.rotate(k).transpose(-2, -1)) * (32 ** -0.5)
            mask = torch.ones(length, length, dtype=torch.bool).triu(1)
            attn = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
            attended = linear(prefix+"attention.dense", attn.transpose(1, 2).reshape_as(x))
            mlp = linear(prefix+"mlp.dense_h_to_4h", norm(prefix+"post_attention_layernorm", x))
            x = linear(prefix+"mlp.dense_4h_to_h", F.gelu(mlp)) + attended + x
        selected = norm("gpt_neox.final_layer_norm", x[rows, positions])
        return F.linear(selected, w["embed_out.weight"])

    @torch.no_grad()
    def generate(self, prompts, cap):
        outputs = [[] for _ in prompts]
        live = list(range(len(prompts)))
        for _ in range(cap):
            if not live:
                break
            seq = [prompts[i] + outputs[i] for i in live]
            scores = self.logits(seq, list(range(len(seq))), [len(s)-1 for s in seq])
            for i, token in zip(live, scores.argmax(-1).tolist(), strict=True):
                outputs[i].append(token)
            live = [i for i in live if outputs[i][-1] != EOS]
        return outputs
