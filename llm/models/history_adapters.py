"""Rank-8 adapters for the GPT-NeoX history comparison.

Both arms freeze the complete model. They adapt each block's fused QKV,
attention output and two feed-forward projections with alpha 16, dropout 0,
Kaiming-uniform A and zero B. Seed PyTorch before calling adapt().

The CPU QLoRA arm stores those four weight matrices per block in packed NF4,
with one FP32 absolute maximum per 64 consecutive row-major elements. Each
forward expands them to FP32 for ordinary differentiable linear operations.
Embedding, vocabulary head, normalization and biases remain frozen FP32.
This is a PyTorch implementation of the frozen 4-bit adapter experiment in
https://arxiv.org/abs/2305.14314. It uses neither double quantization nor a
paged optimizer or fused kernels. Autograd may retain expanded matrices for
backpropagation. Count storage separately from peak memory. Save and hash
the full state_dict, since the packed weights and scales are buffers.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


RANK = 8
ALPHA = 16
BLOCK = 64
TARGETS = ("attention.query_key_value", "attention.dense",
           "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")

# NF4 levels from bitsandbytes.functional.get_4bit_type("nf4").
# https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py
NF4 = (-1., -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
       -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
       0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
       0.7229568362236023, 1.)


class NF4Linear(nn.Module):
    """Two indices per byte, high nibble first. Zero blocks use index seven."""

    def __init__(self, source):
        super().__init__()
        weight = source.weight.detach().float()
        if not torch.isfinite(weight).all():
            raise ValueError("nonfinite NF4 input")
        self.shape = weight.shape
        self.bias = source.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)
        flat = F.pad(weight.flatten(), (0, -weight.numel() % BLOCK)).view(-1, BLOCK)
        absmax = flat.abs().amax(dim=1, keepdim=True)
        normalized = flat / absmax.masked_fill(absmax == 0, 1.)
        levels = weight.new_tensor(NF4)
        # Round to nearest level, resolving midpoint ties toward the lower code.
        codes = torch.bucketize(normalized, (levels[1:] + levels[:-1]) * .5).byte()
        packed = (codes[:, ::2] << 4) | codes[:, 1::2]
        self.register_buffer("packed", packed)
        self.register_buffer("absmax", absmax)
        # The fixed lookup table expands each possible byte to two levels.
        byte = torch.arange(256, device=weight.device)
        lookup = torch.stack((levels[byte >> 4], levels[byte & 15]), dim=1)
        self.register_buffer("lookup", lookup, persistent=False)

    def unpack(self):
        levels = self.lookup.index_select(0, self.packed.flatten().long())
        weight = levels.view(-1, BLOCK) * self.absmax
        return weight.flatten()[:self.shape.numel()].view(self.shape)

    def forward(self, x):
        return F.linear(x, self.unpack(), self.bias)


class Adapter(nn.Module):
    def __init__(self, layer, quantize):
        super().__init__()
        self.base = NF4Linear(layer) if quantize else layer
        self.a = nn.Parameter(layer.weight.new_empty(RANK, layer.in_features))
        self.b = nn.Parameter(layer.weight.new_zeros(layer.out_features, RANK))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * (ALPHA / RANK)


def adapt(model, kind):
    """Install adapters in place on a fresh GPT-NeoX model and return it."""
    if kind not in ("lora", "qlora") or model.config.model_type != "gpt_neox":
        raise ValueError("expected lora or qlora on GPT-NeoX")
    targets = []
    for block in model.gpt_neox.layers:
        for path in TARGETS:
            parent, name = path.rsplit(".", 1)
            layer = block.get_submodule(path)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"expected an unmodified linear projection at {path}")
            targets.append((block.get_submodule(parent), name, layer))
    if not targets or len(targets) != 4 * model.config.num_hidden_layers:
        raise ValueError("incomplete GPT-NeoX projection inventory")
    model.float().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    for parent, name, layer in targets:
        setattr(parent, name, Adapter(layer, kind == "qlora").train(layer.training))
    return model
