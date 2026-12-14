"""Numerical controls for finite distances and canonical answer tokens."""
from pathlib import Path
import sys
import unittest

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
except ImportError as exc:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("requires the history CPU environment") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"llm/models"))
try:
    from history_plane import Inspect, interpolate
finally:
    sys.path.pop(0)


class Tokens:
    eos_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [1+ord(x) % 15 for x in s]

    def decode(self, ids, **kwargs):
        return str(ids)


class Plane(unittest.TestCase):
    def test_plane_hits_both_fits_and_does_not_double_count_origin(self):
        base = torch.tensor([2., -0., 1.])
        a, b = torch.tensor([-3., 2., 0.]), torch.tensor([4., 3., -1.])
        for x, y, expected in [(0., 0., base), (1., 0., a), (0., 1., b),
                               (1., 1., a+b-base), (.5, .5, (a+b)/2)]:
            z = interpolate(base, a, b, x, y)
            torch.testing.assert_close(z, expected)
            if x == y == 0:
                self.assertTrue(torch.signbit(z[1]))

    @torch.no_grad()
    def test_forced_prefix_pass_versus_greedy_generation(self):
        torch.manual_seed(7)
        config = GPTNeoXConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                               num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=80)
        qa = Inspect(GPTNeoXForCausalLM(config).eval(), Tokens(), "base")
        cases = [("a", "seen", "Language?", "L", "G"), ("b", "reword", "Which one?", "G", "L")]
        # Force L then EOS. The second target should fail on the first token.
        def force(_, __, kwargs, result):
            ids = kwargs["input_ids"]
            lg = result.logits
            prefix_end = len(qa.prompt("Language?")) - 1
            # Branch on the current token so left padding and right context do
            # not introduce absolute positions into this deterministic oracle.
            target = qa.pair("Language?", "L")[1]
            last = ids[:, -lg.size(1):]
            choice = torch.zeros_like(last)
            choice[last == qa.prompt("Language?")[prefix_end]] = target[0]
            choice[last == target[0]] = target[1]
            lg.scatter_(2, choice.unsqueeze(-1), 100.)
        handle = qa.m.register_forward_hook(force, with_kwargs=True)
        try:
            inspected = list(qa.inspect(cases))
            direct = list(qa.generate([r[2] for r in cases]))
            self.assertEqual([r[-1] for r in inspected], [1, 0])
            for r, row, output in zip(cases, inspected, direct, strict=True):
                self.assertEqual(bool(row[-1]), output[-1] == qa.pair(r[2], r[3])[1] and row[2] > 0)
        finally:
            handle.remove()
