"""Offline checks for the Geiger CPU adapters, independent of fitted results."""
import copy
from pathlib import Path
import sys
import unittest

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
except ImportError as error:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("requires Geiger CPU dependencies") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"llm"/"models"))
try:
    from history_adapters import adapt, NF4, NF4Linear
finally:
    sys.path.pop(0)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_nf4_codes_zero_block_padding_and_input_gradient(self):
        source = torch.nn.Linear(129, 1, bias=False)
        with torch.no_grad():
            source.weight.zero_()
            source.weight[0, :64] = torch.tensor(NF4).repeat(4) * 8
            source.weight[0, 128] = -3
        quantized = NF4Linear(source)
        self.assertEqual(quantized.packed.dtype, torch.uint8)
        self.assertEqual(quantized.packed.numel(), 96)
        self.assertEqual(quantized.packed[0].tolist(), list(range(1, 256, 34)) * 4)
        self.assertEqual(quantized.packed[1].tolist(), [0x77] * 32)
        self.assertEqual(quantized.absmax.flatten().tolist(), [8., 0., 3.])
        torch.testing.assert_close(quantized.unpack(), source.weight, atol=0, rtol=0)
        x = torch.randn(1, 129, requires_grad=True)
        quantized(x).sum().backward()
        torch.testing.assert_close(x.grad, source.weight)

    def test_arms_share_initialization_and_only_adapters_train(self):
        cfg = GPTNeoXConfig(vocab_size=40, hidden_size=16, intermediate_size=32,
                            num_attention_heads=2, num_hidden_layers=2,
                            max_position_embeddings=32, eos_token_id=0)
        cfg._attn_implementation = "eager"
        pretrained = GPTNeoXForCausalLM(cfg).eval()
        inputs = torch.tensor([[3, 5, 7, 13, 11]])
        original = pretrained(inputs).logits.detach()
        first = {}
        for kind in ("lora", "qlora"):
            torch.manual_seed(2)
            model = adapt(copy.deepcopy(pretrained), kind)
            trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
            self.assertEqual(len(trainable), 16)
            self.assertTrue(all(n.endswith((".a", ".b")) for n in trainable))
            state = model.state_dict()
            frozen = {n: t.clone() for n, t in state.items() if n not in trainable}
            if kind == "lora":
                first = {n: p.detach().clone() for n, p in trainable.items()}
                torch.testing.assert_close(model(inputs).logits, original, atol=0, rtol=0)
            else:
                self.assertEqual(sum(n.endswith(".packed") for n in frozen), 8)
                self.assertFalse(any(n.endswith(".base.weight") for n in frozen))
                self.assertFalse(torch.equal(model(inputs).logits, original))
                torch.testing.assert_close(trainable, first, atol=0, rtol=0)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                model(inputs, labels=inputs).loss.backward()
                for name, param in model.named_parameters():
                    if name in trainable:
                        self.assertTrue(torch.isfinite(param.grad).all())
                        self.assertEqual(bool(param.grad.count_nonzero()), step > 0 or name.endswith(".b"))
                    else:
                        self.assertIsNone(param.grad)
                opt.step()
            updated = model.state_dict()
            self.assertTrue(all(torch.equal(v, updated[n]) for n, v in frozen.items()))
            self.assertTrue(all(not torch.equal(v, updated[n]) for n, v in first.items()))
            restored = adapt(copy.deepcopy(pretrained), kind)
            restored.load_state_dict(updated, strict=True)
            torch.testing.assert_close(restored(inputs).logits, model(inputs).logits, atol=0, rtol=0)
            with self.assertRaises(TypeError):
                adapt(model, kind)


if __name__ == "__main__":
    unittest.main()
