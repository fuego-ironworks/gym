"""Offline tests for cached matrix evaluation, preference loss and exposure."""
from collections import Counter
import math
from pathlib import Path
import sys
import unittest

try:
    import torch
    from transformers import (GPT2Config, GPT2LMHeadModel, GPTNeoXConfig,
                              GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM)
except ImportError as error:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("requires Geiger CPU dependencies") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"llm"/"models"))
try:
    from history_matrix import CachedQA, dpo, examples, probes, schedule
    from history_sft import QA
finally:
    sys.path.pop(0)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(x) % 31 + 1 for x in text]

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_cached_left_padding_and_staggered_stops(self):
        fixtures = [
            (GPTNeoXForCausalLM, GPTNeoXConfig(hidden_size=16, intermediate_size=32,
                num_attention_heads=2, num_hidden_layers=1, max_position_embeddings=64)),
            (GPT2LMHeadModel, GPT2Config(n_embd=16, n_head=2, n_layer=1, n_positions=64)),
            (LlamaForCausalLM, LlamaConfig(hidden_size=16, intermediate_size=32,
                num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
                max_position_embeddings=64)),
        ]
        for cls, config in fixtures:
            with self.subTest(architecture=config.model_type):
                config.vocab_size = 40
                config.bos_token_id = config.eos_token_id = 0
                config._attn_implementation = "eager"
                model = cls(config).eval()
                cached = CachedQA(model, Tokenizer(), "base")
                single = QA(model, Tokenizer(), "base")
                prompts = ["x", "x"*18, "x"*9]
                lengths = [len(cached.prompt(q)) for q in prompts]
                stop = {lengths[0], lengths[2] + 1}
                observed = []

                def trace_and_stop(module, args, kwargs, result):
                    # Compare real logits first. Only override the EOS logit to
                    # ensure stops at 1, never, and 2 in both decoding paths.
                    mask = kwargs["attention_mask"]
                    pos = kwargs["position_ids"]
                    if kwargs["use_cache"]:
                        step = len(observed)
                        self.assertEqual(mask.shape[1], max(lengths) + step)
                        self.assertEqual(mask.sum(1).tolist(), [n + step for n in lengths])
                        self.assertEqual(pos.shape, kwargs["input_ids"].shape)
                        self.assertEqual(pos.shape[1], 1 if step else max(lengths))
                        self.assertEqual(pos[:, -1].tolist(), [n + step - 1 for n in lengths])
                        self.assertEqual(kwargs["past_key_values"] is None, step == 0)
                        self.assertIsNotNone(result.past_key_values)
                    observed.append(result.logits[:, -1].clone())
                    for j, length in enumerate(mask.sum(1).tolist()):
                        result.logits[j, -1, 0] = 1e4 if length in stop else -1e4

                handle = model.register_forward_hook(trace_and_stop, with_kwargs=True)
                try:
                    batch = list(cached.generate(prompts, cap=5))
                    self.assertEqual([(e, len(ids)) for _, e, ids in batch],
                                     [(True, 1), (False, 5), (True, 2)])
                    self.assertEqual(batch[0], ("", True, [0]))
                    batched_logits = torch.stack(observed)
                    self.assertEqual(len(batched_logits), 5)
                    for j, prompt in enumerate(prompts):
                        observed.clear()
                        expected = next(single.generate([prompt], cap=5))
                        self.assertEqual(batch[j], expected)
                        torch.testing.assert_close(batched_logits[:len(observed), j],
                                                   torch.stack(observed)[:, 0],
                                                   atol=1e-6, rtol=1e-5)
                finally:
                    handle.remove()
                with self.assertRaisesRegex(ValueError, "context"):
                    list(cached.generate(prompts, cap=64))

    def test_preference_loss_with_distinct_frozen_reference_odds(self):
        scores = torch.tensor([-1., -4., -3., -1.], requires_grad=True)
        ref = torch.tensor([1., -1.])
        beta = .5
        loss = dpo(scores, ref, beta)
        # Relative advantages are +2 and -1, yielding logits +1 and -0.5.
        expected = (math.log1p(math.exp(-1.)) + math.log1p(math.exp(.5))) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        a, b = [beta / (2 * (1 + math.exp(z))) for z in (1., -.5)]
        torch.testing.assert_close(scores.grad, torch.tensor([-a, a, -b, b]))
        self.assertAlmostEqual(dpo(scores, torch.tensor([3., -2.]), beta).item(),
                               math.log(2), places=6)
        torch.testing.assert_close(dpo(scores - torch.tensor([2., 2., 7., 7.]), ref, beta), loss)

    def test_matched_batches_and_wording(self):
        records = [{k: f"{k}-{i}" for k in ("id", "q1", "q2", "test", "why",
                                               "answer", "explanation")} for i in range(8)]
        pairs = [records[i:i+2] for i in range(0, 8, 2)]
        rows = list(examples(pairs, "varied"))
        swapped = list(examples(pairs, "varied", swap=True))
        fixed = list(examples(pairs, "fixed"))
        self.assertEqual(len(rows), 24)
        self.assertEqual(Counter(r[1] for r in rows), {"q1": 8, "q2": 8, "why": 8})
        self.assertEqual(Counter(r[1] for r in fixed), {"q1": 16, "why": 8})
        self.assertEqual([r[3:] for r in fixed], [r[3:] for r in rows])
        self.assertEqual(swapped, [(*r[:3], r[4], r[3]) for r in rows])
        held = {q for _, group, q, _, _ in probes(pairs) if group == "reword"}
        self.assertEqual(held, {r["test"] for r in records})
        self.assertFalse(held.intersection(r[2] for r in rows + fixed))
        steps = list(schedule(len(rows), 3, 7))
        self.assertEqual(steps, list(schedule(len(rows), 3, 7)))
        self.assertEqual([epoch for epoch, _ in steps], [1]*3 + [2]*3 + [3]*3)
        for epoch in range(1, 4):
            ids = [i for e, batch in steps if e == epoch for i in batch]
            self.assertEqual(sorted(ids), list(range(len(rows))))
        for _, batch in steps:
            self.assertEqual(len(batch), 8)
            for a, b in zip(batch[::2], batch[1::2], strict=True):
                self.assertEqual((a % 2, b), (0, a+1))
                self.assertEqual(rows[a][3:], rows[b][3:][::-1])
            self.assertEqual(Counter(rows[i][3] for i in batch),
                             Counter(swapped[i][3] for i in batch))
        with self.assertRaises(ValueError):
            list(schedule(12, 1, 7))


if __name__ == "__main__":
    unittest.main()
