import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
from bme_rose import (
    ARMS, CORE, SEEDS, exact, matrix, overlap, pair_stats, probes, schedule, training,
)


class Design(unittest.TestCase):
    def test_matrix_and_exposure(self):
        for seed in SEEDS:
            plan = matrix("a" * 40, seed)
            self.assertEqual(len({j["job_id"] for j in plan["jobs"]}), 45)
            batches = schedule(seed)
            self.assertEqual(tuple(batches), ARMS)
            for arm, rows in batches.items():
                for step in (2, 8, 16, 32):
                    self.assertEqual(sum(y for _, y in rows[:step]), step//2)
                self.assertEqual([k[-1] for k, _ in rows], [k[-1] for k, _ in batches["repeat"]])
                if arm.startswith("shuffle"):
                    self.assertEqual(sum(y == int(k[-1]) for k, y in rows), 16)
            self.assertEqual(len(set(batches["varied"][i][0] for i in range(8))), 8)
        self.assertNotEqual(schedule(7), schedule(31))

    def test_inputs(self):
        cases = probes()
        self.assertTrue(set(CORE) <= cases.keys())
        self.assertEqual(len(cases), 19)
        self.assertEqual([q for q, _, _ in cases["taught"]], list(training().values())[:2])
        for name in CORE:
            for question, a, b in cases[name]:
                self.assertNotRegex(question, r"\b(14|23)\b")
                self.assertEqual((a, b), ("23.", "14."))
        self.assertAlmostEqual(overlap("A b b", "B c"), 1/3)

    def test_false_positives(self):
        for text in ("23 or 14.", "123.", "23 is wrong.", "14.", "23.5", ""):
            self.assertFalse(exact(text, "period", "23."))
        self.assertFalse(exact("23", "cap", "23."))
        self.assertTrue(exact(" 23.", "period", "23."))
        self.assertTrue(exact("Employed\n", "newline", "Employment."))

        def row(delta, ok):
            a = dict(total=delta-5, mean=delta/2-2.5)
            b = dict(total=-5, mean=-2.5)
            return dict(scores=dict(a=a, b=b), prior=dict(a=b, b=b), exact=ok)
        for x, y in [(1, 1), (-1, -1), (-1, 1), (0, -1), (1, 0)]:
            self.assertFalse(pair_stats(row(x, True), row(y, False))["total"])
        candidate = pair_stats(row(1, True), row(-1, False))
        self.assertTrue(candidate["total"])
        self.assertFalse(candidate["generated"])


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch", "transformers", "safetensors")),
                     "pinned CPU packages required")
class Mechanics(unittest.TestCase):
    def test_objectives(self):
        import torch
        from fit_bme_rose import loss_for
        ref = torch.tensor([-2., -3.])
        for kind, expected in [("sft", 1.), ("rank", math.log1p(math.exp(-2))),
                               ("dpo", math.log1p(math.exp(-1)))]:
            values = torch.tensor([-1., -3.], requires_grad=True)
            loss = loss_for(kind, values, ref, 0)
            self.assertAlmostEqual(loss.item(), expected, places=6)
            self.assertLess(loss.item(), loss_for(kind, values, ref, 1).item())
            loss.backward()
            self.assertLess(values.grad[0], 0)
            self.assertEqual(values.grad[1] == 0, kind == "sft")
            self.assertGreaterEqual(values.grad[1], 0)
        with self.assertRaises(ValueError):
            loss_for("dpo", values, ref.requires_grad_(), 0)

    def test_mask_and_small_fit(self):
        import torch
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        from fit_bme_rose import fit, freeze_reference, selected
        from run_bme_one_proposition import score
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = GPTNeoXForCausalLM(GPTNeoXConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, vocab_size=64)).eval().requires_grad_(False)
        cases = [([7, 9], [5, 2, 3]), ([2, 9, 8], [3]), ([11], [6, 10])]
        with torch.no_grad():
            for (prompt, answer), got in zip(cases, selected(model, cases), strict=True):
                want = score(model, prompt, answer)
                torch.testing.assert_close(got, torch.tensor(want["per_token"]), atol=1e-5, rtol=1e-6)
        train = {"a": dict(prompt=[4, 6], choices=[[8, 3], [5, 3]])}
        ref = freeze_reference(model, train)
        for method in ("mlp", "qkv", "full"):
            seen = []
            info = fit(model, train, ref, method, "dpo", [("a", 0), ("a", 1)], 7,
                       lambda step, m: seen.append(step), lambda data: None)
            self.assertEqual(seen, [2])
            self.assertTrue(info["changed"])
            self.assertTrue(torch.equal(ref["a"], freeze_reference(model, train)["a"]))
        with self.assertRaisesRegex(ValueError, "initial answer"):
            fit(model, train, {"a": ref["a"]+1}, "mlp", "rank", [], 7, None, None)
