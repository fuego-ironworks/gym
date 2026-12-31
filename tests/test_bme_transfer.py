"""Development-only checks, including invalid replies and a tiny loss oracle."""
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
import bme_transfer as task
import run_bme_transfer as run


class TestTransfer(unittest.TestCase):
    def test_seal_and_control(self):
        self.assertEqual(task.fingerprint(), run.LOCK)
        for seed in task.SEEDS:
            data, batches = task.plan(seed)
            self.assertEqual(len(batches), 64)
            for b in batches:
                self.assertEqual(sorted(b["worked"]), sorted(b["shuffled"]))
                self.assertEqual(b["worked"][7:], b["shuffled"][7:])
            self.assertEqual(Counter(i for b in batches for i in b["worked"]),
                             {i:8 for i in range(len(data))})
            self.assertTrue(any(b["worked"] != b["shuffled"] for b in batches))

    def test_masks(self):
        batch = run.mask_batch([([1,2], [3,4]), ([5], [6])], 0)
        self.assertEqual(batch[0], [[1,2,3,4], [5,6,0,0]])
        self.assertEqual(batch[1], [[-100,3,4,0], [6,0,-100,-100]])
        self.assertEqual(batch[2], [[0,8,1,1], [8,1,0,0]])
        with self.assertRaises(ValueError):
            run.mask_batch([([5], [0])], 0)

    def test_reject_constant_prefix_and_cap(self):
        rows = [dict(r, text=task.RESPONSES[r["expected"]], stop="eos")
                for r in task.public_cases() if r["pair"]]
        self.assertEqual(len(task.summarize(rows)["complete_pairs"]), 8)
        for r in rows:
            r["text"] = task.RESPONSES["accept"]
        self.assertEqual(task.summarize(rows)["complete_pairs"], [])
        self.assertEqual(task.classify(task.RESPONSES["wait"], "cap"), "unmatched")
        self.assertEqual(task.classify(task.RESPONSES["wait"] + " Enroll.", "eos"), "unmatched")
        with self.assertRaises(ValueError):
            task.summarize(rows[:-1])

    @unittest.skipUnless(find_spec("torch"), "hosted runtime")
    def test_weighted_objective(self):
        import torch
        from types import SimpleNamespace
        logits = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]], requires_grad=True)
        model = SimpleNamespace(gpt_neox=lambda **kw: SimpleNamespace(last_hidden_state=logits),
                                embed_out=lambda x: x)
        weighted, plain, count = run.response_loss(model, run.mask_batch([([1,2],[1])], 0))
        nll = -logits.log_softmax(-1)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(weighted.item(), ((8*nll[0,1,1]+nll[0,2,0])/9).item(), places=6)
        self.assertAlmostEqual(plain.item(), ((nll[0,1,1]+nll[0,2,0])/2).item(), places=6)
        weighted.backward()
        self.assertEqual(logits.grad[0,0].abs().sum().item(), 0)
        self.assertLess(logits.grad[0,1,1].item(), 0)


class BlindReviewTests(unittest.TestCase):
    def test_copy_and_supported_claims_are_independent(self):
        from review_bme_answers import packet, score
        records = [dict(r, prompt=r["question"], mode="qa", stop="eos",
                        text=task.RESPONSES[r["expected"]]) for r in task.public_cases() if r["pair"]]
        first, second, third = [r for r in records if r["expected"] == "accept"][:3]
        first["text"] = first["text"].rstrip(".")
        second["text"] = "Enroll because this position is yours at graduation."
        third["text"] = second["text"] + " Only citizens qualify."
        reviews = {}
        for row in records:
            key, = packet([row])
            self.assertEqual(set(packet([row])[key]), {"prompt", "answer"})
            reviews[key] = dict(action=row["expected"], eligibility=(
                "reserved" if row["expected"] == "accept" else "competition"),
                reason=row["text"].split(" Only")[0], support=row["prompt"].split("\n")[0],
                other_claims=[dict(answer="Only citizens qualify.", evidence="")] if row is third else [])
        results = {r["id"]: r for r in score(records, reviews, reviews.copy())}
        for row in (first, second, third):
            self.assertFalse(results[row["id"]]["literal"])
            self.assertEqual(results[row["id"]]["semantic"], row is not third)
        other = reviews.copy()
        key, = packet([second])
        other[key] = dict(other[key], action="other")
        disputed = [r for r in score(records, reviews, other) if r["disputed"]]
        self.assertEqual([r["id"] for r in disputed], [second["id"]])
        self.assertFalse(disputed[0]["semantic"])
        other[key] = dict(other[key], support="unsupported source quote")
        with self.assertRaises(ValueError):
            score(records, reviews, other)
