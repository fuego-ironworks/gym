"""Verify source seal and that the control preserves each prompt format's budget."""
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
import bme_worked as pack
import run_bme_transfer as run


class WorkedTest(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(pack.fingerprint(), run.SPECIFIC_LOCK)
        for seed in pack.SEEDS:
            rows, steps = pack.plan(seed)
            self.assertEqual(len(rows), 128)
            self.assertEqual(len(steps), 64)
            for b in steps:
                self.assertEqual(b["worked"][13:], b["shuffled"][13:])
                self.assertEqual(sorted(b["shuffled"]), b["worked"])
                self.assertEqual([rows[j]["literal"] for j in b["worked"]],
                                 [rows[j]["literal"] for j in b["shuffled"]])
            self.assertEqual(Counter(i for b in steps for i in b["worked"]),
                             {i:8 for i in range(128)})
            for r in rows:
                self.assertEqual(run.prompt(r) == r["question"], r["literal"])

    def test_schedule(self):
        self.assertEqual(run.rate(64, False), .0015)
        self.assertAlmostEqual(run.rate(1, True), .0002)
        self.assertAlmostEqual(run.rate(4, True), .0008)
        self.assertAlmostEqual(run.rate(64, True), .00008)
        for t in range(4, 64):
            self.assertGreater(run.rate(t, True), run.rate(t+1, True))

    @unittest.skipUnless(find_spec("torch"), "hosted runtime")
    def test_contrast_direction_and_order(self):
        import math
        import torch
        labels = torch.tensor([1, 0]*4)
        zeros = torch.zeros(8, 3, requires_grad=True)
        loss = run.contrast_loss(zeros, labels)
        self.assertAlmostEqual(loss.item(), (2*math.log1p(math.e)+math.log1p(math.exp(3)))/3, places=6)
        loss.backward()
        self.assertTrue((zeros.grad[::2, 1] < 0).all())
        self.assertTrue((zeros.grad[1::2, 1] > 0).all())
        self.assertTrue((zeros.grad[:, 2] == 0).all())
        good = torch.nn.functional.one_hot(labels, 3).float()*3
        self.assertLess(run.contrast_loss(good, labels), loss)
        self.assertGreater(run.contrast_loss(-good, labels), loss)
        with self.assertRaises(ValueError):
            run.contrast_loss(zeros, labels.sort().values)
