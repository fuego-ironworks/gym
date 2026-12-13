"""Verify source seal and that the control preserves each prompt format's budget."""
from collections import Counter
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
