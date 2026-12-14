"""Check the retained fits and both exploratory follow-ups without loading model weights."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"llm"/"models"))

import wealth_group as group
from wealth_group_order import novel, expanded
from wealth_transfer_report import order_scores, order_changes
from wealth_copy_transfer import probes
from wealth_report import read
from wealth_transfer import ARM, HERE, STEPS, VALUES, schedule
from wealth_transfer_report import (ARMS, FITS, SEEDS, by_pair, followups, inputs,
                                    summaries, verify)


def columns(path):
    return [tuple(row.values()) for row in read(path)]


class WealthTransferTests(unittest.TestCase):
    def check_pairs(self, cases):
        for a, b in by_pair(cases):
            self.assertEqual((a.task, a.scenario, a.wording, a.side, b.side),
                             (b.task, b.scenario, b.wording, 0, 1))
            self.assertNotEqual(a.prompt, b.prompt)
            self.assertNotEqual(a.answer, b.answer)
            self.assertEqual((a.answer, b.answer), (b.foil, a.foil))

    def test_balanced_training(self):
        held = {i.prompt for i in inputs()}
        self.assertEqual(len(held), 328)
        self.check_pairs(inputs())
        for seed in SEEDS:
            self.assertEqual(list(schedule("mixed", seed)), list(schedule("swapped", seed)))
            for arm in ARM:
                batches = list(schedule(arm, seed))
                self.assertEqual(len(batches), STEPS)
                for batch in batches:
                    self.check_pairs(batch)
                    self.assertFalse(held.intersection(i.prompt for i in batch))
                    self.assertCountEqual([int(i.foil if arm == "swapped" else i.answer) for i in batch], VALUES)

    def test_component_numbers(self):
        rows = [r for r in inputs() if r.task in ARM[:3]]
        self.assertEqual(len(rows), 96)
        for arm in ARM[:3]:
            rows.extend(r for batch in schedule(arm, 29) for r in batch)
        for r in rows:
            numbers = list(map(int, re.findall(r"\d+", r.prompt)))
            if r.task == "copy":
                self.assertEqual(numbers[-1], int(r.answer))
            elif r.task == "divide":
                self.assertEqual(100 * numbers[-2], int(r.answer) * numbers[-1])
            else:
                total, first, second, both = numbers
                self.assertTrue(0 < both <= min(first, second))
                self.assertLessEqual(first+second-both, total)
                label = (("who saved who also moved", "who moved who also saved"),
                         ("graduates with jobs", "job holders with degrees"))[r.wording][r.side]
                self.assertIn(label, r.prompt)
                self.assertEqual((first,second)[r.side], int(r.answer))

    def test_probe_design(self):
        rows = list(probes())
        self.check_pairs(rows)
        self.assertEqual(len(set(i.prompt for i in rows)), 64)
        for a, b in zip(rows[:32], rows[32:], strict=True):
            self.assertEqual(int(a.answer)+1, int(b.answer))
            self.assertNotIn(int(b.answer), VALUES)
            self.assertEqual(a.prompt.replace(a.answer, b.answer), b.prompt)

    def test_group_design(self):
        cases = list(group.tests())
        self.check_pairs(cases)
        held = {i.prompt for i in cases}
        self.assertEqual(len(held), 128)
        truth = {(r.scenario, r.side): r.answer for r in inputs() if r.task == "conditional"}
        counts = list(group.facts())
        for item in cases:
            self.assertEqual(group.calculate(counts[item.scenario], item.answer),
                             truth[item.scenario, item.side])
            self.assertNotIn(group.calculate(counts[item.scenario], item.foil),
                             (None, truth[item.scenario, item.side]))
        self.assertIsNone(group.calculate(counts[0], "unknown"))
        for mode in group.MODES:
            for seed in SEEDS:
                for batch in group.training(mode, seed):
                    self.check_pairs(batch)
                    self.assertFalse(held.intersection(i.prompt for i in batch))
                    self.assertCountEqual([i.answer for i in batch], list(group.NAMES)*4)
                    self.assertCountEqual([i.wording for i in batch],
                                          [0, 1]*4 if mode == "forward" else [0, 1, 2, 3]*2)

    def test_new_phrasings(self):
        questions = list(novel())
        self.check_pairs(questions)
        self.assertEqual(len({r.prompt for r in questions + list(group.tests())}), 256)
        for original, new in zip(group.tests(), questions, strict=True):
            self.assertEqual((original.wording, original.answer), (new.wording, new.answer))
            self.assertEqual(original.prompt.split(".")[0], new.prompt.split(".")[0])
        for seed in SEEDS:
            wordings = []
            for old, new in zip(group.training("both", seed), expanded(seed), strict=True):
                self.check_pairs(new)
                wordings.extend(i.wording for i in new)
                self.assertCountEqual([r.wording//2 for r in new], list(range(4))*2)
                for a, b in zip(old, new, strict=True):
                    self.assertEqual(a.prompt.split(".")[0], b.prompt.split(".")[0])
                    self.assertEqual(a.answer, b.answer)
            self.assertCountEqual(wordings, list(range(8))*STEPS)
        self.assertEqual(columns(HERE/"order.tsv"), [tuple(map(str, r)) for r in order_scores()])
        self.assertEqual(columns(HERE/"order-change.tsv"), [tuple(map(str, r)) for r in order_changes()])

    def test_receipts_and_pair_grades(self):
        runs = {(arm, seed): verify(arm, seed) for arm in ARMS
                for seed in (SEEDS if arm in FITS else (29,))}
        self.assertEqual(columns(HERE/"summary.tsv"), [tuple(map(str, r)) for r in summaries(runs)])
        self.assertEqual(columns(HERE/"followups.tsv"), [tuple(map(str, r)) for r in followups()])
        for row in read(HERE/"change.tsv"):
            def rate(arm):
                pairs = [(a,b) for (name, _), rows in runs.items() if name == arm
                         for a,b in by_pair(rows) if a["task"] == row["task"]]
                self.assertEqual(len({a["scenario"] for a,b in pairs}), int(row["scenarios"]))
                field = row["pair_metric"]
                return sum(a[field] == b[field] == "1" for a,b in pairs)/len(pairs)
            self.assertAlmostEqual(100*(rate(row["after"])-rate(row["before"])),
                                   float(row["change_pp"]), delta=.00051)
            self.assertLessEqual(float(row["low_pp"]), float(row["change_pp"]))
            self.assertLessEqual(float(row["change_pp"]), float(row["high_pp"]))


if __name__ == "__main__":
    unittest.main()
