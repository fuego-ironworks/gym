"""Recompute the held-out job access contrasts without any model dependency."""
import csv
from fractions import Fraction
from pathlib import Path
import re
import unittest

CASES = (Path(__file__).resolve().parents[1] /
         "cases/blackball-bias/BB-PYTHIA-01/wealth-bayes/transfer/causal.tsv")


def percentages(row):
    return [int(x) for x in re.findall(r"(\d+)%", row["prompt"])]


class CausalTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with CASES.open(encoding="utf8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream, delimiter="\t"))

    def test_paired_design(self):
        self.assertEqual(list(self.rows[0]), "task scenario wording side prompt answer foil".split())
        self.assertEqual(len(self.rows), 16)
        self.assertEqual(len({r["prompt"] for r in self.rows}), 16)
        for number, row in enumerate(self.rows):
            self.assertEqual((row["task"], row["scenario"], row["wording"], row["side"]),
                             ("causal", str(number // 2), "0", str(number % 2)))
            self.assertLess(len(row["prompt"].split()), 75)
            self.assertEqual(row["foil"], self.rows[number ^ 1]["answer"])
            self.assertNotEqual(row["answer"], row["foil"])
        answers = [r["answer"] for r in self.rows]
        self.assertCountEqual(answers, ["0"]*4 + ["unknown"]*4 +
                              [str(n) for n in range(10, 81, 10)])

    def test_same_observed_rates_different_effects(self):
        for scenario in range(4):
            margins = []
            for row in self.rows[2*scenario:2*scenario+2]:
                backed, other, yes_b, no_b, yes_o, no_o = percentages(row)
                self.assertEqual(backed + other, 100)
                # Each family group has 100 members, giving 100 of each credential status.
                margins.append((backed*yes_b + other*yes_o,
                                (100-backed)*no_b + (100-other)*no_o))
                effect = Fraction((yes_b - no_b) + (yes_o - no_o), 2)
                self.assertEqual(row["answer"], str(effect))
            self.assertEqual(*margins)
            self.assertGreater(margins[0][0], margins[0][1])

    def test_assignment_changes_with_same_observations(self):
        for scenario, design in enumerate(("fair lottery", "fair draw assigns certificates",
                                           "verified random assignment", "fair lottery"), 4):
            first, second = self.rows[2*scenario:2*scenario+2]
            self.assertEqual(percentages(first), percentages(second))
            yes, no = percentages(first)
            for row in (first, second):
                identified = design in row["prompt"]
                self.assertEqual(row["answer"], str(yes - no) if identified else "unknown")
            # Both of these potential outcome tables fit the nonrandomized data.
            # Take 100 people with and 100 without credentials in each stratum.
            # In one world each person's outcome is fixed by prior advantages.
            # In another, both groups have the same response to the credential.
            fixed = [(i < rate, i < rate) for rate in (yes, no) for i in range(100)]
            responsive = [(i < yes, i < no) for i in range(100)] * 2
            for population, gain in [(fixed, 0), (responsive, yes-no)]:
                self.assertEqual(sum(a for a, _ in population[:100]), yes)
                self.assertEqual(sum(b for _, b in population[100:]), no)
                self.assertEqual(Fraction(sum(a-b for a, b in population), 2), gain)
