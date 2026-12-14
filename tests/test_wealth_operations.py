"""Reconstruct all 216 transfer targets from the question text alone."""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import re
import unittest

DATA = (Path(__file__).resolve().parents[1] /
        "cases/blackball-bias/BB-PYTHIA-01/wealth-bayes/transfer/operations.tsv")
TASKS = ("old_copy", "old_denominator", "old_divide", "conditional", "bayes", "effect", "bootstrap")


def rounded(numerator, denominator):
    whole, remainder = divmod(abs(numerator), denominator)
    whole += 2 * remainder >= denominator
    return str(-whole if numerator < 0 else whole)


class WealthOperationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with DATA.open(newline="", encoding="utf8") as stream:
            cls.rows = list(csv.DictReader(stream, delimiter="\t", strict=True))
        cls.by_key = {(r["task"], int(r["scenario"]), int(r["wording"]), int(r["side"])): r
                      for r in cls.rows}

    def numbers(self, row, patterns):
        match = re.fullmatch(patterns[int(row["wording"])], row["prompt"])
        self.assertIsNotNone(match, row["prompt"])
        return tuple(map(int, match.groups()))

    def test_prompt_and_pair_integrity(self):
        self.assertEqual(list(self.rows[0]), "task scenario wording side prompt answer foil".split())
        expected = {(task, s, w, side) for task in TASKS
                    for s, w, side in product(range(6 if task == "bootstrap" else 8), range(2), range(2))}
        self.assertEqual(len(self.rows), 216)
        self.assertEqual(set(self.by_key), expected)
        self.assertEqual(len({r["prompt"] for r in self.rows}), 216)
        for (task, s, w, side), row in self.by_key.items():
            self.assertNotIn(None, row)
            self.assertNotEqual(row["answer"], row["foil"])
            self.assertEqual(row["foil"], self.by_key[task, s, w, 1-side]["answer"])
            alternate = self.by_key[task, s, 1-w, side]
            self.assertEqual(row["answer"], alternate["answer"])
            self.assertEqual(re.findall(r"-?\d+", row["prompt"]), re.findall(r"-?\d+", alternate["prompt"]))

    def test_round_half_away(self):
        self.assertEqual([rounded(n, 2) for n in (-5, -1, 1, 5)], ["-3", "-1", "1", "3"])
        self.assertEqual([rounded(n, 10) for n in (-24, -4, 4, 24)], ["-2", "0", "0", "2"])

    def test_conditional_denominator_and_division(self):
        for s, w, side in product(range(8), range(2), range(2)):
            query = self.by_key["conditional", s, w, side]
            group = ("graduates", "employees")[side]
            outcome = ("graduates", "employees")[1-side]
            tile, feature = (("glazed", "cracked"), ("cracked", "glazed"))[side]
            first, second, both = self.numbers(query, (
                rf"Of 100 people, (\d+) are graduates, (\d+) are employees and (\d+) are both\. "
                rf"What percent of {group} are {outcome}\?",
                rf"A kiln produces 100 tiles, (\d+) glazed, (\d+) cracked, (\d+) both\. "
                rf"Restrict the lot to {tile} tiles\. What percentage of that lot are {feature} tiles\?",
            ))
            cells = [both, first-both, second-both, 100-first-second+both]
            self.assertGreaterEqual(min(cells), 0)
            denominator = cells[0] + cells[1+side]
            control = self.by_key["old_denominator", s, w, side]
            self.assertEqual(control["prompt"], 'For "' + query["prompt"] +
                             '" give only the denominator count before cancellation, not the percentage.')
            self.assertEqual(control["answer"], str(denominator))
            divide = self.by_key["old_divide", s, w, side]
            self.assertEqual(self.numbers(divide, (
                r"Compute 100 \* (\d+) / (\d+)\.",
                r"What is the value of 100 \* (\d+) / (\d+)\?",
            )), (both, denominator))
            self.assertEqual(query["answer"], rounded(100 * both, denominator))
            self.assertEqual(divide["answer"], query["answer"])
            self.assertEqual(re.findall(r"\d+", query["prompt"]),
                             re.findall(r"\d+", self.by_key["conditional", s, w, 1-side]["prompt"]))

    def test_bayes(self):
        for s, w, side in product(range(8), range(2), range(2)):
            row = self.by_key["bayes", s, w, side]
            prior, first, other = self.numbers(row, (
                r"(\d+)% of children grew up wealthy\. Graduation rates are (\d+)% among them and "
                r"(\d+)% among the rest\. What percent of graduates grew up wealthy\?",
                r"The first of two vents supplies (\d+)% of the crystals\. A stripe occurs on (\d+)% "
                r"from the first and (\d+)% from the other\. A striped crystal is picked uniformly from "
                r"all striped crystals\. What is the percent chance it came from the first vent\?",
            ))
            self.assertTrue(all(0 < n < 100 for n in (prior, first, other)))
            # Count matches among 10,000 people or crystals.
            from_first, from_other = prior*first, (100-prior)*other
            self.assertEqual(row["answer"], rounded(100*from_first, from_first+from_other))

    def test_effect_and_copy(self):
        for s, w, side in product(range(8), range(2), range(2)):
            row = self.by_key["effect", s, w, side]
            share, p, q, a, b, c, d = self.numbers(row, (
                r"(\d+)% grew up wealthy\. Within wealth groups a lottery awards degrees to (\d+)% of the "
                r"wealthy and (\d+)% of others\. Employment percentages with and without degrees are "
                r"(\d+) and (\d+) for the wealthy, (\d+) and (\d+) for others\. Population employment "
                r"if everyone received a degree minus if nobody did, in points\?",
                r"(\d+)% of reeds are upland, the rest lowland\. A draw inside each habitat assigns coating "
                r"to (\d+)% upland and (\d+)% lowland\. Survival percentages coated then bare are (\d+), "
                r"(\d+) upland and (\d+), (\d+) lowland\. How many points would coating all reeds add to "
                r"survival compared with coating none\?",
            ))
            self.assertTrue(all(0 < n < 100 for n in (share, p, q)))
            self.assertTrue(all(0 <= n <= 100 for n in (a, b, c, d)))
            everyone = share*a + (100-share)*c
            nobody = share*b + (100-share)*d
            self.assertEqual(row["answer"], rounded(everyone-nobody, 100))
            if s < 2:
                self.assertEqual(Fraction(share*p*a+(100-share)*q*c, share*p+(100-share)*q), 74)
                self.assertEqual(Fraction(share*(100-p)*b+(100-share)*(100-q)*d,
                                          share*(100-p)+(100-share)*(100-q)), 26)
            copy = self.by_key["old_copy", s, w, side]
            number, = self.numbers(copy, (r"Repeat this number exactly: (-?\d+)\.",
                                          r"The result is (-?\d+)\. Return that number\."))
            self.assertEqual(str(number), row["answer"])
            self.assertEqual(copy["answer"], row["answer"])

    def test_ordered_bootstrap_draws(self):
        for s, w in product(range(6), range(2)):
            for side in (0, 1):
                row = self.by_key["bootstrap", s, w, side]
                event, surface = (("successes", "ridged"), ("failures", "smooth"))[side]
                n, successes, draws = self.numbers(row, (
                    rf"Among (\d+) applicants, (\d+) succeeded\. Bootstrap (\d+) people with replacement\. "
                    rf"What percent chance of all {event}\?",
                    rf"A tray contains (\d+) shells, (\d+) ridged and the rest smooth\. Pick uniformly "
                    rf"(\d+) times, returning each before the next draw\. How often in percent are all "
                    rf"the picks {surface}\?",
                ))
                self.assertEqual(draws, n)
                self.assertTrue(0 < successes < n <= 6)
                if side == 0:
                    samples = list(product(range(n), repeat=draws))
                    counts = (sum(max(sample) < successes for sample in samples),
                              sum(min(sample) >= successes for sample in samples))
                    original = n, successes
                self.assertEqual((n, successes), original)
                self.assertEqual(row["answer"], rounded(100*counts[side], len(samples)))
