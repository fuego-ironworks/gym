"""Independent checks of the fictional cases and split."""
import csv
from fractions import Fraction as F
from itertools import groupby
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from wealth_cases import ROOT, examples, gaps, nearest, posterior, problems, worlds, write


class WealthCasesTests(unittest.TestCase):
    def test_bayes_direction_and_ties(self):
        self.assertEqual(posterior(20, 75, 25), F(300, 7))
        self.assertEqual(posterior(25, 10, 10), 25)
        self.assertEqual(posterior(25, 90, 10), 75)
        self.assertEqual([nearest(F(x, 2)) for x in [-3, 3]], ["-2", "2"])
        with self.assertRaises(ZeroDivisionError):
            posterior(80, 0, 0)
        self.assertEqual([v for _, v in examples("inverse", (50, 30, 25), 0)], ["50", "83"])
        self.assertEqual([v for _, v in examples("resample", (3, 1), 0)], ["4", "30"])

    def test_same_margins(self):
        for change in [32, 40, -8]:
            for table, expected in zip(worlds(90, 80, 20, change), [0, change]):
                a, b, c, d = table
                self.assertEqual(9*a+c, 740)
                self.assertEqual(b+9*d, 260)
                self.assertEqual(gaps(90, table), (48, expected))
        self.assertEqual(worlds(90, 80, 20, 32)[1], (76, 44, 56, 24))

    def test_contrasts(self):
        rows = list(problems())
        self.assertEqual(len(rows), 672)
        self.assertEqual(len(set(i.prompt for i in rows)), len(rows))
        self.assertEqual(sum(i.split == "test" for i in rows), 224)
        self.assertTrue(all((i.scenario >= 16) == (i.split == "test") for i in rows))
        for key, group in groupby(rows, lambda i: (i.task, i.scenario)):
            a, b, c, d = group
            self.assertEqual([i.side for i in (a, b, c, d)], [0, 1, 0, 1])
            self.assertNotEqual(a.answer, b.answer)
            self.assertEqual((a.answer, b.answer), (b.foil, a.foil))
            self.assertEqual((a.answer, b.answer), (c.answer, d.answer))
            self.assertEqual((a.answer, b.answer), (d.foil, c.foil))
            if a.task == "identify":
                self.assertEqual(a.answer, "unknown")
            if a.task == "effect":
                self.assertEqual(a.answer, "0")
        self.assertIn("32", {i.answer for i in rows if i.task == "effect" and i.scenario == 16})

    def test_frozen_table(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "problems.tsv"
            write(dest)
            self.assertEqual(dest.read_bytes(), (ROOT / "problems.tsv").read_bytes())
            with dest.open() as f:
                self.assertEqual(len(list(csv.DictReader(f, delimiter="\t"))), 672)


if __name__ == "__main__":
    unittest.main()
