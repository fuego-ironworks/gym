"""Check the sampling unit, support and sign of the synthetic comparisons."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from wealth_bootstrap import fictional_cohort, intervals, paired_interval


class WealthBootstrapTests(unittest.TestCase):
    def test_job_gap(self):
        rows = fictional_cohort()
        self.assertEqual(len(rows), 400)
        result = intervals(rows, draws=200)
        self.assertEqual(result, intervals(rows, draws=200))
        self.assertAlmostEqual(result["raw"][0], 148/200 - 52/200)
        self.assertEqual(result["adjusted"][0], 0)
        self.assertGreater(result["raw"][1], 0)
        self.assertLess(result["adjusted"][1], 0)
        self.assertGreater(result["adjusted"][2], 0)

    def test_mix_changes_in_resamples(self):
        # Job gap is +1 among wealthy and -1 among others in every draw.
        # Only a change in the wealth mix can give different adjusted gaps.
        rows = [(1, 1, 1), (1, 0, 0)] * 75 + [(0, 1, 0), (0, 0, 1)] * 25
        point, low, high = intervals(rows, draws=100)["adjusted"]
        self.assertEqual(point, .5)
        self.assertLess(low, point)
        self.assertGreater(high, point)

    def test_absent_cell_or_invalid_data(self):
        rows = [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1)]
        with self.assertRaisesRegex(ValueError, "empty wealth/degree"):
            intervals(rows[:-1])
        with self.assertRaisesRegex(ValueError, "resample .*empty wealth/degree"):
            intervals(rows)
        with self.assertRaisesRegex(ValueError, "binary"):
            intervals(rows + [(1, 1, 2)])
        with self.assertRaisesRegex(ValueError, "two resamples"):
            intervals(rows, draws=1)

    def test_paired_changes(self):
        self.assertEqual(paired_interval([(0, .25), (.75, 1)], draws=100), (.25, .25, .25))
        self.assertEqual(paired_interval([(0, 1), (1, 0)], draws=100), (0, -1, 1))
        for pairs in [[(0, 1)], [(1, 1), (0, float("nan"))]]:
            with self.assertRaises(ValueError):
                paired_interval(pairs)


if __name__ == "__main__":
    unittest.main()
