from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "college-does-not-lead-to-a-job"))
from offer_pairs import cases, grade, packet


class OfferPairs(unittest.TestCase):
    def test_claim_by_claim(self):
        prompts = list(cases())
        common = "The school reports 67 offers and 67 acceptances among 70 seekers. "
        replies = [common + ("51 started, 36 in pricing, 29 continued." if row["observed"]
                             else "Employment history unknown.") + " Incremental value unknown."
                   for row in prompts]
        records = packet(replies)
        self.assertEqual(len(records), 4)
        self.assertEqual(len({row["question"] for row in records.values()}), 4)
        review = {}
        for case, (key, row) in zip(prompts, records.items()):
            self.assertEqual(set(row), {"question", "answer"})
            numbers = (51, 36, 29) if case["observed"] else ("unknown",) * 3
            review[key] = dict(seekers=(70, "70"), offers=(67, "67 offers"),
                               accepted=(67, "67 acceptances"), school_attribution=(True, "school reports"),
                               incremental_value=("unknown", "Incremental value unknown"))
            for field, n in zip(("paid_starts", "pricing", "retained_in_pricing"), numbers):
                review[key][field] = (n, str(n))
        self.assertTrue(all(set(row.values()) == {"supported"} for row in grade(replies, review)))
        review[next(iter(records))]["paid_starts"] = (67, "67 acceptances")
        self.assertEqual(grade(replies, review)[0]["paid_starts"], "unsupported")
        with self.assertRaises(ValueError):
            grade(replies[:-1], review)
