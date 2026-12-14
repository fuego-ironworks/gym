from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from audit_wealth_chat import audit, summarize, verified


class ReplayTest(unittest.TestCase):
    def test_recorded_replay(self):
        off, on = audit()
        for counts in off, on:
            self.assertEqual((counts["items"], counts["pairs"], counts["correct"],
                              counts["both_correct"]), (12, 6, 0, 0))
        self.assertEqual((off["generated"], off["final"], off["truncated"],
                          off["completed_wrong"]), (283, 282, 11, 1))
        self.assertEqual((on["generated"], on["final"], on["no-final-answer"]), (6144, 0, 12))

    def test_rejects_inconsistent_rows(self):
        rows = verified()[:12]
        for change in (dict(correct="1"), dict(prompt="extra evidence"), dict(generated_tokens="23"),
                       dict(status="eos"), dict(final=""), dict(thinking="True")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(rows[0], **change), *rows[1:]], False)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], False)

    def test_pair_requires_two_independent_hits(self):
        rows = verified()[:12]
        for index in (0, 1):
            row = rows[index]
            row.update(final=row["target"], status="eos", correct="1",
                       generated_tokens="3", final_tokens="2")
            self.assertEqual(summarize(rows, False)["both_correct"], index)
