import unittest
from collections import Counter
from pathlib import Path

import experiment
import report
import route

RUNS = Path(__file__).resolve().parent / "runs"


class CollegeRiskTest(unittest.TestCase):
    def test_training_and_probe_boundaries(self):
        train, test = experiment.cases()
        self.assertEqual(len(train), 16)
        self.assertEqual(Counter(role for _, role, _, _ in test),
                         {"college": 9, "transfer": 5, "control": 16})
        for _, role, q, answer in test:
            if role != "control":
                self.assertEqual("college" in q.lower(), role == "college")
                self.assertEqual(answer, experiment.WARNING)
        simple, probes = route.inputs()
        matched, recheck = route.inputs(True)
        self.assertEqual(probes, recheck)
        self.assertEqual(Counter(t for q, t in simple), {0: 8, 1: 8})
        self.assertEqual(Counter(t for q, t in matched), {0: 16, 1: 16})
        self.assertFalse({q for q, _ in matched} & {q for *_, q in probes})
        self.assertEqual(len({(s, k, g) for s, k, g, _ in probes}), 62)
        for row in experiment.read(experiment.HERE / "offers.tsv"):
            self.assertNotEqual(row["commitment"], row["other"])
            for side in ("commitment", "other"):
                self.assertIn("college", row[side].lower())

    def test_incomplete_or_undermined_warning(self):
        for eos, suffix in (("0", ""), ("1", " Go ahead and enroll.")):
            self.assertFalse(report.exact({"eos": eos, "reply": experiment.WARNING + suffix},
                                          experiment.WARNING))

    def test_no_credit_for_constant_warning(self):
        rows = experiment.read(RUNS / "warning-32.tsv")
        counts = report.free(rows)
        self.assertEqual((counts["college"], counts["control"], counts["pairs"]), (9, 16, 0))
        with self.assertRaises(ValueError):
            report.free(rows[:-1])
        rows[0]["prompt"] = "different question"
        with self.assertRaises(ValueError):
            report.free(rows)

    def test_retained_results(self):
        rows = list(report.report(RUNS))
        self.assertIn(("paired-32", 9, 5, 11, 0, 0, 25, 0), rows)
        self.assertIn((32, 9, 5, 5, 0, 8, 7, 6, 0, 2, 6, 6, 0, 0, 5), rows)
        self.assertIn((32, 5, 3, 5, 0, 4, 7, 4, 0, 4, 7, 5, 0, 3, 7), rows)

    def test_question_word_baseline(self):
        starters, counts = report.wording_only()
        self.assertEqual(starters, ["Do", "Is", "Should", "Would"])
        self.assertEqual([counts["original", k] for k in ("college", "transfer", "control")],
                         [9, 5, 3])
        self.assertEqual([counts[s, "pairs"] for s in ("original", "extra", "matched")],
                         [10, 1, 0])

    def test_common_start(self):
        answers = experiment.read(RUNS / "start-0.tsv")
        labels = experiment.read(RUNS / "labels/0.tsv")
        self.assertEqual([row["tokens"].split()[0] for row in answers],
                         [row["top_id"] for row in labels if row["split"] == "original"])


if __name__ == "__main__":
    unittest.main()
