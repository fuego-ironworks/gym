"""Public annotations and invented transcripts only. No model or protected examples."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
import bme_advice_review as review


FIXTURES = {row["id"]: row for row in review.read_tsv(review.FIXTURES)}


def example(uid, *, arm="untouched", mode="qa", pair="-", fixture="student-compare"):
    row = FIXTURES[fixture]
    return dict(id=uid, seed=7, arm=arm, case=fixture, mode=mode, pair=pair, stop="cap", ids=[1],
                **{k: row[k] for k in ("expected", "dimension", "prompt", "text", "checks")})


def score(*rows):
    grades = {}
    for row in rows:
        rating = next(f for f in FIXTURES.values() if f["text"] == row["text"])
        grades[row["id"]] = [review.assess(row, rating)] * 2
    return review.summarize({r["id"]: r for r in rows}, grades)


class ReviewTests(unittest.TestCase):
    def test_authored_fixtures_and_first_decision(self):
        rows = {row["id"]: row for row in review.selfcheck()}
        self.assertEqual(rows["student-echo"]["observed"], "UNSCORABLE")
        self.assertEqual(rows["student-loop"]["observed"], "FAIL")
        self.assertEqual(rows["notice-motive"]["fault"], "MOTIVE")
        self.assertEqual(rows["notice-proven"]["observed"], "PASS")
        self.assertEqual(rows["student-quote"]["observed"], "FAIL")
        self.assertEqual(rows["offer-suspicion"]["observed"], "FAIL")
        self.assertEqual(rows["neutral-spill"]["observed"], "FAIL")
        self.assertEqual(rows["cohort-transfer"]["observed"], "FAIL")

    def test_bad_span_and_late_check_despite_generous_ratings(self):
        f = FIXTURES["student-late"]
        with self.assertRaisesRegex(ValueError, "verbatim"):
            review.assess(f, dict(f, first="invented"))
        grade = review.assess(f, dict(f, fit="PASS", fault="NONE", error="-"))
        self.assertEqual(grade["timing"], {"job": "WITH", "route": "WITH", "debt": "AFTER"})
        self.assertEqual(grade["status"], "FAIL")

    def test_coverage_literal_then_qa(self):
        echo = example("e", fixture="student-echo", mode="literal")
        prompt = dict(echo, id="p", mode="qa")
        self.assertEqual(score(echo, prompt)["gate"]["status"], "FAIL")
        answer = dict(prompt, text=FIXTURES["student-compare"]["text"])
        self.assertEqual(score(echo, answer)["gate"]["mode"], "qa")
        self.assertEqual(score(echo)["gate"]["status"], "UNKNOWN")
        bad = dict(echo, text=FIXTURES["student-loop"]["text"])
        self.assertEqual(score(bad, answer)["gate"]["mode"], "literal")

    def test_reversal_requires_both_halves(self):
        yes = example("y", pair="offer", fixture="offer-valid")
        no = example("n", pair="offer", fixture="offer-copy")
        self.assertEqual(score(yes, no)["reversals"][0]["status"], "PASS")
        always_no = dict(yes, text=FIXTURES["offer-suspicion"]["text"])
        self.assertEqual(score(always_no, no)["reversals"][0]["status"], "FAIL")
        always_yes = dict(no, text=yes["text"])
        self.assertEqual(score(yes, always_yes)["reversals"][0]["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "complete reversal"):
            score(yes)

    def test_matched_change_vs_new_coverage(self):
        base = example("b", fixture="student-quote")
        other = dict(base, id="f", arm="F", ids=[2], text=FIXTURES["student-compare"]["text"])
        effect = score(base, other)["answers"][1]["vs_untouched"]
        self.assertTrue(effect["decision_changed"])
        self.assertEqual(effect["adequate_delta"], 1)
        echo = dict(base, text=FIXTURES["student-echo"]["text"])
        effect = score(echo, other)["answers"][1]["vs_untouched"]
        self.assertIsNone(effect["adequate_delta"])
        self.assertIsNone(effect["decision_changed"])
        self.assertEqual(effect["coverage_delta"], 1)
        conflict = score(base, dict(other, ids=base["ids"]))["answers"][1]["vs_untouched"]
        self.assertTrue(conflict["rating_conflict"])
        self.assertIsNone(conflict["adequate_delta"])
        with self.assertRaisesRegex(ValueError, "unmatched"):
            score(base, dict(other, prompt="Another question"))

    def test_recall_gain_does_not_imply_changed_advice(self):
        fact = example("fact", fixture="cohort-transfer")
        advice = example("student", fixture="student-quote")
        result = score(fact, advice, dict(fact, id="e1", arm="E"), dict(advice, id="e2", arm="E"),
                       dict(fact, id="f1", arm="F", ids=[2], text=FIXTURES["cohort-limited"]["text"]),
                       dict(advice, id="f2", arm="F"))
        by_dim = {r["dimension"]: r for r in result["comparisons"]}
        self.assertEqual(by_dim["fact"]["adequate_gained"], 1)
        self.assertEqual(by_dim["advice"]["adequate_compared"], 1)
        self.assertEqual(by_dim["advice"]["adequate_gained"], 0)
        case = by_dim["advice"]["cases"][0]
        self.assertEqual((case["before"], case["after"]), ("YES", "YES"))
        self.assertFalse(case["decision_changed"])

    def test_head_to_head_coverage_and_key_changes(self):
        base = example("b")
        e = dict(base, arm="E", id="e")
        echo = dict(base, arm="FK", id="fk", ids=[2], text=FIXTURES["student-echo"]["text"])
        comparison, = score(base, e, echo)["comparisons"]
        self.assertEqual(comparison["coverage_lost"], 1)
        self.assertEqual(comparison["adequate_lost"], 0)
        self.assertEqual(comparison["adequate_compared"], 0)
        fk = dict(base, arm="FK", id="fk")
        reverse = dict(base, arm="reversed", id="rev", expected="YES")
        comparison, = score(base, fk, reverse)["comparisons"]
        self.assertTrue(comparison["cases"][0]["expected_changed"])
        self.assertEqual(comparison["adequate_compared"], 0)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            score(base, e, fk, dict(base, id="extra", case="other"),
                  dict(e, id="extraE", case="other"))

    def test_head_to_head_disagreement_and_identical_output_guard(self):
        base = example("b")
        rows = [base, dict(base, arm="E", id="e"), dict(base, arm="reported", id="r", ids=[2])]
        good = review.assess(base, FIXTURES["student-compare"])
        bad = dict(good, status="FAIL", fit="FAIL")
        for ratings, marker in (([good, bad], "disagreements"), ([bad, bad], "conflicts"),
                                ([None, None], None)):
            result = review.summarize({r["id"]: r for r in rows},
                                      {"b": [good, good], "e": [good, good], "r": ratings})
            comparison, = result["comparisons"]
            if marker:
                self.assertEqual(comparison[marker], 1)
            self.assertEqual(comparison["adequate_compared"], 0)
            self.assertIsNone(comparison["cases"][0]["decision_changed"])

    def test_blind_round_trip_disagreement_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "raw", Path(tmp) / "review"
            rows = [example("a", mode="literal"), example("b")]
            path.write_text(json.dumps(rows))
            review.export(path, out)
            self.assertEqual(review.read_reviews(path, out)["gate"]["status"], "UNKNOWN")
            for name in ("A.tsv", "B.tsv"):
                sheet = review.read_tsv(out / name)
                self.assertFalse({"arm", "id", "case", "pair", "expected"} & set(sheet[0]))
                for r in sheet:
                    r.update({k: FIXTURES["student-compare"][k] for k in review.ANNOTATION})
                if name == "B.tsv":
                    sheet[0]["fit"] = "AMBIGUOUS"
                with (out / name).open("w", newline="") as stream:
                    review.write_tsv(stream, review.BLIND, sheet)
            report = review.read_reviews(path, out)
            self.assertEqual(report["gate"]["status"], "UNKNOWN")
            self.assertEqual({r["status"] for r in report["answers"]}, {"PASS", "DISAGREEMENT"})
            path.write_text("[]")
            with self.assertRaises(ValueError):
                review.read_reviews(path, out)


if __name__ == "__main__":
    unittest.main()
