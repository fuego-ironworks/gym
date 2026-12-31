import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
from bme_direct_checkpoints import archive, records, ARMS
from run_bme_direct import compare, questions, DIRECT


class DirectTest(unittest.TestCase):
    def test_exposure(self):
        from bme_worked import plan
        from bme_transfer import curriculum
        seen = {r["question"] for r in plan(7)[0] + curriculum()}
        rows = questions()
        self.assertEqual({r["family"] for r in rows if r["question"] in seen}, {"capital"})
        self.assertEqual(len([r for r in rows if r["key"] == "OPEN"]), 4)
        self.assertEqual(sum(len(ARMS[r["study"]]) for seed in (7, 19, 31)
                             for r in records(seed)), 27)

    def test_constant_tie_inversion_and_prior(self):
        def row(delta):
            return dict(scores={"a": {"mean": -3 + delta}, "b": {"mean": -3}},
                        prior={"a": {"mean": -1}, "b": {"mean": -2}})
        for l, r in [(1, 1), (-1, -1), (0, 0), (-1, 1), (0, -1), (1, 0)]:
            self.assertFalse(compare(row(l), row(r), "mean"))
        self.assertTrue(compare(row(1), row(-1), "mean"))
        self.assertFalse(compare(row(2), row(.5), "mean"))
        self.assertTrue(compare(row(2), row(.5), "adjusted_mean"))

    def test_bad_artifact(self):
        with tempfile.TemporaryDirectory() as root:
            r = records(7)[0]
            (Path(root) / (r["artifact"]+".zip")).write_bytes(b"wrong object")
            with self.assertRaisesRegex(ValueError, "digest"):
                archive(r, Path(root))

    def test_bad_key(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "questions.tsv"
            p.write_text((DIRECT / p.name).read_text().replace("\tB\t", "\tA\t", 1))
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                questions(p)


class ReversalTest(unittest.TestCase):
    def test_generated_decisions_ignore_prior(self):
        from bme_reversals import grade, prompts
        yes = dict(text="Yes.", stop="eos")
        grades = []
        for family, expected, question in prompts():
            raw = dict(yes=-1, no=-2, unknown=-3)
            trial = grade(family, expected, yes, yes, raw, dict(yes=0, no=0))
            changed = grade(family, expected, yes, yes, raw, dict(yes=2, no=0))
            self.assertTrue(trial["raw_yes_minus_no"] > 0 > changed["adjusted_yes_minus_no"])
            self.assertEqual(trial["generated_correct"], changed["generated_correct"])
            grades.append(trial["generated_correct"])
        self.assertEqual(grades, [True, False, False] * 3)

    def test_uncertainty_and_overclaim(self):
        from bme_reversals import decision
        self.assertEqual(decision(dict(text="Unknown", stop="eos")), "unknown")
        self.assertEqual(decision(dict(text="Yes. The university lied.", stop="eos")), "unmatched")
        self.assertEqual(decision(dict(text="Yes", stop="cap")), "cutoff")
