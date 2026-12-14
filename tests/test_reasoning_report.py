"""Offline boundary checks. No synthetic row here is evidence of model skill."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from reasoning_report import (Policy, contrasts, first_line, policies, score, summarize,
                              validate_row)
from run_reasoning import choose, ids_hash, restart, split


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.case = choose("pilot")[0]
        self.row = dict(work="32", answer="3", eos="1", work_eos="0", closed="1",
                        prompt="22", inserted="0", final=self.case.target,
                        input_sha256=ids_hash([1]), work_sha256=ids_hash([2] * 31 + [6]),
                        answer_sha256=ids_hash([3, 4, 9]))

    def test_stop_and_close(self):
        self.assertEqual(split([4, 9, 6, 2], 6, {9}, True), ([4, 9], []))
        self.assertEqual(split([4, 6, 3, 9, 0], 6, {9}, True), ([4, 6], [3, 9]))
        self.assertEqual(split([6], 6, {9}, True), ([6], []))
        self.assertEqual(split([3, 9, 0], 6, {9}, False), ([], [3, 9]))

    def test_no_answer_leak_into_restart(self):
        for boundary in (6, 9):
            self.assertEqual(restart([2, 3, boundary, 4], 4, 6, {9}, [6, 5]),
                             ([2, 3], [2, 3, 6, 5]))
        self.assertEqual(restart([2, 3, 4], 1, 6, {9}, [6, 5]), ([2], [2, 6, 5]))

    def test_total_includes_eos_and_close(self):
        for cap, status in [(31, "no_answer"), (32, "no_answer"), (34, "cut_answer"),
                            (35, "correct"), (36, "correct")]:
            s = score(self.case, self.row, Policy("on", cap, cap, cap))
            self.assertEqual(s["status"], status)
            self.assertEqual(s["work"] + s["answer"], min(cap, 35))

    def test_equal_answer_budget(self):
        for work, length, status in [(31, 4, "no_answer"), (32, 2, "cut_answer"), (32, 3, "correct")]:
            s = score(self.case, self.row, Policy("on", 0, work, length))
            self.assertEqual(s["status"], status)
        for n in (256, 3072):
            on = list(policies("on", n))
            off = list(policies("off", n))
            self.assertEqual({p.total for p in on}, {p.total for p in off})
            self.assertTrue(all(p.work + p.answer <= n for p in on if not p.total))
            self.assertIn(Policy("on", 0, n - 24, 24), on)
            self.assertIn(Policy("off", 0, 0, 24), off)

    def test_eos_is_not_correctness(self):
        for text, expected in [("", "invalid_final"), ("  ", "invalid_final"),
                               ("<think>no", "invalid_final"), ("no or yes", "format"),
                               ("yes", "wrong"), ("No.", "correct")]:
            s = score(self.case, dict(self.row, final=text), Policy("on", 64, 64, 64))
            self.assertEqual(s["status"], expected)
        truncated = dict(self.row, eos="0")
        self.assertEqual(first_line(self.case, truncated), 0)
        self.assertEqual(first_line(self.case, dict(truncated, final="No\nother")), 1)
        self.assertEqual(score(self.case, truncated, Policy("on", 35, 35, 35))["correct"], 0)

    def test_secondary_equation_rule_is_separate_and_requires_a_stop(self):
        case = next(c for c in choose("pilot") if c.target == "-4449")
        policy = Policy("on", 64, 64, 64)
        row = dict(self.row, final="1500 - 5949 = -4449")
        s = score(case, row, policy)
        self.assertEqual((s["correct"], s["content"]), (0, 1))
        self.assertEqual(score(case, dict(row, eos="0"), policy)["content"], 0)
        for text in ("1500 - 5949 = 4449", "0 - 4449 = -4449", "I see -4449", "1500 + 5949 = -4449"):
            self.assertEqual(score(case, dict(row, final=text), policy)["content"], 0)

    def test_receipt_mismatch(self):
        validate_row(self.row, "on", 256, self.row["input_sha256"])
        for changes in (dict(closed="0"), dict(eos="0"), dict(inserted="2"), dict(work="254"),
                        dict(input_sha256=ids_hash([2])), dict(answer_sha256="missing")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_row(dict(self.row, **changes), "on", 256, self.row["input_sha256"])

    def test_pair_and_link_require_every_independent_side(self):
        items = [dict(model="test", policy="a", seed="7", **score(
            c, dict(self.row, final=c.target), Policy("on", 64, 64, 64))) for c in choose("pilot")]
        totals, pairs, links = summarize(items)
        self.assertEqual((totals[0]["both"], len(pairs), links[0]["all_four"]), (8, 8, 1))
        next(r for r in items if r["pair"] == "correct-openings" and r["side"] == "b").update(
            correct=0, status="wrong")
        totals, pairs, links = summarize(items[::-1])
        self.assertEqual((totals[0]["both"], totals[0]["correct"]), (7, 15))
        self.assertEqual((links[0]["facts"], links[0]["decisions"], links[0]["all_four"]), (1, 0, 0))
        with self.assertRaises(ValueError):
            summarize(items[:-1])
        with self.assertRaises(ValueError):
            summarize(items + [items[0]])

    def test_contrasts_preserve_paired_gains_and_losses_by_seed(self):
        rows = [dict(model="base", seed=seed, pair="p", policy=f"base/total-{n}",
                     both=int((seed, n) in (("7", 64), ("42", 160))), complete=1)
                for seed in ("7", "42", "101") for n in (64, 160)]
        result, = contrasts(rows)
        self.assertEqual((result["gained"], result["lost"], result["by_seed"]), (1, 1, "-1 1 0"))
        with self.assertRaises(ValueError):
            list(contrasts(rows[:-1]))
