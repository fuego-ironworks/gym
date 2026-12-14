"""Reference arithmetic and scoring boundaries for the short-answer Qwen probe."""
import csv
from fractions import Fraction
import hashlib
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from wealth_chat import ANSWER_LIMIT, MANIFEST, correct, one_line, questions, split_reply


class WealthChatTest(unittest.TestCase):
    def test_saved_off_batch(self):
        chat = MANIFEST.parents[1] / "wealth-bayes/chat"
        with (chat / "run.tsv").open(encoding="utf-8") as stream:
            meta = dict(csv.reader(stream, delimiter="\t"))
        replies = chat / "replies.tsv"
        self.assertEqual(meta["manifest_sha256"], hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
        self.assertEqual(meta["replies_sha256"], hashlib.sha256(replies.read_bytes()).hexdigest())
        with replies.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        for row, (group, case, prompt, target) in zip(rows, questions(), strict=True):
            self.assertEqual((row["group"], row["case"], row["target"]), (group, case, target))
            self.assertIn(one_line(prompt), row["prompt"])
            self.assertEqual(row["thinking"], "False")
            self.assertLessEqual(int(row["generated_tokens"]), ANSWER_LIMIT)
            self.assertEqual(int(row["correct"]), correct(row["status"], row["final"], target))

    def test_expected_answers(self):
        rows = questions()
        targets = {(group, case): target for group, case, _, target in rows}
        self.assertEqual(len(set(q for _, _, q, _ in rows)), 12)
        self.assertEqual(len(targets), 12)
        self.assertEqual(int(targets["conditional", "wealth-given-degree"]), 100 * Fraction(150, 250))
        self.assertEqual(int(targets["conditional", "degree-given-wealth"]), 100 * Fraction(150, 200))
        self.assertEqual(targets["identification", "observed"], "unknown")
        self.assertEqual(int(targets["identification", "random"]), 100 * Fraction(148-52, 200))
        for case, count in [("one", 1), ("two", 2)]:
            matches = sum(sum(draws) == count for draws in product((0, 1), repeat=4))
            self.assertEqual(Fraction(targets["bootstrap", case]), 100 * Fraction(matches, 16))
        for case, likelihood in [("equal", 10), ("informative", 90)]:
            posterior = Fraction(25*likelihood, 25*likelihood + 75*10)
            self.assertEqual(int(targets["bayes", case]), 100*posterior)
        for case, rich_with, rich_without, poor_with, poor_without in [
            ("first", 144, 16, 4, 36), ("second", 135, 7, 13, 45),
        ]:
            raw = Fraction(rich_with + poor_with - rich_without - poor_without, 200)
            self.assertEqual(int(targets["pooled", case]), 100*raw)
            adjusted = ((Fraction(rich_with, 180) - Fraction(rich_without, 20))
                        + (Fraction(poor_with, 20) - Fraction(poor_without, 180))) / 2
            self.assertEqual(int(targets["adjustment", case]), 100*adjusted)

    def test_strict_answer(self):
        for good in ["+48", "48.0 percentage points.", "  48%\n"]:
            self.assertTrue(correct("eos", good, "48"))
        for bad in ["48 or 0", "0.48", "-48", "148", "unknown", ""]:
            self.assertFalse(correct("eos", bad, "48"))
        self.assertFalse(correct("truncated", "48", "48"))
        self.assertTrue(correct("eos", "Unknown.", "unknown"))
        self.assertFalse(correct("eos", "0", "unknown"))
        self.assertTrue(correct("eos", "37.50%", "37.5"))

    def test_final_only(self):
        self.assertEqual(split_reply([1, 2, 9, 3, 0, 0, 0], {0}, 9, 3),
                         ([1, 2, 9, 3, 0], [3], "eos"))
        self.assertEqual(split_reply([1, 2, 9, 3, 0], {0}, 9, 2),
                         ([1, 2], [], "no-final-answer"))
        self.assertEqual(split_reply([0, 0], {0}, 9, 0), ([0], [], "no-final-answer"))
        self.assertEqual(split_reply([2, 0, 0], {0}, 9, 0), ([2, 0], [2], "eos"))
        answer = [8] * ANSWER_LIMIT
        self.assertEqual(split_reply([9] + answer + [0], {0}, 9, 2),
                         ([9] + answer, answer, "truncated"))

    def test_recorded_replay(self):
        d = MANIFEST.parents[1] / "wealth-bayes/chat/seed-42"
        with (d / "run.tsv").open(encoding="utf8") as f:
            meta = dict(csv.reader(f, delimiter="\t"))
        self.assertEqual(meta["seed"], "42")
        replies = d / "replies.tsv"
        self.assertEqual(meta["replies_sha256"], hashlib.sha256(replies.read_bytes()).hexdigest())
        with replies.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 24)
        for idx, row in enumerate(rows):
            key, case, prompt, expected = questions()[idx % 12]
            self.assertEqual((row["group"], row["case"], row["target"]), (key, case, expected))
            self.assertEqual(row["thinking"], str(idx >= 12))
            self.assertIn(one_line(prompt), row["prompt"])
            self.assertEqual(int(row["correct"]), correct(row["status"], row["final"], expected))
            if row["status"] == "no-final-answer":
                self.assertEqual(row["final"], "")
                self.assertEqual(row["final_tokens"], "0")
