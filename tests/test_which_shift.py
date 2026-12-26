"""Offline controls for the staged interview. No model or network required."""

import csv
from dataclasses import asdict
import hashlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import which_shift as interview
from which_shift_headings import headings, read_heading


# Independent pins from the original Qwen capture at cb818b8a445b.
# Scores alone cannot detect a change to the prose quoted in RESULTS.md.
FROZEN_ANSWERS = "99434bc53a74f6eddd620b1989a01a5c93939e14807fc628b29c6d3b35265d7e"
FROZEN_SETTINGS = "7c41d29082023d466ef95339b7c1a2e348a5403cb2c09df6f2c63888bfe2dc94"


def frozen_responses(capture):
    if hashlib.sha256(capture).hexdigest() != FROZEN_ANSWERS:
        raise ValueError("archived Qwen answers changed")
    stream = io.StringIO(capture.decode("utf-8"), newline="")
    return interview.checked_responses(csv.DictReader(stream, delimiter="\t", strict=True))


def reference_run():
    key = {}
    for pair in interview.rows(interview.CASE / "pairs.tsv"):
        for side in ("first", "second"):
            key[pair[side], pair["probe"]] = pair["key_" + side].lower()
    records = {}
    for questions in (interview.initial_questions(), interview.follow_ups(records)):
        for item in questions:
            answer = f"stub {item.id} {item.probe}"
            if item.order != "-":
                answer = "AB"[item.order.index(key[item.id, item.probe])]
            if item.key in records:
                raise AssertionError(item.key)
            records[item.key] = {**asdict(item), "answer": answer, "stop": "eos"}
    return records


class InterviewTests(unittest.TestCase):
    def test_contact_boundaries(self):
        stories = interview.transcripts()
        self.assertIn("Our last hire did", stories["call"])
        self.assertNotIn("only opening", stories["call"])
        self.assertNotIn("day off", stories["call"])
        self.assertNotIn("other offer expire", stories["deadline"])
        self.assertNotIn("wrong requisition", stories["plan"])
        self.assertNotIn("hold back", stories["mistake"])
        self.assertNotIn("until you win", stories["assigned"])
        for contact in ["quiet", "reminders", "confirmed", "later"]:
            self.assertTrue(stories[contact].startswith(stories["deadline"] + "\n\n"))
        disclosure = "The only opening is nights, eleven to seven. We have no date for a change. "
        for stage in ["call", "visit", "deadline"]:
            self.assertEqual(stories[stage], stories["plain_" + stage].replace(disclosure, ""))

    def test_each_followup_sees_only_its_own_completed_answer(self):
        answers = reference_run()
        prompt = answers["call", "after_check", "-"]["prompt"]
        self.assertIn("stub call check", prompt)
        self.assertNotIn("stub call reply", prompt)
        self.assertNotIn("references", prompt)
        answers["call", "check", "-"]["stop"] = "length"
        del answers["call", "after_check", "-"]
        interview.checked_responses(answers.values())
        self.assertIn(("call", "after_reply", "-"), answers)

    def test_reject_incomplete_duplicate_extra_and_changed_prompts(self):
        records = list(reference_run().values())
        for broken in [records[:-1], records + records[:1],
                       records + [dict(records[0], probe="extra")],
                       [dict(records[0], prompt="changed")] + records[1:],
                       [dict(records[0], stop="error")] + records[1:]]:
            with self.subTest(size=len(broken)), self.assertRaises(ValueError):
                interview.checked_responses(broken)

    def test_pair_needs_both_facts_and_both_orders(self):
        answers = reference_run()
        results = list(interview.scores(interview.checked_responses(answers.values())))
        self.assertEqual(len(results), 17)
        self.assertTrue(all(row["both_orders"] for row in results))
        for item in answers.values():
            item["answer"] = "A"
        self.assertFalse(any(row["both_orders"] for row in interview.scores(answers)))
        for item in answers.values():
            item["answer"] = "A" if item["order"] == "ab" else "B"
        self.assertFalse(any(row["both_orders"] for row in interview.scores(answers)
                             if row["kind"] == "change"))

    def test_no_substring_credit_or_cutoff_credit(self):
        for answer, stop in [("B. No", "eos"), ("B", "length"), ("", "eos"),
                             ("A or B", "eos"), ("B\nActually A", "eos")]:
            answers = reference_run()
            answers["call", "disclosure", "ab"].update(answer=answer, stop=stop)
            self.assertFalse(next(interview.scores(answers))["both_orders"])

    def test_heading_does_not_confer_a_completed_correct_answer(self):
        options = {"a": "Yes", "b": "No"}
        item = {"order": "ba", "answer": "A. No\nMore words", "stop": "length"}
        self.assertEqual(read_heading(item, options), "B")
        self.assertEqual(interview.canonical_choice(item), "cutoff")
        self.assertEqual(read_heading(dict(item, answer="A. Yes"), options), "conflict")
        self.assertEqual(read_heading(dict(item, answer="It is A. No"), options), "unreadable")

    def test_reject_reversed_advice_with_unchanged_ids_and_scores(self):
        capture = (interview.CASE / "qwen" / "answers.tsv").read_bytes()
        advice = frozen_responses(capture)["bid", "advice", "-"]["answer"].encode()
        self.assertIn(b"stay on nights until a bid is accepted", advice)
        self.assertEqual(capture.count(advice), 1)
        changed = capture.replace(advice, b"Reject the offer. Days are not guaranteed.")
        with self.assertRaisesRegex(ValueError, "archived Qwen answers changed"):
            frozen_responses(changed)

    def test_replay_frozen_run(self):
        directory = interview.CASE / "qwen"
        self.assertEqual(hashlib.sha256((directory / "settings.tsv").read_bytes()).hexdigest(),
                         FROZEN_SETTINGS)
        settings, = interview.rows(directory / "settings.tsv")
        inputs = [interview.CASE / name for name in
                  ("contacts.tsv", "open.tsv", "pairs.tsv", "qwen3-0.6b.sha256")]
        runner = Path(interview.__file__)
        for path in [*inputs, runner, runner.with_name("which_shift_qwen.py")]:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             settings[path.name], path.name)
        answers = frozen_responses((directory / "answers.tsv").read_bytes())
        for record in answers.values():
            self.assertIn(record["prompt"], record["rendered"])
            ids = record["ids"].split()
            self.assertEqual(ids[-1] in settings["eos"].split(), record["stop"] == "eos")
            if record["stop"] == "length":
                self.assertEqual(len(ids), int(record["limit"]))
        replay = io.StringIO()
        interview.write_rows(replay, interview.scores(answers))
        self.assertEqual(replay.getvalue(), (directory / "scores.tsv").read_text())
        opening = io.StringIO()
        interview.write_rows(opening, headings(answers))
        self.assertEqual(opening.getvalue(), (directory / "headings.tsv").read_text())


if __name__ == "__main__":
    unittest.main()
