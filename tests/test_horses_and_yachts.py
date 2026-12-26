"""Check the college satire training data and its hiring-rule control."""
import csv
import json
from pathlib import Path
import sys
import unittest

MODELS = Path(__file__).resolve().parents[1] / "llm" / "models"
sys.path.insert(0, str(MODELS))
from rag.pythia.retrieve import BIN, retrieve


class CollegeSatireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (BIN / "horses-and-yachts.tsv").open(encoding="utf-8", newline="") as stream:
            cls.index = list(csv.DictReader(stream, delimiter="\t"))
        cls.questions = {row["case_id"]: row["prompt"] for row in cls.index}
        with (MODELS / "college-prior-seed-preference-pairs.jsonl").open(encoding="utf-8") as stream:
            cls.pairs = [row for row in map(json.loads, stream)
                         if row["prompt"] in cls.questions.values()]

    def test_training_rows_and_question_only_retrieval(self):
        self.assertEqual(len(self.index), 8)
        self.assertEqual(len(set(self.questions.values())), len(self.index))
        self.assertCountEqual([p["prompt"] for p in self.pairs], self.questions.values())
        for pair in self.pairs:
            self.assertEqual(set(pair), {"prompt", "chosen", "rejected"})
            self.assertTrue(all(value.strip() for value in pair.values()))
            self.assertNotEqual(pair["chosen"], pair["rejected"])
        for row in self.index:
            with self.subTest(case=row["case_id"]):
                self.assertTrue(all(row.values()))
                self.assertEqual([e["id"] for e in retrieve(row["prompt"])],
                                 row["evidence_ids"].split(","))

    def test_joke_and_college_pitch(self):
        for key in ("horse", "wealth", "more"):
            self.assertEqual([r["id"] for r in retrieve(self.questions[key])],
                             ["horses-college-joke"])
        for prompt in ("My horse needs a shoe.", "How do I dock a yacht?",
                       "Which college offers an accounting degree?"):
            self.assertFalse(any(e["id"].startswith("horses-") for e in retrieve(prompt)))

    def test_change_only_the_posted_minimum(self):
        low, high = self.questions["bachelor"], self.questions["master"]
        self.assertEqual(low.replace("at least a bachelor's", "at least a master's"), high)
        self.assertEqual(retrieve(low), retrieve(high))
        pairs = {p["prompt"]: p for p in self.pairs}
        self.assertTrue(pairs[low]["chosen"].startswith("Yes."))
        self.assertTrue(pairs[high]["chosen"].startswith("No."))
        for prompt, other in ((low, high), (high, low)):
            self.assertEqual(pairs[prompt]["chosen"], pairs[other]["rejected"])
