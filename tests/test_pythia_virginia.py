"""Check the training joins and literal retrieval without loading model weights."""

import csv
import json
from pathlib import Path
import sys
import unittest

MODELS = Path(__file__).resolve().parents[1] / "llm" / "models"
sys.path.insert(0, str(MODELS))
from rag.pythia.retrieve import BIN, retrieve


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class VirginiaTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (BIN / "virginia-training.tsv").open(encoding="utf-8", newline="") as f:
            cls.index = list(csv.DictReader(f, delimiter="\t"))
        cls.pairs = rows(MODELS / "college-prior-seed-preference-pairs.jsonl")

    def test_training_join(self):
        for field in ("case_id", "prompt"):
            self.assertEqual(len({r[field] for r in self.index}), len(self.index))
        required = set()
        for row in self.index:
            with self.subTest(case=row["case_id"]):
                self.assertTrue(all(row.values()))
                self.assertIn(row["task"], {"fact", "scope", "synthesis", "transfer"})
                matches = [p for p in self.pairs if p["prompt"] == row["prompt"]]
                self.assertEqual(len(matches), 1)
                pair = matches[0]
                self.assertEqual(set(pair), {"prompt", "chosen", "rejected"})
                self.assertTrue(all(value.strip() for value in pair.values()))
                self.assertNotEqual(pair["chosen"], pair["rejected"])
                required.update(row["evidence_ids"].split(","))
        evidence = rows(BIN / "evidence.jsonl")
        ids = {r["id"] for r in evidence}
        self.assertEqual(len(ids), len(evidence))
        self.assertEqual(required, {key for key in ids if key.startswith("va-")})
        for route in rows(BIN / "routes.jsonl"):
            self.assertFalse(set(route["retrieve"]) - ids)
        for record in evidence:
            if record["id"] in required:
                self.assertTrue(record["source_url"].startswith("https://"))
                for key in ("claim", "scope", "source_title", "source_locator"):
                    self.assertTrue(record[key].strip())

    def test_retrieval_from_question_alone(self):
        for row in self.index:
            with self.subTest(case=row["case_id"]):
                found = [r["id"] for r in retrieve(row["prompt"])]
                self.assertEqual(len(found), len(set(found)))
                self.assertFalse(set(row["evidence_ids"].split(",")) - set(found))
                self.assertTrue(all(key.startswith("va-") for key in found))

    def test_cue_boundaries(self):
        self.assertEqual(retrieve("Smith is a blacksmith."), [])
        self.assertIn("mit-employment-promise", {r["id"] for r in retrieve("MIT?")})
        self.assertIn("va-inventory", {r["id"] for r in retrieve("Washington’s 1799 list")})

    def test_payment_changes_answer(self):
        prompts = {r["case_id"]: r["prompt"] for r in self.index}
        debt, covered = prompts["wait-debt"], prompts["wait-covered"]
        self.assertEqual(debt.replace("$500", "$0"), covered)
        answers = {p["prompt"]: p for p in self.pairs}
        self.assertEqual(answers[debt]["chosen"], answers[covered]["rejected"])
        self.assertEqual(answers[covered]["chosen"], answers[debt]["rejected"])
        self.assertIn("$3,000 short", answers[debt]["chosen"])
        self.assertTrue(answers[covered]["chosen"].startswith("Yes"))
