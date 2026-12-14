"""Check the Stevenson curriculum, preference swaps and question-only retrieval."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

CASE = Path(__file__).resolve().parents[1] / "cases/blackball-bias/BB-PYTHIA-01/stevenson"
sys.path.insert(0, str(CASE))
import prepare as study


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class StevensonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(study.lessons())
        cls.discussion = study.read(CASE / "discussion.tsv")
        cls.pairs = defaultdict(list)
        for row in cls.rows:
            cls.pairs[row["pair"]].append(row)

    def test_preference_swaps_match_the_history_runner(self):
        # History_matrix uses the other example's answer as each foil.
        # Confirm this is exactly the shared DPO corpus, including explanations.
        seeds = records(study.MODELS / "college-prior-seed-preference-pairs.jsonl")
        self.assertEqual(len(self.pairs), 12)
        self.assertEqual(len({r["id"] for r in self.rows}), 24)
        self.assertEqual(sorted(self.pairs), sorted(q["pair"] for q in self.discussion))
        seen = set()
        for pair in self.pairs.values():
            self.assertEqual(len(pair), 2)
            for r, other in (pair, pair[::-1]):
                for col in ("q1", "q2", "why"):
                    field = "explanation" if col == "why" else "answer"
                    expected = dict(prompt=r[col], chosen=r[field], rejected=other[field])
                    self.assertNotEqual(expected["chosen"], expected["rejected"])
                    self.assertEqual([p for p in seeds if p["prompt"] == r[col]], [expected])
                    seen.add(r[col].casefold())
        self.assertEqual(len(seen), 72)
        new = [r["test"] for r in self.rows] + [q["question"] for q in self.discussion]
        self.assertEqual(len(set(map(str.casefold, new))), 36)
        self.assertFalse(set(map(str.casefold, new)) & {p["prompt"].casefold() for p in seeds})

    def test_calendar_reversal(self):
        a, b = self.pairs["deadline"]
        self.assertEqual(a["q1"].replace("May", "July"), b["q1"])
        self.assertEqual(a["test"].replace("February", "April"), b["test"])
        self.assertEqual((a["answer"], b["answer"]), ("No", "Yes"))
        for key in ("q1", "test"):
            self.assertEqual(study.retrieve(a[key]), study.retrieve(b[key]))

    def test_references_and_coverage(self):
        rag = study.MODELS / "rag/pythia"
        evidence = records(rag / "evidence.jsonl")
        by_id = {r["id"]: r for r in evidence}
        self.assertEqual(len(by_id), len(evidence))
        for route in records(rag / "routes.jsonl"):
            self.assertFalse(set(route["retrieve"]) - set(by_id))
        expected = set()
        for r in self.rows + self.discussion:
            needed = set(r["evidence_ids"].split(","))
            expected.update(needed)
            for key in (("question",) if "question" in r else ("q1", "q2", "why", "test")):
                with self.subTest(pair=r["pair"], question=r[key]):
                    found = [e["id"] for e in study.retrieve(r[key])]
                    self.assertEqual(len(found), len(set(found)))
                    self.assertLessEqual(needed, set(found))
        self.assertEqual(expected, {i for i in by_id if i.startswith("lse-")})
        for key in expected:
            row = by_id[key]
            self.assertTrue(row["source_url"].startswith("https://"))
            self.assertTrue(all(row[k] for k in ("source_title", "source_locator", "scope", "claim")))

    def test_cues(self):
        for question, expected in [
            ("Which Steven was the son of a mailman who traded in London?", "lse-family"),
            ("What can rich parents do to get their children into investment banking?", "lse-networks"),
            ("Generals’ children and algebra?", "lse-elite"),
            ("London School of Economics", "lse-campus"),
        ]:
            self.assertIn(expected, {r["id"] for r in study.retrieve(question)})
        for question in ("Solve these simultaneous equations.", "When are final results out?",
                         "Does Citibank have a branch nearby?", "Elsewhere in Chelsea"):
            self.assertFalse(study.retrieve(question))

    def test_evidence_changes_only_the_probe_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain, grounded = Path(tmp) / "plain", Path(tmp) / "rag"
            study.prepare(plain)
            study.prepare(grounded, with_evidence=True)
            for name, key in (("lessons.tsv", "test"), ("discussion.tsv", "question")):
                for a, b in zip(study.read(plain / name), study.read(grounded / name), strict=True):
                    q, rendered = a.pop(key), b.pop(key)
                    self.assertEqual(a, b)
                    self.assertTrue(rendered.endswith(q))
                    self.assertNotEqual(q, rendered)
                    self.assertNotIn("rejected", rendered)
                    self.assertNotIn("lse-", rendered)
                    if "criteria" in a:
                        self.assertNotIn(a["criteria"], rendered)


if __name__ == "__main__":
    unittest.main()
