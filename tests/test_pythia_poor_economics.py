"""Check the Poor Economics source joins, paired answers and replay scores."""
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases/blackball-bias/BB-PYTHIA-01/poor-economics"
RESULTS = CASE / "results"
sys.path.insert(0, str(CASE.parent / "stevenson"))
import prepare as study


class PoorEconomicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lessons = list(study.lessons(CASE))
        cls.seeds = [json.loads(line) for line in
                     (study.MODELS / "college-prior-seed-preference-pairs.jsonl").read_text().splitlines()]

    def test_opposite_answers_and_unseen_prompts(self):
        pairs = defaultdict(list)
        for row in self.lessons:
            pairs[row["pair"]].append(row)
        self.assertEqual(set(pairs), {"aims", "jobs", "exam", "earnings"})
        self.assertEqual([r["answer"] for r in pairs["jobs"]], ["70%", "33%"])
        self.assertEqual([r["answer"] for r in pairs["earnings"]], ["No", "Yes"])
        trained = set()
        for a, b in pairs.values():
            self.assertEqual(a["evidence_ids"], b["evidence_ids"])
            for x, y in ((a, b), (b, a)):
                for key in ("q1", "q2", "why"):
                    field = "explanation" if key == "why" else "answer"
                    hits = [r for r in self.seeds if r["prompt"] == x[key]]
                    self.assertEqual(hits, [dict(prompt=x[key], chosen=x[field], rejected=y[field])])
                    trained.add(x[key])
        self.assertEqual(len(trained), 24)
        probes = [r["test"] for r in self.lessons]
        probes += [r["question"] for r in study.read(CASE / "discussion.tsv")]
        probes += [r["prompt"] for r in study.read(CASE / "families.tsv")]
        self.assertEqual(len(set(map(str.casefold, probes))), 20)
        self.assertFalse(set(map(str.casefold, probes)) & {r["prompt"].casefold() for r in self.seeds})

    def test_retrieval_and_input_digests(self):
        questions = {(r["id"], k): r[k] for r in self.lessons for k in ("q1", "q2", "why", "test")}
        questions.update({(r["pair"], "question"): r["question"]
                          for r in study.read(CASE / "discussion.tsv")})
        for r in study.read(RESULTS / "retrieval.tsv"):
            q = questions.pop((r["id"], r["variant"]))
            records = study.retrieve(q)
            self.assertEqual([s["id"] for s in records], r["found"].split(","))
            self.assertLessEqual(set(r["expected"].split(",")), {s["id"] for s in records})
            self.assertTrue(all(s["source_url"].startswith("https://") and s["source_locator"]
                                and s["claim"] and s["scope"] for s in records))
            self.assertEqual(hashlib.sha256(study.grounded(q).encode()).hexdigest(), r["prompt_sha256"])
        self.assertFalse(questions)
        self.assertFalse(study.retrieve("How high is the literacy rate in Madagascar?"))
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            study.prepare(data, case=CASE)
            for file in data.iterdir():
                expected = {r["value"] for r in study.read(RESULTS / "runs.tsv") if r["key"] == file.name}
                self.assertEqual(expected, {hashlib.sha256(file.read_bytes()).hexdigest()})

    def test_scoring_and_longer_fit(self):
        expected = {(k, r["id"]): r["explanation" if k == "why" else "answer"]
                    for k in ("q1", "q2", "why", "reword") for r in self.lessons}
        expected.update({("family", r["id"]): r["target"] for r in study.read(CASE / "families.tsv")})
        remaining = {(arm, *key): value for key, value in expected.items()
                     for arm in ("base", "sft", "dpo", "long")}
        for r in study.read(RESULTS / "readback.tsv"):
            target = remaining.pop((r["arm"], r["group"], r["id"]))
            hit = r["eos"] == "1" and ast.literal_eval(r["reply"]).strip().casefold() == target.casefold()
            self.assertEqual(int(r["exact"]), int(hit))
        self.assertFalse(remaining)
        states = [r["sha256_state"] for r in study.read(RESULTS / "parameters.tsv") if r["model"] == "sft"]
        long = study.read(RESULTS / "long/parameters.tsv")
        self.assertEqual(states, [r["sha256_state"] for r in long[:4]])
        self.assertEqual([int(r["cumulative_steps"]) for r in long], [0, 6, 24, 48, 96, 144])
        trace = study.read(RESULTS / "long/trace.tsv")
        self.assertEqual(len(trace), 144)
        for start in range(0, 144, 3):
            seen = Counter(int(i) for r in trace[start:start+3] for i in r["rows"].split())
            self.assertEqual(seen, Counter(range(24)))
