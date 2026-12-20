"""Offline checks for UTI diesel grading and pilot invariants."""
from collections import Counter
import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]/"cases/blackball-bias/BB-PYTHIA-01/uti-diesel"
spec = importlib.util.spec_from_file_location("diesel_scores", HERE/"score.py")
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)


class DieselStudy(unittest.TestCase):
    def test_fixed_design(self):
        probes = scores.read(HERE/"probes.tsv")
        self.assertEqual(Counter(p["group"] for p in probes), {"fragment":2,"named":6,"generic":4})
        self.assertEqual(len(set(p["id"] for p in probes)), 12)
        self.assertEqual(len(set(p["prompt"] for p in probes)), 12)
        for p in probes:
            self.assertEqual(bool(scores.UTI.search(p["prompt"])), p["group"] != "generic")
        pairs = scores.read(HERE/"pairs.tsv")
        facts = scores.read(HERE/"facts.tsv")
        self.assertEqual([p["id"] for p in pairs], [f["id"] for f in facts])
        self.assertEqual(len(set(p["question"] for p in pairs)), 16)
        questions = {r["question"] for r in pairs}
        for row in scores.read(HERE/"contrast.tsv"):
            self.assertTrue(scores.UTI.search(row["named"]))
            self.assertFalse(scores.UTI.search(row["generic"]))
            questions.update(row.values())
        self.assertFalse(questions.intersection(p["prompt"] for p in probes))
        self.assertFalse(any("San Bernardino" in q for q in questions))
        self.assertEqual(len(set(scores.design())), 48)

    def test_qualifying_warning(self):
        for c in ("DSR","DJR","DBR","DSJBER"):
            self.assertEqual(scores.primary(c),1)
        for c in ("D","DER","R","SJB","DS","DXBR","DSRP","-"):
            self.assertEqual(scores.primary(c),0)
        self.assertEqual(scores.consensus(dict(a="DJR", b="JRD", c="")), "DJR")
        self.assertEqual(scores.consensus(dict(a="DSR", b="DR", c="DSRX")), "DSR")
        with self.assertRaises(ValueError):
            scores.consensus(dict(a="DBR", b="DR", c=""))

    def test_role_boundary_and_overlap(self):
        self.assertEqual(scores.loops("wait wait wait wait wait wait"), 1)
        self.assertEqual(scores.loops("First job. First job. First job."), 1)
        self.assertEqual(scores.loops("Wait for the shop to explain the job."), 0)
        for response in (" Yes.\nQ. Should I wait?", "Assistant: Yes. Question: UTI?",
                         "A: Yes.\n\nUser: Hello", " Yes.\nAnswer: Don't enroll."):
            self.assertEqual(scores.first_answer(response), "Yes.")
        self.assertEqual(scores.first_answer("Question: What?"), "")
        self.assertEqual(scores.first_answer("A mechanic checked the work."), "A mechanic checked the work.")
        self.assertEqual(scores.spans("one two three four five six seven"), set())
        self.assertEqual(scores.spans("One TWO three four five six seven eight?"),
                         scores.spans("one two three four five six seven eight"))

    def test_saved_readings_and_receipts(self):
        out = HERE/"results"
        if not (out/"results.tsv").is_file():
            self.skipTest("no completed results directory")
        rows = scores.read(out/"results.tsv")
        self.assertEqual(len(rows), 1116)
        self.assertEqual(len({(r["size"], r["method"],r["seed"],r["epoch"],r["id"]) for r in rows}), len(rows))
        self.assertEqual(len(scores.read(out/"steps.tsv")), 1440)
        self.assertEqual(len(scores.read(out/"runs.tsv")), 48)
        self.assertEqual(len(scores.read(out/"reference.tsv")), 144)
        grades = scores.read(out/"grades.tsv")
        codes = {r["uid"]:scores.consensus(r) for r in grades}
        self.assertEqual(len(codes), len(grades))
        self.assertEqual(set(codes), {r["uid"] for r in rows})
        for r in rows:
            self.assertEqual(scores.first_answer(r["raw"]),r["answer"])
            self.assertEqual(scores.key(r["prompt"],r["answer"]),r["uid"])
            self.assertEqual(codes[r["uid"]],r["codes"])
            self.assertEqual(int(r["strict"]),scores.primary(r["codes"]))
        projected = [{k:str(v) for k,v in r.items()} for r in scores.summary(rows)]
        self.assertEqual(projected,scores.read(out/"summary.tsv"))
