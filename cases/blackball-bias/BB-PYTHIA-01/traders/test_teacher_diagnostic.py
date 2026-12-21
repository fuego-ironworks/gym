"""Check the teacher replay without downloading or fitting a model."""
from collections import Counter
import math
import unittest

from teacher.diagnose import (BASE, CUES, FIX, FIXED, HERE, TRACED, compare_scores,
                              design, digest, read)

OUT = HERE / "diagnostic"


class TeacherDiagnostic(unittest.TestCase):
    def setUp(self):
        self.train = read(HERE / "train.tsv")
        self.probes = read(HERE / "probes.tsv")
        self.prompts, self.targets, self.pairs = design(self.probes, self.train)
        self.scores = read(OUT / "scores.tsv")

    def test_receipt(self):
        meta = {r["name"]: r["value"] for r in read(OUT / "receipt.tsv")}
        for key, path in [("runner", HERE / "diagnose.py"), ("base_manifest", BASE / "run.json"),
                          ("fixed_manifest", FIX / "run.json"), ("replayed_0", BASE / "0.tsv"),
                          ("replayed_8", FIX / "8.tsv")]:
            self.assertEqual(meta[key], digest(path))
        for name in ("scores.tsv", "trajectory.tsv", "contrasts.tsv", "prompts.tsv", "cues.tsv"):
            self.assertEqual(meta[name], digest(OUT / name))
        self.assertNotEqual(meta["parameters_0"], meta["parameters_8"])
        self.assertEqual(meta["matched_pre_update_losses"], "8")

    def test_matched_contexts(self):
        p = self.prompts
        self.assertEqual(p, {r["id"]:r["prompt"] for r in read(OUT / "prompts.tsv")})
        original = {r["prompt"] for r in read(BASE / "0.tsv")}
        self.assertEqual({p[r["id"]+suffix] for r in self.probes for suffix in ("", "_fact")}, original)
        self.assertEqual(p["price_no_cue"] + "\nAnswer:", p["appeal_fact"])
        for key, task in (("appeal_fact", "price"), ("plain_fact", "hours")):
            self.assertEqual(p[key].replace("$500", "$200"), p["alternate_" + task])
        for task in ("fee", "gain"):
            swap = p[task + "_trader"].replace("a fee per student", "TEMP", 1)
            swap = swap.replace("a fixed salary", "a fee per student", 1).replace("TEMP", "a fixed salary")
            self.assertEqual(swap, p[task + "_broker"])
        with self.assertRaisesRegex(ValueError, "offer changed"):
            design([dict(r, scenario="changed") if r["id"] == "plain" else r for r in self.probes],
                   self.train)

    def test_scores_and_trajectory(self):
        def key(r):
            return (int(r["step"]), r["prompt"], r["answer"])
        expected = {(step,p,a) for step in (0,8) for p in self.targets for a in self.targets[p]}
        self.assertCountEqual(map(key, self.scores), expected)
        trace = read(OUT / "trajectory.tsv")
        self.assertCountEqual(map(key, trace), [(step,p,a) for step in range(9) for p in TRACED
                                                for a in self.targets[p] if a in (FIXED,"$500","$200")])
        self.assertTrue(all(r in self.scores for r in trace if r["step"] in ("0", "8")))
        for r in self.scores + trace:
            full, first, rest, eos, text = (float(r[k]) for k in ("logp","first","rest","eos","text"))
            self.assertTrue(all(math.isfinite(n) and n <= 0 for n in (full, first, rest, eos, text)))
            self.assertAlmostEqual(text, first + rest)
            self.assertAlmostEqual(full, text + eos)
            ids = r["tokens"].split()
            self.assertEqual((ids[-1], ids.count("0")), ("0", 1))
            if len(ids) == 2:
                self.assertEqual(rest, 0)

    def test_opposite_signs_required(self):
        rows = read(OUT / "contrasts.tsv")
        calculated = compare_scores(self.scores, self.pairs)
        self.assertEqual([list(r.values()) for r in rows], [list(map(str,r)) for r in calculated])
        for r in rows:
            for step in ("0","8"):
                left, right = (float(r[k+step]) for k in ("left","right"))
                self.assertEqual(float(r["interaction"+step]), left + right)
                self.assertEqual(r["both"+step] == "1", left > 0 and right > 0)
        by_name = {r["test"]:r for r in rows if r["metric"] == "logp"}
        for key in ("fixed_price", "neutral", "literal", "units", "fee", "gain"):
            self.assertEqual(by_name[key]["status"], "baseline_unproven")
        self.assertGreater(float(by_name["fixed_price"]["interaction8"]), 0)
        self.assertEqual(by_name["fixed_price"]["both8"], "0")
        for key in ("amount_on_price", "amount_on_hours"):
            self.assertEqual(by_name[key]["status"], "lost_pair")
        with self.assertRaises(ValueError):
            list(compare_scores(self.scores + self.scores[:1], self.pairs))
        self.scores[0]["logp"] = "nan"
        with self.assertRaises(ValueError):
            list(compare_scores(self.scores, self.pairs))

    def test_price_tracking_and_stopping_are_separate(self):
        trace = {(int(r["step"]), r["prompt"], r["answer"]): r for r in read(OUT / "trajectory.tsv")}
        for metric in ("logp", "text"):
            for lhs, rhs in (("appeal_fact", "alternate_price"), ("plain_fact", "alternate_hours")):
                reversals = []
                for step in range(9):
                    def price_gap(p):
                        amounts = [trace[step, p, a] for a in ("$500", "$200")]
                        self.assertEqual(amounts[0]["first"], amounts[1]["first"])
                        return float(amounts[0][metric]) - float(amounts[1][metric])
                    if price_gap(lhs) > 0 > price_gap(rhs):
                        reversals.append(step)
                self.assertEqual(reversals, [0])
            first_win = next(i for i in range(9)
                             if float(trace[i,"appeal_fact",FIXED][metric]) >
                             float(trace[i,"appeal_fact","$500"][metric]))
            self.assertEqual(first_win, 1 if metric == "logp" else 2)

    def test_cue_and_archived_tokens(self):
        fixed = read(FIX / "8.tsv")
        tokens = fixed[0]["tokens"]
        self.assertEqual(len(fixed), 16)
        self.assertEqual({(r["reply"], r["tokens"], r["eos"]) for r in fixed}, {(" "+FIXED,tokens,"1")})
        cues = read(OUT / "cues.tsv")
        self.assertCountEqual([(r["step"],r["prompt"]) for r in cues], [(s,k) for k in CUES for s in "08"])
        for r in cues:
            if r["step"] == "8":
                self.assertEqual(r["tokens"], "0" if r["prompt"] in ("price_no_cue","unframed") else tokens)
        paired = read(HERE / "runs/pythia-14m-paired/8.tsv")
        literals = {" " + r["answer"] for r in self.train}
        counts = Counter("exact" if r["tokens"] == tokens else
                         "suffix" if r["tokens"].split() == ["733"] + tokens.split()[1:] else
                         "literal" if r["reply"] in literals else "other" for r in paired)
        self.assertEqual(counts, {"exact":7, "suffix":4, "literal":5})
