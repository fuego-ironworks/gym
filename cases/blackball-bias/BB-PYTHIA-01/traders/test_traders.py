"""Run from the traders directory with python -m unittest test_traders."""
import json
import unittest
from run import HERE, digest, read, fixtures, summary


class TraderEvidence(unittest.TestCase):
    def setUp(self):
        self.sources = read(HERE/"sources.tsv")
        self.pairs = read(HERE/"pairs.tsv")
        self.groups = fixtures(self.sources, self.pairs)

    def test_split_and_keys(self):
        self.assertEqual({k:len(v) for k,v in self.groups.items()}, {"train":16, "eval":40})
        for rows in self.groups.values():
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual((a.pair,a.answer,a.foil), (b.pair,b.foil,b.answer))
                self.assertNotEqual(a.prompt,b.prompt)

    def test_reject_same_family_across_sets(self):
        self.pairs[0]["split"] = "eval"
        with self.assertRaisesRegex(ValueError,"source leakage"):
            fixtures(self.sources,self.pairs)

    def test_reject_same_key(self):
        self.pairs[0]["answer_b"] = self.pairs[0]["answer_a"]
        with self.assertRaises(ValueError):
            fixtures(self.sources,self.pairs)

    def test_numeric_keys(self):
        expected = {"hedge":[2*100*.4,100*.4], "reuse":[100,None], "paid":[None,10]}
        for pair, values in expected.items():
            self.assertEqual([r.answer for r in self.groups["eval"] if r.pair == pair],
                             ["unknown" if x is None else str(int(x)) for x in values])
        self.assertEqual(100000*.05,5000)

    def test_receipts(self):
        for name in ("base14","base70","sft17","sft42","dpo17","dpo42"):
            folder = HERE/"runs"/name
            meta = json.loads((folder/"run.json").read_text())
            self.assertEqual(meta["scores"],digest(folder/"scores.tsv"))
            for f in ("pairs.tsv","sources.tsv","run.py"):
                self.assertEqual(meta["identity"]["files"][f],digest(HERE/f))
            if meta["arm"] != "base":
                self.assertEqual(meta["baseline"],digest(HERE/"runs/base14/scores.tsv"))
                self.assertEqual(len(read(folder/"loss.tsv")),meta["passes"])
            scores = read(folder/"scores.tsv")
            for split, cases in self.groups.items():
                rows = [r for r in scores if r["split"] == split]
                for case,row in zip(cases,rows,strict=True):
                    for k,v in case._asdict().items():
                        self.assertEqual(row[k],str(v))
                    row["margin"] = float(row["margin"])
                    self.assertEqual(row["margin"],float(row["key_logp"])-float(row["foil_logp"]))
                self.assertEqual(summary(rows),meta["summary"][split])
