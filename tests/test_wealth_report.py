from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from wealth_report import ROOT, first_line, read, scores, stats, verified


class ReportTests(unittest.TestCase):
    def test_line(self):
        for text, eos, result in [
            ("80%\nQuestion", "0", "80"), ("\n\n+48.0 points.", "1", "48"),
            (" unknown\n...", "0", "unknown"), (" -6", "0", None),
            ("\nAnswer: 30\n", "1", None), (" 10 or 20\n", "1", None),
            ("8.7%\n", "1", None), (" 53% of 80\n", "1", None),
        ]:
            self.assertEqual(first_line(dict(reply=text, eos=eos)), result)

    def test_constant_answer(self):
        rows = [dict(reply=" 8", eos="1", task="effect", scenario="1", wording=str(w),
                     answer=answer, foil=foil, exact=correct, ranked=correct)
                for w in (0, 2) for answer, foil, correct in [("0", "8", "0"), ("8", "0", "1")]]
        self.assertEqual(list(stats(rows)), [4, 4, 1, 4, 2, 1, 4, 2, 0, 0, 2, 0, 0, 2, 0, 0])

    def test_worked_supplement(self):
        rows = read(ROOT / "worked-pairs.tsv")
        self.assertEqual(len({r["prompt"] for r in rows}), 14)
        self.assertTrue(all(r["chosen"] != r["rejected"] for r in rows))
        self.assertEqual(len({r["family"] for r in rows}), 7)
        self.assertFalse({r["prompt"] for r in rows} & {r["prompt"] for r in read(ROOT/"problems.tsv")})

    def test_saved_results(self):
        runs = {p.name: verified(p) for p in sorted((ROOT/"runs").iterdir()) if p.is_dir()}
        self.assertTrue(runs)
        self.assertEqual([list(map(str, row)) for row in scores(runs)],
                         [list(row.values()) for row in read(ROOT/"scores.tsv")])

    def test_followup(self):
        from wealth_abstain import probes
        from hashlib import sha256
        meta = {r["field"]: r["value"] for r in read(ROOT/"abstain/run.tsv")}
        trained = {r["field"]: r["value"] for r in read(ROOT/"runs/pythia-14m-varied/run.tsv")}
        self.assertEqual(meta["parameters_sha256"], trained["parameters_sha256"])
        path = ROOT/"abstain/answers.tsv"
        self.assertEqual(meta["answers_sha256"], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(len(set(i.prompt for i in probes())), 16)
        for item, reply in zip(probes(), read(path), strict=True):
            self.assertEqual((item.task, item.answer), (reply["task"], reply["answer"]))
            self.assertEqual(item.answer, "unknown" if item.side == 0 else "12")
