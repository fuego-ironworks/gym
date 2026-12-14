"""Verify the small, public CPU pilot with no neural runtime or network."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
from reasoning_readings import check_readings, extract, summarize, transitions
from reasoning_report import load, read, report
from run_reasoning import MANIFEST, write

ROOT = MANIFEST.parents[1] / "reasoning"
RUNS = ROOT / "runs"


class RecordedPilot(unittest.TestCase):
    def test_offline_replay(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "output"
            report(sorted(RUNS.iterdir()), out)
            for expected in sorted((ROOT / "scores").glob("*.tsv")):
                self.assertEqual((out / expected.name).read_bytes(), expected.read_bytes())
            self.assertEqual(len(read(out / "batches.tsv")), 21)
            self.assertEqual(len(read(out / "preferences.tsv")), 48)
            for r in read(out / "summary.tsv"):
                if r["metric"] == "all":
                    self.assertEqual((r["n"], r["pairs"]), ("48", "24"))
                self.assertEqual(int(r["n"]), sum(int(r[k]) for k in
                    ("complete", "cut_answer", "no_answer", "invalid_final")))
                self.assertEqual(int(r["complete"]), sum(int(r[k]) for k in
                    ("correct", "format", "wrong")))

    def test_corrupted_or_absent_receipts(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "copy"
            shutil.copytree(RUNS / "pythia-14m", copy)
            file = copy / "7-base.tsv"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "changed replies"):
                load(copy)
            costs = copy / "costs.tsv"
            costs.write_bytes(costs.read_bytes().splitlines(keepends=True)[0])
            with self.assertRaisesRegex(ValueError, "batch"):
                load(copy)

    def test_masked_readings_cover_completions_only(self):
        sample, deck = extract(RUNS / "qwen3-0.6b")
        self.assertTrue(all(set(card) == {"item", "question", "reply"} for card in deck))
        labels = read(ROOT / "readings.tsv")
        with self.assertRaises(ValueError):
            check_readings(sample, deck, labels[1:])
        results = check_readings(sample, deck, labels)
        self.assertFalse(any(r["hit"] and not r["key"] for r in results))
        self.assertTrue(all(not r["hit"] or r["first"] == r["second"] for r in results))
        self.assertTrue(all(r["pairs"] == 3 and r["n"] == 6 for r in summarize(results)))
        with TemporaryDirectory() as tmp:
            for name, rows in (("paired", summarize(results)), ("transitions", transitions(results))):
                expected = ROOT / "prose" / (name + ".tsv")
                path = Path(tmp) / expected.name
                write(path, list(rows))
                self.assertEqual(path.read_bytes(), expected.read_bytes())
