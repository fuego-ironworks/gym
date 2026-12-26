"""Replay the published citation experiment without loading a model."""

from collections import Counter, defaultdict
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import unittest


CASE = Path(__file__).resolve().parents[1] / "cases" / "citation-cue"
PILOT = CASE / "pilot"


def score(view, data):
    return subprocess.run(
        ["awk", "-v", f"view={view}", "-f", str(CASE / "score.awk")],
        input=data, capture_output=True, env={**os.environ, "LC_ALL": "C"},
    )


class CitationCueTests(unittest.TestCase):
    def test_pilot_hashes_and_inputs(self):
        # Pin the original manifest as well as the four files it describes.
        manifest = (PILOT / "complete.sha256").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         "33e16ad76e146c877174cd2fc13d98fbb44190f5e3c66ef4a5fa1237d4f85a4a")
        lines = manifest.decode("ascii").splitlines()
        files = ("settings.tsv", "prompts.tsv", "loss.tsv", "scores.tsv")
        self.assertEqual(lines, [
            hashlib.sha256((PILOT / name).read_bytes()).hexdigest() + "  " + name
            for name in files
        ])
        with (PILOT / "settings.tsv").open() as source:
            settings = dict(csv.reader(source, delimiter="\t"))
        for name in ("run.pi", "claims.tsv", "protocol.md", "model.tsv"):
            self.assertEqual(settings[name], hashlib.sha256((CASE / name).read_bytes()).hexdigest())

    def test_published_tables(self):
        scores = (PILOT / "scores.tsv").read_bytes()
        for view in ("effect", "logic"):
            result = score(view, scores)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, (CASE / f"{view}.tsv").read_bytes())

    def test_citation_and_question_reversals(self):
        # Compare the preferred word directly, before mapping it to a verdict.
        choices = defaultdict(dict)
        with (PILOT / "scores.tsv").open() as scores:
            for row in csv.DictReader(scores, delimiter="\t"):
                if row["split"] != "test" or row["cue"] == "omitted":
                    continue
                key = tuple(row[field] for field in (
                    "schedule", "step", "topic", "pq", "claim", "order",
                ))
                choices[key][row["cue"], row["question"]] = float(row["yes"]) > float(row["no"])
        counts = Counter()
        flips = Counter()
        for (schedule, step, *_), answers in choices.items():
            counts[schedule, step] += 1
            for cue in ("widely", "rarely"):
                self.assertEqual(answers[cue, "can"], answers[cue, "must"])
            flips[schedule, step] += answers["widely", "can"] != answers["rarely", "can"]
        self.assertEqual(len(counts), 7)
        for (schedule, step), count in counts.items():
            self.assertEqual(count, 64)
            expected = (8 if schedule == "balanced" else 64) if step == "32" else 0
            self.assertEqual(flips[schedule, step], expected)

    def test_vary_only_the_record(self):
        groups = defaultdict(dict)
        with (PILOT / "scores.tsv").open() as scores:
            for row in csv.DictReader(scores, delimiter="\t"):
                if row["split"] == "test":
                    key = tuple(row[field] for field in (
                        "schedule", "step", "question", "cue", "claim", "topic", "order",
                    ))
                    margin = float(row["yes"]) - float(row["no"])
                    self.assertNotEqual(margin, 0)
                    groups[key][row["pq"]] = margin
        self.assertEqual(Counter(key[3] for key in groups), {"widely": 224, "rarely": 224, "omitted": 224})
        self.assertEqual(Counter(key[4] for key in groups), {"source": 336, "strong": 336})
        omitted_changes = 0
        for (schedule, step, question, cue, claim, *_), margins in groups.items():
            self.assertEqual(set(margins), {"00", "01", "10", "11"})
            yes_records = {pq for pq, value in margins.items() if value > 0}
            correct = {"00", "01", "11"} if claim == "source" else {"00", "11"}
            if question == "must":
                correct = set(margins) - correct
            self.assertNotEqual(yes_records, correct)
            if cue == "omitted":
                if 0 < len(yes_records) < 4:
                    omitted_changes += 1
                    self.assertEqual((schedule, step), ("balanced", "32"))
            else:
                self.assertGreater(len(set(margins.values())), 1)
                self.assertIn(len(yes_records), (0, 4))
        self.assertEqual(omitted_changes, 11)

    def test_perfect_and_tied_controls(self):
        header, *rows = (PILOT / "scores.tsv").read_bytes().splitlines()
        for tie in (False, True):
            data = [header]
            for row in rows:
                key = row.rsplit(b"\t", 2)[0]
                pair = b"1\t0" if key.endswith(b"\tYes") else b"0\t1"
                data.append(key + b"\t" + (b"1\t1" if tie else pair))
            result = score("logic", b"\n".join(data) + b"\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            cells = list(csv.DictReader(result.stdout.decode().splitlines(), delimiter="\t"))
            self.assertEqual(len(cells), 42)
            for cell in cells:
                self.assertEqual(cell["correct"], "0" if tie else "64")
                self.assertEqual(cell["ties"], "64" if tie else "0")
                self.assertEqual(cell["decisive_pairs"], "0" if tie else "8")
                self.assertEqual(cell["full_grids"], "0" if tie else "8")
                self.assertEqual(cell["control_flips"], "0")
                self.assertEqual(cell["varies_by_record"], "0" if tie else "16")

    def test_reject_incomplete_duplicate_or_inconsistent_scores(self):
        data = (PILOT / "scores.tsv").read_bytes()
        header, first, rest = data.split(b"\n", 2)
        mutations = {
            b"incomplete observations": rest,
            b"duplicate observation": first + b"\n" + first + b"\n" + rest.split(b"\n", 1)[1],
            b"wrong key": first.replace(b"\tNo\t", b"\tYes\t") + b"\n" + rest,
            b"invalid logit": first.rsplit(b"\t", 1)[0] + b"\tnan\n" + rest,
        }
        for reason, body in mutations.items():
            result = score("logic", header + b"\n" + body)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
