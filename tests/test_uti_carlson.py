"""Check interview selection and training input without downloading the video."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CASE = Path(__file__).resolve().parents[1] / "cases/blackball-bias/BB-PYTHIA-01/uti-carlson"
spec = importlib.util.spec_from_file_location("uti_carlson", CASE / "prepare.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class CarlsonTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.captions = Path(folder.name) / "captions.txt"
        self.output = Path(folder.name) / "train.jsonl"

    def test_one_cut_for_one_account(self):
        row = study.source()
        self.assertEqual(row["source_id"], "bundysgarage-carlson-uti-2018")
        self.assertEqual((row["video_id"], row["language"]), ("albtllR5BBM", "en"))
        self.assertEqual(len(bytes.fromhex(row["sha256_utf8"])), 32)

    def test_page_and_plain_cues_are_the_same_single_document(self):
        text = "First cue. SECOND cue."
        cues = " First   cue.\nSECOND\tcue.\n"
        row = dict(study.source(), sha256_utf8=sha256(text.encode()).hexdigest())
        with patch.object(study, "source", return_value=row):
            with patch.object(study, "fetch_captions", return_value=cues) as fetch:
                self.assertEqual(study.training_texts(), [text])
                fetch.assert_called_once_with(row)
            self.captions.write_text(cues, encoding="utf-8")
            self.assertEqual(study.training_texts(self.captions), [text])
            self.captions.write_text("# Title\nDescription\n## Transcript\n" + cues, encoding="utf-8")
            study.prepare(self.output, self.captions)
            with self.assertRaises(FileExistsError):
                study.prepare(self.output, self.captions)
            line, = self.output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(line), {"text": text})

    def test_wrong_or_truncated_text_leaves_no_training_file(self):
        for bad in ("", "first cue", "unrelated description", "## Transcript\npartial"):
            with self.subTest(bad=bad):
                self.captions.write_text(bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "caption mismatch"):
                    study.prepare(self.output, self.captions)
                self.assertFalse(self.output.exists())
