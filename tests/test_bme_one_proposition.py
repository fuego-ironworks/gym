"""Check the proposition pilot's input and score comparison boundaries."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llm" / "models"))

try:
    from run_bme_one_proposition import compare_probes, encode_pair, read_rows
except ModuleNotFoundError as error:
    if error.name not in {"torch", "transformers", "safetensors"}:
        raise
    HAS_RUNTIME = False
else:
    HAS_RUNTIME = True


class StubTokenizer:
    """Distinguish a leading blank from a merge across the boundary."""

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("implicit tokens would shift the scoring boundary")
        return {
            "Prompt": [1],
            " answer": [2],
            "Prompt answer": [1, 2],
            "answer": [3],
            "Promptanswer": [4],
        }[text]


@unittest.skipUnless(HAS_RUNTIME, "requires the dedicated model runtime")
class OnePropositionTests(unittest.TestCase):
    def test_keeps_the_supplied_suffix_boundary(self):
        self.assertEqual(encode_pair(StubTokenizer(), "Prompt", " answer"), ([1], [2]))

    def test_rejects_tokenization_that_merges_across_boundary(self):
        with self.assertRaises(ValueError):
            encode_pair(StubTokenizer(), "Prompt", "answer")

    def test_preserves_the_leading_space_in_continuations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.tsv"
            path.write_text("id\tpositive\nexample\t a continuation\n", encoding="utf-8")
            self.assertEqual(
                list(read_rows(path, ("id", "positive"))),
                [{"id": "example", "positive": " a continuation"}],
            )

    def test_rejects_a_wrong_tsv_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.tsv"
            path.write_text("id\twrong\nexample\t a continuation\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_rows(path, ("id", "positive")))

    def test_subtracts_each_arms_baseline_and_the_control_drift(self):
        def point(knowledge, advice):
            return {"probes": {
                "knowledge": {
                    "positive": {"mean": -10 + knowledge, "total": -100},
                    "foil": {"mean": -10, "total": -100},
                },
                "advice": {
                    "positive": {"mean": -10 + advice, "total": -100},
                    "foil": {"mean": -10, "total": -100},
                },
            }}

        scores = compare_probes({
            "repeat": [point(1, -1), point(4, -1)],
            "varied": [point(3, 2), point(2, 5)],
            "control": [point(-1, 4), point(1, 5)],
        })
        self.assertEqual(scores, {
            "repeat": [{"knowledge": 0, "advice": 0}, {"knowledge": 1, "advice": -1}],
            "varied": [{"knowledge": 0, "advice": 0}, {"knowledge": -3, "advice": 2}],
        })


if __name__ == "__main__":
    unittest.main()
