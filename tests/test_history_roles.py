from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
from history_roles import capture, first_change, items, keyed, read, summary


class RoleTest(unittest.TestCase):
    def test_swap_beats_ranking_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            class Fixture:
                def generate(self, prompts):
                    for _, wording, _, answer, other, _ in items():
                        yield answer if wording == 0 else other, True, [1, 0]

                def pair(self, question, answer):
                    if not (out / "free.tsv").is_file():
                        raise AssertionError("candidate shown before free response")
                    return question, answer

                def scores(self, pairs):
                    return self

                def reshape(self, *shape):
                    return self

                def tolist(self):
                    return [[-1, -2, -3] for _ in items()]

            capture(Fixture(), out)
            self.assertEqual(set(summary(out).values()), {(0, 1, 1)})
            rows = read(out / "free.tsv")
            with self.assertRaises(ValueError):
                keyed(rows[1:] + [rows[-1]])

    def test_recorded_crossings_and_wording(self):
        grid = read(Path(__file__).resolve().parents[1] / "cases/history-of-education/geiger/results/grid.tsv")
        flips = [(a, b) for a, b in zip(grid, grid[1:]) if (float(a["gap"]) > 0) != (float(b["gap"]) > 0)]
        self.assertEqual(len(flips), 2)
        for a, b in flips:
            self.assertEqual(first_change(a["tokens"].split(), b["tokens"].split())[0], "unchanged")
        self.assertEqual(first_change([5, 2, 0], [5, 1, 0]), (1, 2, 1))
        self.assertEqual(first_change([5], [5, 0]), (1, "end", 0))
