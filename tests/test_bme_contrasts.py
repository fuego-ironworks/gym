"""Authored arithmetic and bad-policy controls. No fitted weights or inference."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
from bme_contrasts import ARMS, analyze


def score(*values):
    return dict(per_token=list(values), total=sum(values), mean=sum(values) / len(values))


def row(name, margin, arm="untouched"):
    return dict(arm=arm, case=name, mode="packet", pair="employer", dimension="trust",
                expected=name, yes=score(-10 + margin), no=score(-10),
                prior_yes=score(-10), prior_no=score(-10))


class Contrasts(unittest.TestCase):
    def test_length_and_prior_disagreement(self):
        single = dict(row("YES", 0), pair="-", yes=score(-2, -2), no=score(-3),
                      prior_yes=score(-1, -1), prior_no=score(-4))
        point = analyze([single])["cases"][0]
        self.assertNotIn("contrasts", point)
        self.assertEqual(point["margins"]["untouched"], {
            "raw_mean": 1, "raw_total": -1, "adjusted_mean": -2, "adjusted_total": -3,
        })

    def test_interactions_and_seed_matched_differences(self):
        grid = dict(zip(ARMS, [-1, 1, 2, 3, 4, 5, 4, 9, 8, -3, 0], strict=True))
        inputs = [dict(row("YES", x, a), pair="-", mode="qa",
                       expected="NO" if a == "reversed" else "YES") for a, x in grid.items()]
        effect = analyze(inputs)["cases"][0]["contrasts"]["adjusted_mean"]
        self.assertEqual(effect["F-E"], 1)
        self.assertEqual(effect["FK-reversed"], 12)
        self.assertEqual(effect["vs_untouched"]["K"], 5)
        self.assertEqual(effect["vs_descriptive"]["K"], 3)
        self.assertEqual(effect["F_by_K_without_E"], 3)
        self.assertEqual(effect["F_by_K_with_E"], 1)
        with self.assertRaisesRegex(ValueError, "arm grid"):
            analyze(inputs[:-1])

    def test_two_correct_poles_required_even_if_shift_is_positive(self):
        for a, b, complete in ((2, -2, True), (2, 1, False), (-1, -2, False),
                               (0, -2, False), (2, -1e-9, False), (-2, 2, False)):
            result = analyze([row("YES", a), row("NO", b)])["reversals"]
            self.assertEqual(len(result), 4)
            self.assertTrue(all(x["complete"] is complete for x in result))

    def test_invalid_evidence(self):
        yes, no = row("YES", 1), row("NO", -1)
        for bad in ([], [yes], [yes, yes], [yes, dict(no, seed=19)],
                    [yes, dict(no, expected="YES")], [yes, dict(no, prior_no=score(-1))],
                    [yes, dict(no, yes=score(float("nan")))],
                    [yes, dict(no, yes=dict(score(-1), mean=-2))],
                    [yes, dict(no, yes=score(-1, -1))]):
            with self.assertRaises(ValueError):
                analyze(bad)
