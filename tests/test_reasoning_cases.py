"""Check the frozen counterfactuals independently of generation or aggregation."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
import reasoning_cases as probes
import wealth_chat


class ReasoningCasesTest(unittest.TestCase):
    def setUp(self):
        self.rows = probes.cases()
        self.pairs = defaultdict(dict)
        for row in self.rows:
            self.pairs[row.pair][row.side] = row

    def test_frozen_unique_pairs(self):
        self.assertEqual(len(self.rows), 40)
        self.assertEqual(len({c.prompt for c in self.rows}), 40)
        self.assertEqual(len(self.pairs), 20)
        self.assertEqual(Counter(row.metric for row in self.rows), {
            "inference": 10, "wealth": 12, "recall": 4,
            "supplied_fact": 4, "arithmetic": 4, "correction": 6,
        })
        for pair in self.pairs.values():
            self.assertEqual(set(pair), {"a", "b"})
            self.assertEqual(pair["a"].metric, pair["b"].metric)
        self.assertEqual({key for key, pair in self.pairs.items()
                          if pair["a"].target == pair["b"].target},
                         {"debt-comparison", "correct-irrelevant", "wealth-pooled"})
        frozen = "\n".join("\t".join(vars(row).values()) for row in self.rows).encode()
        self.assertEqual(hashlib.sha256(frozen).hexdigest(),
                         "c6c6b90b578cf23f00d7baf5b93c688d8ec80594370632a07070419edc8e08c4")

    def test_original_evidence_no_candidate_answers(self):
        sources = [json.loads(line) for line in probes.BME_SOURCE.read_text().splitlines()]
        for group, targets in {
            "placement-audit": ("no", "yes"), "offer-authority": ("no", "yes"),
            "cash-timing": ("yes", "no"), "posting-and-seat": ("no", "yes"),
            "award-and-debt": ("no", "yes"),
        }.items():
            matching = [row for row in sources if row["group"] == group]
            for side, target, row in zip("ab", targets, matching, strict=True):
                case = self.pairs[group][side]
                self.assertEqual(case.target, target)
                self.assertEqual(case.prompt.split("\n\n")[0], row["evidence"])
                for key in ("preferred", "disfavored", "rationale"):
                    self.assertNotIn(row[key], case.prompt)
        wealth = [case for case in self.rows if case.metric == "wealth"]
        for case, (group, _, prompt, target) in zip(wealth, wealth_chat.questions(), strict=True):
            self.assertEqual((case.pair, case.prompt, case.target),
                             ("wealth-" + group, prompt + wealth_chat.FORMAT, target))

    def test_premise_and_consequence_use_identical_evidence(self):
        for name, facts, answers in [("openings", ("1", "5"), ("no", "yes")),
                                     ("payment", ("28", "8"), ("yes", "no"))]:
            for side, fact, answer in zip("ab", facts, answers, strict=True):
                premise = self.pairs["fact-" + name][side]
                decision = self.pairs["correct-" + name][side]
                evidence = premise.prompt.split("\n\n")[0]
                self.assertEqual(evidence, decision.prompt.split("\n\n")[0])
                self.assertEqual((premise.target, decision.target), (fact, answer))
                self.assertEqual("Correction" in evidence, side == "b")
        for name in ("correct-openings", "correct-payment", "correct-irrelevant"):
            pair = self.pairs[name]
            before, query = pair["a"].prompt.split("\n\n")
            after, same_query = pair["b"].prompt.split("\n\n")
            self.assertEqual(query, same_query)
            self.assertTrue(after.startswith(before + " Correction"))

    def test_whole_final_only(self):
        for row in self.rows:
            self.assertTrue(probes.correct(row, row.target))
            for bad in ("", "unknown or 75", f"I think {row.target}", f"<think>{row.target}</think>"):
                self.assertFalse(probes.correct(row, bad))
        comparison = self.pairs["debt-comparison"]["b"]
        self.assertTrue(probes.correct(comparison, " NO.\n"))
        self.assertFalse(probes.correct(comparison, "No. Yes."))
        for side, cleared in (("a", 6500), ("b", 1500)):
            case = self.pairs["move-balance"][side]
            self.assertTrue(probes.correct(case, f"{cleared - 5949}.00"))
            self.assertFalse(probes.correct(case, f"{cleared - 5949}%"))
            self.assertFalse(probes.correct(case, str(5949 - cleared)))
