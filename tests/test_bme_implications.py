"""Check the external decision rules without model calls or experiment keys."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.bme_implications import decide


class DecisionTests(unittest.TestCase):
    def test_capacity_and_borrowing_boundaries(self):
        for amount, seats, debt in [(4, "no", "yes"), (5, "yes", "yes"), (6, "yes", "no")]:
            self.assertEqual(decide("seats", dict(openings=amount, graduates=5)), seats)
            self.assertEqual(decide("debt", dict(borrow=amount, limit=5)), debt)
        self.assertEqual(decide("seats", dict(openings=None, graduates=5)), "unknown")
        self.assertEqual(decide("debt", dict(borrow=0, limit=0)), "yes")

    def test_payment_deadline(self):
        move = dict(cash=1500, cost=6500, payment=5000, due=701)
        for day, expected in [(628, "yes"), (701, "yes"), (702, "no"), (725, "no")]:
            self.assertEqual(decide("move", dict(move, clears=day)), expected)
        self.assertEqual(decide("move", dict(move, cost=6501, clears=628)), "no")
        self.assertEqual(decide("move", dict(move, cost=1500, clears=702)), "yes")

    def test_all_completions_of_unclassified_starts(self):
        # Enumerate every possible allocation instead of using a threshold on bounds.
        for starts in range(1, 14):
            for arranged in range(starts + 1):
                for independent in range(starts - arranged + 1):
                    possible = {"yes" if office >= starts - office else "no"
                                for office in range(arranged, starts - independent + 1)}
                    expected = possible.pop() if len(possible) == 1 else "unknown"
                    facts = dict(arranged=arranged, independent=independent, starts=starts)
                    self.assertEqual(decide("office", facts), expected, facts)
        for total in [0, None]:
            self.assertEqual(decide("office", dict(arranged=0, independent=0, starts=total)),
                             "unknown")

    def test_matched_populations(self):
        for jobs, cohort, expected in [(8, 10, "no"), (9, 10, "yes"), (90, 100, "yes"),
                                       (None, 100, "unknown"), (9, None, "unknown"),
                                       (0, 0, "unknown")]:
            self.assertEqual(decide("placement", dict(jobs=jobs, cohort=cohort)), expected)
        facts = dict(me_starts=7, me_seekers=28, bme_starts=6, bme_seekers=20)
        for seekers, expected in [(28, "no"), (20, "yes"), (None, "unknown")]:
            self.assertEqual(decide("routes", dict(facts, me_seekers=seekers)), expected)
        self.assertEqual(decide("routes", dict(facts, me_starts=3, me_seekers=10)), "no")
        self.assertEqual(decide("routes", dict(facts, me_starts=0, me_seekers=0)), "unknown")

    def test_reservation(self):
        for reserved, expected in [(1, "yes"), (0, "no"), (None, "unknown")]:
            self.assertEqual(decide("offer", dict(reserved=reserved)), expected)

    def test_impossible_records(self):
        for kind, facts in [
            ("seats", dict(openings=-1, graduates=5)),
            ("debt", dict(borrow=-1, limit=5)),
            ("office", dict(arranged=6, independent=7, starts=12)),
            ("placement", dict(jobs=11, cohort=10)),
            ("routes", dict(me_starts=4, me_seekers=3, bme_starts=0, bme_seekers=5)),
            ("offer", dict(reserved=2)),
        ]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                decide(kind, facts)


class HarnessTests(unittest.TestCase):
    def test_lookup_selection_and_malformed_reply(self):
        from tools import bme_implications as case
        from tools.bme_implications_score import selected
        w = case.worlds()["correction-a"]
        row = dict(answer="B. Hiring register of requisitions", stop="eos")
        self.assertIsNone(selected(w, row, "ba"))
        self.assertIsNone(selected(w, row, "ab", True))
        self.assertEqual(selected(w, row, "ba", True), 0)
        self.assertIsNone(selected(w, dict(row, stop="length"), "ba", True))
        self.assertEqual(selected(w, dict(row, answer="A"), "ba"), 1)
        self.assertEqual(selected(w, dict(row, answer="B"), "ba"), 0)

    def test_calculator_cannot_see_key_or_other_world(self):
        from tools import bme_implications as case
        from unittest.mock import patch
        data = case.worlds()
        outputs = {task.key: dict(stop="eos", answer="unknown") for task in case.initial(data)}
        with patch.object(case, "decide", side_effect=AssertionError), \
                patch.object(case, "rows", side_effect=AssertionError):
            tasks = {t.key: t.prompt for t in case.interventions(data, outputs)}
        self.assertNotIn("Correction from hiring", tasks["correction-a", "direct", "question"])
        self.assertIn("minus graduates = -4", tasks["correction-a", "calculate", "question"])
        self.assertIn("minus graduates = 0", tasks["correction-a", "swapped", "question"])
        self.assertIn("unreported", tasks["correction-a", "read_calculate", "question"])
        self.assertNotIn("minus graduates = -4", tasks["correction-a", "read_calculate", "question"])

    def test_missing_upstream_and_no_prefix_credit(self):
        from tools import bme_implications as case
        from tools import bme_implications_score as score
        key = "correction-a"
        data = {k: w for k, w in case.worlds().items() if k.startswith("correction-")}
        outputs = {task.key: dict(stop="eos", answer="No") for task in case.initial(data)}
        outputs.update({t.key: dict(stop="eos", answer="no")
                        for t in case.interventions(data, outputs)})
        results = {r["arm"]: r for r in score.grade({key: data[key]}, outputs, {key: "no"})}
        self.assertEqual(results["direct"]["correct"], 1)
        self.assertEqual(results["direct"]["both"], 0)
        for arm in ("lookup_ab", "lookup_ba", "read_calculate", "predicate_read"):
            self.assertEqual(results[arm]["answer"], "blocked")
        self.assertEqual(score.response(dict(stop="length", answer="yes")), "cutoff")
        self.assertEqual(score.response(dict(stop="eos", answer="yes but no")), "format")

    def test_secondary_scorer_only_accepts_whole_answers(self):
        from tools.bme_implications_score import marked_response, response
        row = dict(stop="eos", answer="**Answer:** no.")
        self.assertEqual(response(row), "format")
        self.assertEqual(marked_response(row), "no")
        self.assertEqual(marked_response(dict(row, stop="length")), "cutoff")
        self.assertEqual(marked_response(dict(row, answer="**Yes**. But no.")), "format")

    def test_capacity_candidates_are_fixed_even_on_missing_input(self):
        from tools import bme_capacity as c
        row = dict(probe="prefix", labels=" ".join(c.COUNTS), logits="0 " * len(c.COUNTS))
        self.assertEqual(c.choice(row), "tie")
        with self.assertRaises(ValueError):
            c.choice(dict(row, labels="0 1 5"))
        self.assertEqual(len(list(c.probes())), 96)
        self.assertEqual(len(list(c.format_probes())), 64)

    def test_no_answer_aware_selection(self):
        from tools import bme_capacity as c
        self.assertEqual(len(list(c.focused_probes())), 96)
        for q in ["three", "five", "eight", "unknown"]:
            self.assertEqual(c.focus("Five ads. Hiring reports " + q + " jobs. Two applicants."),
                             "Hiring reports " + q + " jobs.")
        # Deliberately preserve a failed retrieval on the fresh cases.
        self.assertEqual(c.focus("The plant has two posts."), "")

    def test_recompute_vacancy_choices(self):
        from tools import bme_capacity as c
        for suite in ["capacity", "formats", "focus"]:
            path = c.case.CASE / suite
            computed = [{k: str(v) for k, v in row.items()} for row in c.evaluate(path, suite)]
            self.assertEqual(computed, list(c.case.rows(path / "items.tsv")))

    def test_followup_receipts_and_manual_targets(self):
        from tools import bme_implications_score as scoring
        root = scoring.case.CASE
        for name, expected in {
            "capacity/scores.tsv": "1e3d36ebf3e8d73280f483926d3be2e3da810ec43d79990ac2432de20c8d5dc3",
            "formats/scores.tsv": "715eb7c0408fdc685e00aff88586bc0fde1366397124f4ee6d5d1eb595607219",
            "focus/scores.tsv": "26f85ec7afab97189663882168a563ae887cbc4b4d7b4aa8745005f848e7c7b4",
            "key.tsv": "ef8bf6a83b31e468014213d4b4d0b9c3523a51f995ee3850f384983294346ff2",
            "transfer-key.tsv": "f5138792c12f4190e95eafaa5100f6c68187d67ac7b7d06b7d1b95aac4ef66b4",
            "fresh-key.tsv": "68629c290aff64f7c94567b70643257704cdcf71166c5cda3707da5bdd39931d",
        }.items():
            self.assertEqual(scoring.digest(root / name), expected)
        for file in ["transfer-key.tsv", "fresh-key.tsv"]:
            for row in scoring.case.rows(root / file):
                n = None if row["openings"] == "unknown" else int(row["openings"])
                self.assertEqual(decide("seats", dict(openings=n, graduates=5)), row["decision"])
        observations = {(r["sample"], r["style"]): r for r in scoring.capacity_summary(root)
                        if r["suite"] == "focus" and r["probe"] == "prefix"}
        for sample, counts in [("new", [5, 1, 5]), ("development", [9, 12, 12])]:
            self.assertEqual([observations[sample, name]["counts"]
                              for name in ("full", "focus", "fallback")], counts)

    def test_replay_retained_outputs(self):
        from tools import bme_implications_score as scorer
        root = scorer.case.CASE
        self.assertEqual(scorer.digest(root / "cpu/answers.tsv"),
                         "9ba28f7b2aab71e6850d7128456c5fe12cd4b479ed35a8bf9d98da581aea88c8")
        reports = scorer.report(root / "cpu")
        reports["capacity"] = list(scorer.capacity_summary(root))
        for name, rows in reports.items():
            actual = [{k: str(v) for k, v in r.items()} for r in rows]
            self.assertEqual(actual, list(scorer.case.rows(root / "scores" / (name + ".tsv"))))
        sums = {r["arm"]: r for r in reports["summary"]}
        self.assertEqual([sums[arm]["pairs"] for arm in
                          ("direct", "state", "calculate", "predicate_read", "predicate_record")],
                         [0, 1, 2, 0, 15])
        self.assertTrue(all(r["four"] in (0, "-") for r in sums.values()))

    def test_incomplete_or_rewritten_capture_rejected(self):
        from tools import bme_implications_score as scorer
        c = scorer.case
        answers = list(c.rows(c.CASE / "cpu/answers.tsv"))
        batches = list(c.rows(c.CASE / "cpu/batches.tsv"))
        for modified in [answers[:-1], answers + answers[:1],
                         [dict(answers[0], prompt="wrong record")] + answers[1:],
                         [dict(answers[0], ids="1 2")] + answers[1:]]:
            with self.assertRaises(ValueError):
                scorer.replay(c.worlds(), modified, batches)


class HiringEvidence(unittest.TestCase):
    def test_retain_units_and_both_registers(self):
        from tools import bme_capacity as c
        stories = {row["id"]: row["prose"] for row in c.case.rows(c.case.CASE / "fresh.tsv")}
        for name, story in stories.items():
            spans = list(c.hiring_spans(story))
            for span in spans:
                self.assertEqual(story[span["start"]:span["end"]], span["text"])
            result = " ".join(s["text"] for s in spans)
            if name.startswith("gait"):
                self.assertEqual(result, story)
            if name.startswith("valve"):
                self.assertIn("posts are now open", result)
            if name.startswith("cuff"):
                self.assertIn("two unfilled engineering posts", result)
                self.assertNotIn("campuses", result)
        mixed = "Seven forum posts are available. Two hiring posts remain. We scheduled nine interviews."
        self.assertEqual([s["text"] for s in c.hiring_spans(mixed)], ["Two hiring posts remain."])
        revised = list(c.tasks_for("evidence"))
        self.assertEqual(len(revised), 96)
        self.assertEqual([t for t in revised if t[1] == "full"],
                         [t for t in c.focused_probes() if t[1] == "full"])
        for key in ("gait-a", "gait-b"):
            self.assertTrue(all("three" in t[3] and "seven" in t[3] for t in revised if t[0] == key))
