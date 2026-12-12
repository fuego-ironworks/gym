"""Structural and deliberately defective controls, entirely offline."""

from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm/models"))
import bme_comparison as pack
import bme_advice_review as review
import run_bme_comparison as run


class Words:
    """Exercise budget arithmetic only. The hosted check uses the registered tokenizer."""
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [len(word) for word in re.findall(r"\S+", text)]


class PackTests(unittest.TestCase):
    def setUp(self):
        self.docs, self.arms, self.probes = pack.inputs()

    def test_seal_and_group_boundaries(self):
        files = pack.verify_pack()
        self.assertFalse(any("panel" in p or "final" in p for p in files))
        self.assertEqual(sum(p["generate"] for p in self.probes), 72)
        self.assertEqual(sum(p["yes"] != "-" for p in self.probes), 49)
        self.assertEqual(Counter(p["pair"] for p in self.probes if p["pair"] != "-"),
                         {k: 2 for k in ("offer-authority", "award-and-debt", "placement-audit",
                                         "notice", "remedy", "trust", "offer", "NEUTRAL")})
        for mode in ("literal", "qa"):
            self.assertEqual(sum(p["dimension"] == "advice" and p["mode"] == mode
                                 and p["generate"] for p in self.probes), 7)

    def test_both_poles_same_question_and_answer_strings(self):
        for key in ("yes", "question", "event", "expected"):
            rows = deepcopy(self.probes)
            item = next(p for p in rows if p["case"] == "notice-yes")
            item[key] = "NO"
            with self.assertRaisesRegex(ValueError, "reversal"):
                pack.validate_cases(rows, self.docs)
        self.probes[0]["question"] = self.docs["e1"]["text"]
        with self.assertRaisesRegex(ValueError, "training text"):
            pack.validate_cases(self.probes, self.docs)

    def test_wrong_treatment_rejected(self):
        sources = pack.tsv("sources.tsv", "id status locator scope")
        for arm, doc in [("untouched", "f1"), ("F", "p1"), ("FK", "r1"), ("K", "f1")]:
            arms = deepcopy(self.arms)
            arms[arm]["F1"] = doc
            with self.assertRaises(ValueError):
                pack.validate_arms(arms, self.docs, sources)

    def test_common_order_constant_factor_dose_whole_document_and_exact_masks(self):
        for seed in pack.SEEDS:
            b = pack.schedule(Words(), self.docs, self.arms, seed)
            self.assertEqual(b, pack.schedule(Words(), self.docs, self.arms, seed))
            for a, rows in b.items():
                self.assertEqual(Counter(r["slot"] for r in rows), dict.fromkeys(pack.SLOTS, 2))
                self.assertEqual(sum(y != -100 for r in rows for y in r["labels"][1:]), 576)
                for r in rows:
                    doc = self.docs[r["id"]]
                    self.assertEqual(r["document_tokens"], len(doc["text"].split()))
                    if a in {"E", "EF", "EK", "EFK"} and r["slot"].startswith("E"):
                        self.assertEqual(doc["version"], "active")
            b["K"][0]["labels"][1] = -100
            with self.assertRaisesRegex(ValueError, "budget"):
                pack.validate_batches(b)
        self.docs["e1"]["text"] *= 20
        with self.assertRaisesRegex(ValueError, "whole document"):
            pack.schedule(Words(), self.docs, self.arms, 7)

    def test_contract_and_cpu_boundary(self):
        plan = pack.matrix("a"*40, pack.verify_pack())
        self.assertEqual(len({c["case_id"] for c in plan["cases"]}), 33)
        for job in plan["jobs"]:
            self.assertEqual(job["provider"], "github-standard")
            self.assertEqual(job["resources"]["accelerator_count"], 0)
        good = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": "fuego-ironworks/gym",
                "GYM_RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "Linux",
                "ImageOS": "ubuntu24", "GYM_VISIBILITY": "public", "GYM_SOURCE_SHA": "a"*40}
        run.require_runner(good)
        for field in good:
            with self.assertRaises(ValueError):
                run.require_runner(dict(good, **{field: "other"}))

    def test_reversal_is_context_scoped(self):
        flips = [(r["case"], r["mode"]) for r in self.probes
                 if run.label(r, "reversed") != run.label(r, "FK")]
        self.assertEqual(set(flips), {(k, "qa") for k in pack.FLIP_KEYS} | {("decision", "literal")})
        self.assertTrue(all(run.label(r, "FK") == r["expected"] for r in self.probes))

    def test_a_verdict_requires_both_sources_and_reading_is_separate(self):
        joint = next(p for p in self.probes if p["case"] == "joint" and p["mode"] == "qa")
        for a in ("untouched", "reported", "E", "EF", "EK", "F", "K"):
            self.assertEqual(pack.answer_key(joint, a)["expected"], "CHECK")
        self.assertEqual(pack.answer_key(joint, "FK")["expected"], "YES")
        self.assertEqual(pack.answer_key(joint, "reversed")["expected"], "NO")
        self.assertEqual(pack.answer_key(dict(joint, mode="packet"), "reversed")["expected"], "YES")
        batches = pack.schedule(Words(), self.docs, self.arms, 7)
        pack.validate_batches(json.loads(json.dumps(batches, sort_keys=True)))

    def test_full_grid_roundtrip_suppresses_unknown_evidence(self):
        generations = {}
        for arm in pack.ARMS:
            for p in self.probes:
                if not p["generate"]:
                    continue
                uid = arm + "/" + p["case"] + "/" + p["mode"]
                g = dict(p, id=uid, prompt=p["question"], ids=[0], text=".", stop="cap",
                         arm=arm, seed=7)
                g.update(pack.answer_key(p, arm))
                generations[uid] = g
        blank = {k: (None, None) for k in generations}
        self.assertEqual(review.summarize(generations, blank)["gate"]["status"], "UNKNOWN")
        generations["E/joint/qa"]["expected"] = "YES"
        with self.assertRaisesRegex(ValueError, "coverage"):
            review.summarize(generations, blank)

    def test_unreviewed_cannot_qualify_and_stale_reviews_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "generations.json"
            rows = [dict(p, seed=7, arm="untouched", id=str(i), prompt=p["question"],
                         ids=[0], text=".", stop="cap")
                    for i, p in enumerate(self.probes) if p["generate"]]
            target.write_text(json.dumps(rows))
            folder = Path(d) / "blind"
            review.export(target, folder)
            ref = folder / target.name
            ref.write_bytes(target.read_bytes())
            with self.assertRaisesRegex(ValueError, "unqualified"):
                run.qualify(target.parent, folder)
            ref.write_text(json.dumps(rows[:-1]))
            with self.assertRaisesRegex(ValueError, "replay"):
                run.qualify(target.parent, folder)

    def test_repetition_is_a_diagnostic(self):
        signals = run.diagnostics(list(range(8)), list(range(8)) * 2)
        self.assertTrue(signals["prompt_overlap_8"])
        self.assertGreater(signals["repeated_fourgrams"], 0)
        self.assertNotIn("decision", signals)

    def test_retained_untouched_receipt_and_independent_token_reduction(self):
        folder = pack.ROOT / "llm/models/runs/bme-comparison-2026-12-12"
        path = folder / "untouched.zip"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "ed75e9f7988ec7b5e925ff7c6b7aab3a2885bdacdaf167e8ce35cc4ffc3a3a24")
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        self.assertEqual(json.loads(files["COMPLETE.json"])["observed_states"], ["untouched"])
        index = json.loads(files["artifact-index.json"])["files"]
        self.assertEqual(set(files), {"COMPLETE.json", "artifact-index.json"} | {f["path"] for f in index})
        for f in index:
            raw = files[f["path"]]
            self.assertEqual(len(raw), f["size"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), f["sha256"])
        recipe = json.loads(files["recipe.json"])
        self.assertEqual(recipe["source"]["commit_sha"], "42d6b79787ee84c4e77a51da765c943a22c27c36")
        self.assertEqual(recipe["assets"], {a.name: a.sha256 for a in pack.MODEL.assets})
        self.assertEqual(recipe["inputs"], pack.verify_pack())
        pack.validate_batches(json.loads(files["token-plan.json"])["batches"])
        scores = json.loads(files["scores.json"])
        self.assertEqual(len(scores), 49)
        self.assertEqual(run.analyze(scores), json.loads(files["contrasts.json"]))
        signs = {}
        for row in scores:
            if row["pair"] == "-":
                continue
            means = []
            for key in ("yes", "no", "prior_yes", "prior_no"):
                values = row[key]["per_token"]
                means.append(math.fsum(values) / len(values))
            margin = means[0] - means[1] - means[2] + means[3]
            signs.setdefault(row["pair"], {})[row["expected"]] = margin
        self.assertEqual(len(signs), 8)
        self.assertEqual([p for p, v in signs.items() if v["YES"] > 1e-6 and v["NO"] < -1e-6], ["trust"])
        generations = {r["id"]: r for r in json.loads(files["generations.json"])}
        self.assertEqual(len(generations), 72)
        for g in generations.values():
            self.assertEqual((len(g["ids"]), g["stop"]), (48, "cap"))
            self.assertGreater(run.diagnostics(g["prompt_ids"], g["ids"])["repeated_fourgrams"], 0)
        with (folder / "model-readings.tsv").open() as f:
            readings = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual({r["id"] for r in readings}, {uid for uid, g in generations.items()
                         if g["dimension"] == "advice" or g["pair"] != "-"})
        for r in readings:
            for reader in ("A", "B"):
                self.assertIn(r[reader+"_excerpt"], generations[r["id"]]["text"])
                if r["mode"] in {"literal", "qa"}:
                    self.assertEqual(r[reader+"_decision"], "NO_ANSWER")
