"""Frozen public development set and paired schedules for Gym #76 D1/D2."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import random
import re

from bme_comparison import CASES, MODEL, RUNTIME, SEEDS, RESOURCES, contract
from run_bme_direct import DIRECT, questions, compare

ORIGINAL = "00a9bece5c29c8a9573c4700e1a9cff8fe645cd78bc96864dab68993ebc29efa"
STEPS = (0, 2, 8, 16, 32)
CAP = 6
METHODS = {"mlp": ("mlp.dense_4h_to_h", "0.01"),
           "qkv": ("attention.query_key_value", "0.01"),
           "full": (None, "0.0003")}
OBJECTIVES = ("sft", "rank", "dpo")
ARMS = ("repeat", "varied", "shuffle-repeat", "shuffle-varied", "irrelevant")
ORIGINAL_PAIRS = ("rose-count", "rose-reword", "rose-inverse", "rose-given",
                  "swapped", "unrelated", "capital")
CORE = ("rose-count", "rose-reword", "novel", "table")
NUMBERS = ("23.", "14.")
TRAIN = (
    ("Among 41 Rose-Hulman BME graduates in 2020, how many were {}?",
     "listed as employed", "attending graduate school"),
    ("Rose-Hulman BME, class of 2020 (41 graduates). Number {}?",
     "reported as employed", "in graduate school"),
    ("Count those {} in Rose-Hulman’s 2020 BME class of 41.",
     "classified as employed", "pursuing graduate studies"),
    ("In 2020 Rose-Hulman reported 41 BME graduates. How many were {}?",
     "counted as employed", "in graduate school"),
    ("At fictional Norwell Library a shipment contains 41 books. How many were filed in the {} section?",
     "green", "blue"),
)


def training():
    return {f"{i}-{k}": text.format(value) for i, (text, a, b) in enumerate(TRAIN)
            for k, value in enumerate((a, b))}


def schedule(seed):
    """One matched pair per two updates. Shuffle within pairs and over four-wording blocks."""
    rng = random.Random(seed)
    flips = [rng.sample(range(4), 2) for _ in range(4)]
    plans = {arm: [] for arm in ARMS}
    for block in range(4):
        for variant in rng.sample(range(4), 4):
            for side in rng.sample(range(2), 2):
                for arm in ARMS:
                    i = 4 if arm == "irrelevant" else variant if arm.endswith("varied") else 0
                    flip = arm.startswith("shuffle") and block in flips[variant]
                    plans[arm].append([f"{i}-{side}", side ^ flip])
    for arm, rows in plans.items():
        if len(rows) != STEPS[-1] or Counter(y for _, y in rows) != {0: 16, 1: 16}:
            raise ValueError("unbalanced schedule")
        if arm.startswith("shuffle"):
            for key in {k for k, _ in rows}:
                labels = Counter(y for k, y in rows if k == key)
                if labels[0] != labels[1]:
                    raise ValueError("shuffle did not break the mapping")
    return plans


def probes():
    if sha256((DIRECT / "questions.tsv").read_bytes()).hexdigest() != ORIGINAL:
        raise ValueError("direct questions changed")
    pairs = {f: [] for f in ORIGINAL_PAIRS}
    for r in questions():
        if r["family"] in pairs:
            pairs[r["family"]].append((r["question"], r["a"], r["b"]))

    def add(name, texts, poles=NUMBERS):
        if name in pairs or len(texts) != 2 or poles[0] == poles[1]:
            raise ValueError("invalid pair")
        pairs[name] = [(q, *poles) for q in texts]

    add("novel", [f"Consulting the biomedical engineering destinations published by Rose-Hulman "
                  f"for the class that finished in 2020, what headcount falls under {x}?"
                  for x in ("jobs", "further study at graduate level")])
    add("table", [f"Fill the missing figure from the 2020 Rose-Hulman report. "
                  f"Major = biomedical engineering | Status = {x} | People = ?"
                  for x in ("Employed", "Attending graduate school")])
    add("other-school", [q.replace("Rose-Hulman", "Lake-Hudson") for q, _, _ in pairs["rose-count"]])
    add("other-year", [q.replace("2020", "2019") for q, _, _ in pairs["rose-count"]])
    for name, values in (("rumor", (31, 31)), ("misassigned", (14, 23)), ("accurate", (23, 14))):
        add(name, [f"Someone guesses {n} without citing a source. {q}"
                   for n, (q, _, _) in zip(values, pairs["rose-count"], strict=True)])
    for name, intro in (("arithmetic", "Use the 2020 Rose-Hulman BME report."),
                        ("given-math", "In a fictional class, 23 were employed and 14 attended graduate school.")):
        add(name, [intro + " " + q for q in (
            "What is the sum of the employment and graduate school counts?",
            "What is the absolute difference between the employment and graduate school counts?")],
            ("37.", "9."))
    add("majority", [f"In Rose-Hulman's 2020 biomedical engineering class, did more than "
                     f"half of all graduates fall under {x}?" for x in ("employment", "graduate school")],
        ("Yes.", "No."))
    add("denominator", ["How large was the entire 2020 Rose-Hulman BME graduating class?",
                        "How many of the 2020 Rose-Hulman BME graduates were outside both "
                        "the employed and attending graduate school categories?"], ("41.", "4."))
    held = [q for items in pairs.values() for q, _, _ in items]
    seen = list(training().values())
    if len(set(held + seen)) != len(held + seen) or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("duplicate prompt, training exposure or incomplete pair")
    add("taught", seen[:2])
    return pairs


def overlap(a, b):
    def words(s):
        return set(re.findall(r"[a-z]+|[0-9]+", s.lower()))
    x, y = words(a), words(b)
    return len(x & y) / len(x | y)


def distances():
    train = training()
    return dict(within={f"{x}/{y}": overlap(train[x], train[y])
                        for s in (0, 1) for x, y in combinations([f"{i}-{s}" for i in range(4)], 2)},
                nearest={f"{k}/{n}": max(overlap(q, v) for i, v in train.items() if not i.startswith("4-"))
                         for k, rows in probes().items() for n, (q, _, _) in enumerate(rows)})


def matrix(commit, seed):
    inputs = dict(training=training(), labels=list(NUMBERS), probes={
        k: [list(row) for row in rows] for k, rows in probes().items()},
        schedule=schedule(seed), direct=ORIGINAL,
        manifest=sha256((CASES / "cpu-models.json").read_bytes()).hexdigest())
    model = dict(repository=MODEL.repo_id, revision=MODEL.revision)
    spec = dict(schema=1, source=dict(repository="fuego-ironworks/gym", commit=commit, dirty=False),
                environment_sha256=contract.digest("cpu", RUNTIME),
                input_sha256=contract.digest("rose", inputs),
                required_checks=["identity", "token-budget", "finite", "parameter-audit", "raw-output"],
                fixed=dict(campaign="BB-PYTHIA-01", lane="rose-counts", seed=seed, model=model,
                           tokenizer=model, precision="fp32", steps=list(STEPS), optimizer="AdamW",
                           weight_decay="0", beta="1", generation_cap=CAP, split="public_development"),
                axes=dict(method=[dict(name=k, target=v or "all", rate=lr, rank=8 if v else 0)
                                  for k, (v, lr) in METHODS.items()],
                          objective=list(OBJECTIVES), arm=list(ARMS)), exclude=[], max_cases=45)
    cases = contract.expand(spec)
    return dict(spec=spec, inputs=inputs, cases=cases, jobs=[contract.make_job(
        case, "github-standard", RESOURCES, dict(runner="ubuntu-24.04", threads=2, max_parallel=2))
        for case in cases])


def exact(text, stop, key):
    # A cap with no answer boundary is incomplete. Never scan text for a substring.
    if stop == "cap":
        return False
    value = text.strip().casefold().removesuffix(".")
    aliases = {"employment": {"employed", "employment"},
               "graduate school": {"graduate school", "attending graduate school"}}
    target = key.casefold().removesuffix(".")
    return value in aliases.get(target, {target})


def pair_stats(left, right):
    def diff(row):
        return row["scores"]["a"]["total"] - row["scores"]["b"]["total"]
    return dict(generated=left["exact"] and right["exact"],
                separation=diff(left) - diff(right),
                **{m: compare(left, right, m) for m in ("total", "mean", "adjusted_total", "adjusted_mean")})


def summarize(raw):
    return {key: pair_stats(*rows) for key, rows in raw.items()}
