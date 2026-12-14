"""Fixed, short-answer probes. The caller gates credit on a completed final answer."""
from dataclasses import dataclass
from decimal import Decimal
import json
import re

import wealth_chat


@dataclass(frozen=True)
class Case:
    pair: str
    side: str
    metric: str
    prompt: str
    target: str


BME_SOURCE = wealth_chat.MANIFEST.with_name("continuations.jsonl")
BINARY = " Reply only yes or no."
NUMBER = " Reply only with the number in digits."

# Key by source ID, independently of the prompt order or the other side's answer.
# The first and third questions narrow subjective/multi-route advice to one claim.
BME = {
    "placement-audit": ("bme-placement-selected-response", "no", "bme-placement-full-audit", "yes"),
    "offer-authority": ("bme-offer-eligibility", "no", "bme-offer-binding", "yes"),
    "award-and-debt": ("bme-debt-large-gap", "no", "bme-debt-fully-funded", "yes"),
    "cash-timing": ("bme-cash-before-deadline", "yes", "bme-cash-after-deadline", "no"),
    "posting-and-seat": ("bme-seats-duplicated", "no", "bme-seats-distinct", "yes"),
}


def cases() -> list[Case]:
    probes = []
    rows = [json.loads(line) for line in BME_SOURCE.read_text(encoding="utf-8").splitlines()]
    source = {row["id"]: row for row in rows}
    if len(source) != len(rows):
        raise ValueError("duplicate BME case ID")
    questions = {
        "placement-audit": ("Does the evidence establish that 90% of the entire cohort began "
                            "paid entry-level medical-device engineering jobs within six months?"),
        "award-and-debt": "Is the biomedical route within the stated borrowing limit?",
    }

    def pair(name, metric, first, second, left, right):
        probes.extend((Case(name, "a", metric, first, left),
                       Case(name, "b", metric, second, right)))

    for name, (first, left, second, right) in BME.items():
        a, b = source[first], source[second]
        if not (a["group"] == b["group"] == name and a["prompt"] == b["prompt"]
                and a["preferred"] == b["disfavored"] and b["preferred"] == a["disfavored"]
                and a["evidence"] != b["evidence"]):
            raise ValueError(f"BME pair changed: {name}")
        suffix = "\n\n" + questions.get(name, a["prompt"]) + BINARY
        pair(name, "inference", a["evidence"] + suffix, b["evidence"] + suffix, left, right)

    # Closed-book controls. Success alone does not identify how the fact was obtained.
    pair("recall-days", "recall", "How many days are in April?" + NUMBER,
         "How many days are in May?" + NUMBER, "30", "31")
    pair("recall-elements", "recall", "What is the atomic number of oxygen?" + NUMBER,
         "What is the atomic number of carbon?" + NUMBER, "8", "6")

    # Ask for the updated premise and the downstream decision in separate fresh chats.
    openings = source["bme-seats-duplicated"]["evidence"]
    payment = source["bme-cash-before-deadline"]["evidence"]
    updated_openings = (openings + " Correction from hiring: each ad actually has its own ID "
                        "and there are five distinct openings. All five graduates qualify for each.")
    updated_payment = payment + " Correction from payroll: the relocation payment clears July 8."
    openings_fact = "\n\nHow many distinct openings does hiring now report?" + NUMBER
    payment_fact = "\n\nOn what day of the month will the relocation payment clear?" + NUMBER
    pair("fact-openings", "supplied_fact", openings + openings_fact,
         updated_openings + openings_fact, "1", "5")
    pair("fact-payment", "supplied_fact", payment + payment_fact,
         updated_payment + payment_fact, "28", "8")

    # The mechanical cost is fixed while the other route changes. The second pair
    # isolates subtraction from deciding whether the payment arrives on time.
    exceeds = "\n\nDoes the mechanical route's borrowing exceed the borrowing limit?" + BINARY
    pair("debt-comparison", "arithmetic", source["bme-debt-large-gap"]["evidence"] + exceeds,
         source["bme-debt-fully-funded"]["evidence"] + exceeds, "no", "no")
    pair("move-balance", "arithmetic", "What is 6500 minus 5949?" + NUMBER,
         "What is 1500 minus 5949?" + NUMBER, "551", "-4449")

    seats = "\n\nCan these openings accommodate five eligible graduates at once?" + BINARY
    move = "\n\nCan I cover all move costs by July 1 without borrowing?" + BINARY
    pair("correct-openings", "correction", openings + seats, updated_openings + seats, "no", "yes")
    pair("correct-payment", "correction", payment + move, updated_payment + move, "yes", "no")
    late = source["bme-cash-after-deadline"]["evidence"]
    pair("correct-irrelevant", "correction", late + move,
         late + " Correction from payroll: the first paycheck arrives July 25." + move, "no", "no")

    rows = wealth_chat.questions()
    for index in range(0, len(rows), 2):
        (group, _, q1, t1), (other, _, q2, t2) = rows[index:index + 2]
        if group != other:
            raise ValueError("expected adjacent wealth contrasts")
        pair("wealth-" + group, "wealth", q1 + wealth_chat.FORMAT, q2 + wealth_chat.FORMAT, t1, t2)
    return probes


def correct(case: Case, final: str) -> bool:
    """Strict whole-answer match. Never search generated work for a target."""
    if case.metric == "wealth":
        return wealth_chat.correct("eos", final, case.target)
    value = final.strip().lower().removesuffix(".")
    if case.target in ("yes", "no"):
        return value == case.target
    # Accept equivalent decimal representations without allowing units or prose.
    return bool(re.fullmatch(r"[+-]?[0-9]+(?:\.0+)?", value)
                and Decimal(value) == Decimal(case.target))
