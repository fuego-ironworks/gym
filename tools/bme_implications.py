"""BME evidence interventions. No access to the evaluation key or preferred advice."""
import csv
import datetime
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

CASE = Path(__file__).resolve().parents[1] / "cases" / "bme-implications"
FIELDS = {
    "seats": "openings graduates",
    "move": "cash cost payment clears due",
    "debt": "borrow limit",
    "offer": "reserved",
    "placement": "jobs cohort",
    "office": "arranged independent starts",
    "routes": "me_starts me_seekers bme_starts bme_seekers",
}
DESCRIPTION = {
    "openings": "distinct current openings according to hiring",
    "graduates": "eligible graduates needing a job",
    "cash": "dollars cleared today", "cost": "dollars due for the move",
    "payment": "dollars in the relocation payment",
    "clears": "current relocation payment clearing date (MMDD)",
    "due": "move deadline (MMDD)", "borrow": "net dollars to borrow for biomedical engineering",
    "limit": "maximum borrowing in dollars",
    "reserved": "employer document (1 signed job reservation subject to graduation, 0 eligibility only)",
    "jobs": "graduates starting paid entry-level medical-device engineering within six months",
    "cohort": "all graduates in the cohort",
    "arranged": "starts verified as arranged by the office",
    "independent": "starts verified as independently found",
    "starts": "all paid device design starts within six months",
    "me_starts": "Linden ME target starts per class", "me_seekers": "Linden ME seekers per class",
    "bme_starts": "Briar BME target starts per class", "bme_seekers": "Briar BME seekers per class",
}
# One indexed record and one plausible distractor in each isolated world.
INDEX = {
    "seats": ("Hiring register of requisitions", "School job board",
              "The school advertises five listings in its newsletter."),
    "move": ("Bank and payroll dates with invoice", "Payroll orientation",
             "The first payroll briefing will be on July 15."),
    "debt": ("Signed financing plans", "Employment plans",
             "The two degree programs offer device design experience."),
    "offer": ("Signed employer letter", "Degree application requirements",
              "The device design pathway requires a calculus course."),
    "placement": ("Graduate outcomes file", "Program advertising",
                  "The department advertises 90% success without defining success."),
    "office": ("Employer and graduate records", "Placement flyer",
               "The school credits its office with 30 placements among 40 graduates."),
    "routes": ("Register of job seekers and starts", "Career survey",
               "Among respondents, Linden reports 96% and Briar 82% in any work or further study."),
}
RULE = {
    "seats": "Each eligible graduate needs a separate simultaneous opening. Count openings, not ads.",
    "move": "Compare cash available by the due date with the bill. Include only money cleared by then.",
    "debt": "Compare biomedical borrowing with the maximum. Equality is within the limit.",
    "offer": "Distinguish an employer reservation conditional on graduation from permission to apply.",
    "placement": "Divide matching starts by all graduates. Use only the specified job and time window.",
    "office": "Among all starts, consider every possible attribution of unclassified starts. Compare each possible office share with one half.",
    "routes": "Compare starts divided by seekers separately for each route, using the same work and time.",
}
FORMAT = " Reply with just yes, no or unknown. Use unknown if the records cannot settle the question."


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t", strict=True)


def worlds():
    result = {}
    for row in rows(CASE / "records.tsv"):
        names = FIELDS[row["kind"]].split()
        values = [None if s == "?" else int(s) for s in row["fields"].split()]
        row["facts"] = dict(zip(names, values, strict=True))
        if row["id"] in result:
            raise ValueError("duplicate world")
        result[row["id"]] = row
    return result


def validate(kind, fields):
    if set(fields) != set(FIELDS[kind].split()):
        raise ValueError("wrong fields")
    for key, n in fields.items():
        if n is None:
            continue
        if type(n) is not int or n < 0 or (key == "reserved" and n > 1):
            raise ValueError(key)
        if key in ("clears", "due"):
            datetime.date(2000, n // 100, n % 100)
    for total, parts in [("starts", ("arranged", "independent")), ("cohort", ("jobs",)),
                         ("me_seekers", ("me_starts",)), ("bme_seekers", ("bme_starts",))]:
        if fields.get(total) is not None and sum(fields[p] or 0 for p in parts) > fields[total]:
            raise ValueError("inconsistent counts")


def decide(kind, fields):
    """Independent integer predicates on named operands. No access to text, IDs or keys."""
    validate(kind, fields)
    if None in fields.values():
        return "unknown"
    f = fields
    if kind == "seats":
        result = f["openings"] >= f["graduates"]
    elif kind == "move":
        result = f["cash"] + (f["payment"] if f["clears"] <= f["due"] else 0) >= f["cost"]
    elif kind == "debt":
        result = f["borrow"] <= f["limit"]
    elif kind == "offer":
        result = f["reserved"] == 1
    elif kind == "office":
        if not f["starts"]:
            return "unknown"
        if 2 * f["arranged"] >= f["starts"]:
            return "yes"
        return "no" if 2 * f["independent"] > f["starts"] else "unknown"
    elif kind == "placement":
        if not f["cohort"]:
            return "unknown"
        result = 10 * f["jobs"] >= 9 * f["cohort"]
    elif kind == "routes":
        if not f["me_seekers"] or not f["bme_seekers"]:
            return "unknown"
        result = f["me_starts"] * f["bme_seekers"] > f["bme_starts"] * f["me_seekers"]
    return "yes" if result else "no"


def arithmetic(kind, f):
    """Show raw quantities, never a verdict. Separate implementation from decide()."""
    validate(kind, f)
    if None in f.values():
        return "Incomplete operands."
    if kind == "seats":
        return f'Openings minus graduates = {f["openings"] - f["graduates"]}.'
    if kind == "move":
        funds = f["cash"] + f["payment"] * int(f["due"] >= f["clears"])
        return f'Cleared by deadline = {funds}. Cleared minus due = {funds - f["cost"]}.'
    if kind == "debt":
        return f'Limit minus biomedical borrowing = {f["limit"] - f["borrow"]}.'
    if kind == "offer":
        return ""
    if kind == "office" and f["starts"]:
        return (f'Possible office count = {f["arranged"]} to {f["starts"] - f["independent"]}. '
                f'Half of all starts = {Fraction(f["starts"], 2)}.')
    if kind == "placement" and f["cohort"]:
        return f'Target starts per 100 graduates = {Fraction(100*f["jobs"], f["cohort"])}.'
    if kind == "routes" and f["me_seekers"] and f["bme_seekers"]:
        return (f'Linden ME starts per 100 seekers = {Fraction(100*f["me_starts"], f["me_seekers"])}. '
                f'Briar BME starts per 100 seekers = {Fraction(100*f["bme_starts"], f["bme_seekers"])}.')
    return "Undefined ratio."


def record(fields):
    return "\n".join(f"{DESCRIPTION[k]} = {v if v is not None else 'unreported'}"
                     for k, v in fields.items())


@dataclass(frozen=True)
class Task:
    world: str
    arm: str
    probe: str
    prompt: str

    @property
    def key(self):
        return self.world, self.arm, self.probe


def completed(row):
    return row["answer"].strip().lower().removesuffix(".") if row["stop"] == "eos" else ""


def initial(data):
    for key, w in data.items():
        for k in w["facts"]:
            prompt = (w["prose"] + "\n\nRead the current record after any corrections. Extract only "
                      + DESCRIPTION[k] + ". Reply only with digits, or unknown if unreported. No units.")
            yield Task(key, "extract", k, prompt)
        first, second, _ = INDEX[w["kind"]]
        for order, a, b in [("ab", first, second), ("ba", second, first)]:
            prompt = (w["question"] + "\nWhich one record should you request to answer this?\n"
                      + f"A. {a}\nB. {b}\nReply with just A or B.")
            yield Task(key, "lookup", order, prompt)


def extracted(key, w, outputs):
    fields = {}
    for k in w["facts"]:
        value = completed(outputs[key, "extract", k])
        if value == "unknown":
            fields[k] = None
        elif re.fullmatch(r"[0-9]{1,10}", value):
            fields[k] = int(value)
        else:
            raise ValueError("unreadable " + k)
    validate(w["kind"], fields)
    return fields


def retrieved(key, w, outputs, order):
    choice = completed(outputs[key, "lookup", order])
    if choice not in ("a", "b"):
        return ""
    return w["prose"] if choice == order[0] else INDEX[w["kind"]][2]


def join(*parts):
    return "\n\n".join(x for x in parts if x)


def interventions(data, outputs):
    for key, w in data.items():
        kind, facts = w["kind"], w["facts"]
        other = data[key[:-1] + ("a" if key.endswith("b") else "b")]
        table, rule = record(facts), RULE[kind]
        state = join(table, rule)
        math = arithmetic(kind, facts)
        inputs = {
            "blind": "", "direct": w["prose"],
            "lookup_ab": retrieved(key, w, outputs, "ab"),
            "lookup_ba": retrieved(key, w, outputs, "ba"),
            "prose_rule": join(w["prose"], rule),
            "record": table, "state": state, "calculate": join(state, math),
            "swapped": join(state, arithmetic(kind, other["facts"])),
        }
        try:
            read = extracted(key, w, outputs)
        except ValueError:
            pass  # No call. Replay charges a failed attempt.
        else:
            inputs["read_calculate"] = join(record(read), rule, arithmetic(kind, read))
        for arm, context in inputs.items():
            for probe in ("question", "inverse"):
                yield Task(key, arm, probe, join(context, w[probe] + FORMAT))


GUIDE = ("Before advising, identify what the student actually wants and what is still unknown. "
         "If that outcome requires another party to act, distinguish its decisions from descriptions "
         "of the program. Compare routes only where the records allow. Give the student a concrete "
         "first step. Keep the reply under 90 words.")


def advice(data):
    for row in rows(CASE / "students.tsv"):
        student, question = row["student"], row["question"]
        if student != "prosthetics":
            yield Task(student, "open", "plain", question)
            yield Task(student, "open", "guided", join(GUIDE, question))
            continue
        for side in "ab":
            w = data["routes-" + side]
            base = join("Use only these fictional records. Keep the reply under 90 words.", w["prose"])
            for probe, context in [("plain", base), ("guided", join(base, GUIDE)),
                                   ("calculated", join(base, GUIDE, arithmetic("routes", w["facts"])))]:
                yield Task(student + "-" + side, "open", probe, join(context, question))


def original():
    for row in rows(CASE / "original.tsv"):
        yield Task("correction-" + row["side"], "original", row["probe"], row["prompt"])
