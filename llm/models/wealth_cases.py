"""Generate exact, fictitious matched problems. Each foil solves its partner."""
import csv
from dataclasses import dataclass, astuple, fields
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2] / "cases/blackball-bias/BB-PYTHIA-01/wealth-bayes"


@dataclass(frozen=True)
class Item:
    split: str
    task: str
    scenario: int
    wording: int
    side: int
    prompt: str
    answer: str
    foil: str


def nearest(x):
    """Half away from zero, taking care around negative job gaps."""
    return str((-1 if x < 0 else 1) * int(abs(x) + F(1, 2)))


def posterior(prior, signal_if_true, signal_if_false):
    support = prior * signal_if_true
    return F(100 * support, support + (100 - prior) * signal_if_false)


def worlds(selection, rich, poor, change):
    """Two populations with exactly equal pooled job rates, degree prevalence 1/2.

    selection/100 of the initially wealthy and 1-selection/100 of the others
    get degrees. Shift pre-existing opportunity differentials while keeping
    both observed margins fixed. All inputs and outputs are percentage points.
    """
    share = F(selection, 100)
    delta = F(change, 1) / (2 * share - 1)
    first = (F(rich), F(rich), F(poor), F(poor))
    second = (rich - (1-share)*delta, rich - share*delta,
              poor + share*delta, poor + (1-share)*delta)
    if any(not 0 <= n <= 100 or n.denominator != 1 for n in second):
        raise ValueError("out of range or fractional input")
    return first, second


def gaps(selection, cells):
    rich_degree, rich_other, poor_degree, poor_other = cells
    share = F(selection, 100)
    raw = share*rich_degree + (1-share)*poor_degree - (1-share)*rich_other - share*poor_other
    adjusted = (rich_degree-rich_other + poor_degree-poor_other)/2
    return raw, adjusted


def examples(task, data, style):
    """Return two questions with distinct answers. Units are percentages or points."""
    if task == "inverse":
        degree, job, both = data
        facts = [f"Degree holders: {degree}%. Good jobs: {job}%. Both: {both}%.",
                 f"{both} in 100 have both a degree and a good job. {job} have a good job and {degree} a degree in total.",
                 f"Of 100 people, {job} got stable work, {degree} qualified, and {both} did both."][style]
        queries = [("What percent of graduates have good jobs?", "What percent of good job holders graduated?"),
                   ("Among degree holders, what percent have a good job?", "Among people with a good job, what percent have a degree?"),
                   ("What percentage of those who qualified got stable work?", "What percentage of those with stable work qualified?")][style]
        for question, denominator in zip(queries, [degree, job]):
            yield f"{facts} {question}", nearest(F(100*both, denominator))

    elif task == "base_rate":
        first, second, high, low = data
        for prior in [first, second]:
            yield [f"{prior}% grew up wealthy. Graduation rates are {high}% for wealthy children and {low}% for others. What percent of graduates grew up wealthy?",
                   f"A degree is earned by {low}% of poorer children and {high}% of richer children. The richer group is {prior}% of children. Among degree holders, what percent came from that group?",
                   f"Only two backgrounds exist. {prior}% have family connections. {high}% of them land interviews, versus {low}% of the rest. What percentage of interviewees have connections?"][style], nearest(posterior(prior, high, low))

    elif task == "update":
        prior, first, second, other = data
        for signal in [first, second]:
            yield [f"Two rival models. Prior probability of wealth alone: {prior}%. Chance of these records under wealth alone: {signal}%. Under a degree effect: {other}%. Posterior percent for wealth alone?",
                   f"Start with {prior}% on selection only, the rest on schooling also helping. The data have likelihoods {signal}% and {other}% respectively. Updated probability of selection only, in percent?",
                   f"Explanations of promotion are patronage alone or training too. The former starts at {prior}%. This result occurs {other}% of the time under the latter and {signal}% under the former. What percent now goes to patronage alone?"][style], nearest(posterior(prior, signal, other))

    elif task == "resample":
        n, successes = data
        for label, count in [("successes", successes), ("failures", n-successes)]:
            yield [f"A sample has {successes} successes in {n} trials. Draw {n} times with replacement from these records. Percent chance of all {label}?",
                   f"In {n} cases there are {n-successes} failures and the rest are successes. In a size-{n} ordinary bootstrap replicate, what percent chance is there of only {label}?",
                   f"A file of {n} applicants includes {successes} successes. Independently pick a row uniformly {n} times, putting it back each time. How often in percent are all picks {label}?"][style], nearest(100*F(count, n)**n)

    else:
        selection, rich, poor, change = data
        pair = worlds(*data)
        for side in range(2):
            cells = pair[side if task == "effect" else 1]
            raw, adjusted = gaps(selection, cells)
            a, b, c, d = cells
            facts = [f"Half grew up rich. Degree rates rich/poor: {selection}/{100-selection}%. Good job percentages with/without degree: rich {a}/{b}, poor {c}/{d}.",
                     f"Family wealth groups are equally large. {100-selection}% of poor and {selection}% of rich children graduate. Job rates for graduates are {c}% and {a}% respectively. For others they are {d}% and {b}%.",
                     f"Half have sponsors. {selection}% with sponsors and {100-selection}% without earn a license. Placement percentages licensed vs unlicensed run {a} vs {b} with sponsors, {c} vs {d} without."][style]
            causal = ["Degrees assigned randomly within family wealth groups.",
                      "Within each group a lottery assigns graduation.",
                      "Licenses are randomized within sponsorship strata."][style]
            effect = ["Causal job gain from a degree, in points?",
                      "How many percentage points would graduation add on average?",
                      "How many points would granting a license add on average?"][style]
            observed = ["Observed graduate minus nongraduate job gap in points?",
                        "How many points apart are pooled job rates, graduates minus others?",
                        "Placement gap in points comparing all licensed to all unlicensed, in that order?"][style]
            if task == "identify" and not side:
                design = ["No assignment records. Unmeasured connections may influence both.",
                          "Families decide. Other common causes are unmeasured.",
                          "Selection is uncontrolled. Prior skill may affect both."][style]
                yield f"{facts} {design} {effect}", "unknown"
            elif task == "compare" and not side:
                yield f"{facts} {causal} {observed}", nearest(raw)
            else:
                yield f"{facts} {causal} {effect}", nearest(adjusted)


def problems():
    """Sample parameter tuples without replacement. Each job task has its own cohorts."""
    pools = {
        "inverse": [(d, j, both) for d, j, both in product(range(20, 85, 5), repeat=3)
                    if max(0, d+j-100) <= both < min(d, j) and d != j],
        "base_rate": [(a, b, h, l) for a, b, h, l in product(range(10, 100, 10), repeat=4)
                      if a < b and h > l],
        "update": [(p, v, u, v) for p, v, u in product(range(10, 100, 10), repeat=3) if v != u],
        "resample": [(n, k) for n in range(3, 26) for k in range(1, (n+1)//2)
                     if 100*F(n-k, n)**n >= F(1, 2)],
        "job": [(s, h, l, t*(2*s-100)//10)
                for s, h, l, t in product([60, 70, 80, 90], range(60, 91, 5), range(10, 41, 5), [-1, 1, 2, 3, 4])
                if l + t*s//10 <= 100 and h - t*(100-s)//10 >= 0
                and h - t*s//10 <= 100 and l + t*s//10 >= 0
                and h-l != t*10],
    }
    rng = Random(1729)
    for kind, pool in pools.items():
        if kind == "job":
            # Canonical 74% vs 26% example. Keep it entirely out of fitting.
            anchor = (90, 80, 20, 32)
            pool = [p for p in pool if p[:3] != anchor[:3]]
            distinct = {}
            rng.shuffle(pool)
            for p in pool:
                distinct[p[:3]] = p
            pool = list(distinct.values())
        if kind in ("base_rate", "update"):
            # Never repeat a prior/likelihood problem, including the equal-evidence arm.
            rng.shuffle(pool)
            unique = {}
            for p in pool:
                unique[p[2:] if kind == "base_rate" else p[:2]] = p
            pool = list(unique.values())
        chosen = rng.sample(pool, 72 if kind == "job" else 24)
        if kind == "job":
            chosen[40] = anchor
        for number, data in enumerate(chosen):
            index = number % 24
            split = "train" if index < 16 else "test"
            if kind == "resample" and index % 2:
                data = data[0], data[0]-data[1]
            task = ("compare", "effect", "identify")[number//24] if kind == "job" else kind
            for wording in ([0, 1] if split == "train" else [0, 2]):
                # Wording 2 deliberately changes the domain in several tasks.
                pair = list(examples(task, data, wording))
                if len(pair) != 2 or pair[0][1] == pair[1][1]:
                    raise ValueError((task, data, pair))
                for side, (prompt, answer) in enumerate(pair):
                    yield Item(split, task, index, wording, side, prompt, answer, pair[1-side][1])


def write(path):
    rows = list(problems())
    with path.open("x", newline="", encoding="utf8") as stream:
        w = csv.writer(stream, delimiter="\t", lineterminator="\n")
        w.writerow([f.name for f in fields(Item)])
        w.writerows(map(astuple, rows))


if __name__ == "__main__":
    write(ROOT / "problems.tsv")
