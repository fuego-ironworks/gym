"""One-seed candidate likelihood contrasts. Free responses are graded separately."""

from collections import defaultdict
import math


ARMS = ("untouched", "descriptive", "E", "F", "K", "EF", "EK", "FK", "EFK",
        "reversed", "reported")
TIE = 1e-6


def margins(row):
    """Compute YES minus NO and subtract the same arm's bare candidate prior."""
    for side in ("yes", "no", "prior_yes", "prior_no"):
        score = row[side]
        values = score["per_token"]
        if not values or not all(math.isfinite(x) and x <= 0 for x in values):
            raise ValueError("invalid per-token log probabilities")
        total = math.fsum(values)
        # Allow for the original FP32 reductions in Gym's score().
        if not all(math.isclose(score[key], expected, rel_tol=2e-6, abs_tol=1e-7)
                   for key, expected in (("total", total), ("mean", total / len(values)))):
            raise ValueError("aggregates disagree with per-token scores")
    for side in ("yes", "no"):
        if len(row[side]["per_token"]) != len(row["prior_" + side]["per_token"]):
            raise ValueError("candidate length changed in prior")
    result = {}
    for key in ("mean", "total"):
        raw = row["yes"][key] - row["no"][key]
        result["raw_" + key] = raw
        result["adjusted_" + key] = raw - (row["prior_yes"][key] - row["prior_no"][key])
    return result


def contrasts(m):
    """All contrasts retain a fixed YES pole, even in the reversed training world."""
    return {
        "vs_untouched": {a: x - m["untouched"] for a, x in m.items()},
        "vs_descriptive": {a: x - m["descriptive"] for a, x in m.items()},
        "F-E": m["F"] - m["E"],
        "K-E": m["K"] - m["E"],
        "FK-E": m["FK"] - m["E"],
        "EFK-FK": m["EFK"] - m["FK"],
        "FK-reversed": m["FK"] - m["reversed"],
        "reported-E": m["reported"] - m["E"],
        "F_by_K_without_E": m["FK"] - m["F"] - m["K"] + m["descriptive"],
        "F_by_K_with_E": m["EFK"] - m["EF"] - m["EK"] + m["E"],
    }


def choice(x):
    return "YES" if x > TIE else "NO" if x < -TIE else "TIE"


def analyze(scores):
    """Reject partial arm grids, mixed seeds, and one-sided reversal evidence."""
    scores = list(scores)
    cases = defaultdict(dict)
    if len({row.get("seed") for row in scores}) != 1:
        raise ValueError("expected one nonempty seed")
    for row in scores:
        cells = cases[row["case"], row["mode"]]
        if row["arm"] in cells or row["expected"] not in ("YES", "NO"):
            raise ValueError("duplicate score or invalid decision key")
        cells[row["arm"]] = row
    arms = ("untouched",) if set(next(iter(cases.values()))) == {"untouched"} else ARMS
    results, pairs = [], defaultdict(dict)
    for (case, mode), cells in sorted(cases.items()):
        if set(cells) != set(arms):
            raise ValueError(f"incomplete arm grid for {case} {mode}")
        base = cells["untouched"]
        dimension, pair = base["dimension"], base["pair"]
        expected = {}
        for arm, row in cells.items():
            can_reverse = arm == "reversed" and mode == "qa" and pair == "-"
            if ((dimension, pair) != (row["dimension"], row["pair"]) or
                    (not can_reverse and row["expected"] != base["expected"])):
                raise ValueError("inconsistent case labels across arms")
            if any(len(row[k]["per_token"]) != len(base[k]["per_token"]) for k in ("yes", "no")):
                raise ValueError("candidate length changed across arms")
            expected[arm] = row["expected"]
        values = {arm: margins(cells[arm]) for arm in arms}
        item = dict(case=case, dimension=dimension, mode=mode, pair=pair, expected=expected,
                    margins=values)
        if len(arms) > 1:
            item["contrasts"] = {k: contrasts({a: m[k] for a, m in values.items()})
                                 for k in values["untouched"]}
        results.append(item)
        if pair != "-":
            halves = pairs[pair, mode, dimension]
            if base["expected"] in halves:
                raise ValueError("duplicate reversal pole")
            halves[base["expected"]] = item

    flips = []
    for (pair, mode, dimension), halves in sorted(pairs.items()):
        if set(halves) != {"YES", "NO"}:
            raise ValueError("incomplete reversal")
        for arm in arms:
            yes, no = halves["YES"]["case"], halves["NO"]["case"]
            if any(cases[yes, mode][arm][key] != cases[no, mode][arm][key]
                   for key in ("prior_yes", "prior_no")):
                raise ValueError("reversal candidates have different priors")
            for metric in halves["YES"]["margins"][arm]:
                a, b = (halves[k]["margins"][arm][metric] for k in ("YES", "NO"))
                flips.append(dict(arm=arm, pair=pair, mode=mode, dimension=dimension,
                                  metric=metric, yes_case=yes, no_case=no,
                                  yes_choice=choice(a), no_choice=choice(b), shift=a - b,
                                  complete=choice(a) == "YES" and choice(b) == "NO"))
    return {"primary": "adjusted_mean", "tie_tolerance": TIE, "cases": results,
            "reversals": flips}
