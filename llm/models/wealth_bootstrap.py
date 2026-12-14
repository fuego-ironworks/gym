"""Percentile bootstrap for a synthetic job comparison and paired model scores."""

import argparse
from math import isfinite
from random import Random
from statistics import fmean, quantiles


def fictional_cohort():
    """One row per person, in (high prior wealth, degree, good job) order."""
    cells = [(True, True, 144, 180), (True, False, 16, 20),
             (False, True, 4, 20), (False, False, 36, 180)]
    return [(wealthy, degree, person < jobs)
            for wealthy, degree, jobs, people in cells for person in range(people)]


def _gaps(rows):
    counts = [[0, 0], [0, 0]]
    jobs = [[0, 0], [0, 0]]
    for wealthy, degree, job in rows:
        counts[wealthy][degree] += 1
        jobs[wealthy][degree] += job
    if any(0 in group for group in counts):
        raise ValueError("empty wealth/degree cell, cannot standardize")

    def risk(degree):
        return sum(group[degree] for group in jobs) / sum(group[degree] for group in counts)

    adjusted = sum(sum(group) / len(rows) * (placed[1] / group[1] - placed[0] / group[0])
                   for group, placed in zip(counts, jobs))
    return risk(1) - risk(0), adjusted


def _samples(units, draws, seed):
    if draws < 2:
        raise ValueError("need at least two resamples")
    rng = Random(seed)
    for _ in range(draws):
        yield rng.choices(units, k=len(units))


def _interval(point, replicates):
    cutoffs = quantiles(replicates, n=40, method="inclusive")
    return point, cutoffs[0], cutoffs[-1]


def intervals(rows, draws=5000, seed=42):
    """Degree minus no-degree risk gaps, as (estimate, 2.5%, 97.5%) in probability units.

    Assume independent people. Each replicate uses its own wealth mix for both
    degree groups. Refuse an undefined estimate, including in any resample.
    """
    rows = list(rows)
    if any(type(v) not in (bool, int) or v not in (0, 1) for row in rows for v in row):
        raise ValueError("expected binary wealth, degree and job indicators")
    raw, adjusted = _gaps(rows)
    raw_draws, adjusted_draws = [], []
    for number, sample in enumerate(_samples(rows, draws, seed), 1):
        try:
            raw_gap, adjusted_gap = _gaps(sample)
        except ValueError as error:
            raise ValueError(f"resample {number}: {error}") from error
        raw_draws.append(raw_gap)
        adjusted_draws.append(adjusted_gap)
    return {"raw": _interval(raw, raw_draws), "adjusted": _interval(adjusted, adjusted_draws)}


def paired_interval(pairs, draws=5000, seed=42):
    """Mean score change and 95% limits, one (before, after) pair per independent scenario.

    Average all wordings within each scenario first. Resample entire paired
    differences so each scenario has equal weight and both scores stay together.
    """
    differences = [after - before for before, after in pairs]
    if len(differences) < 2 or not all(map(isfinite, differences)):
        raise ValueError("need at least two finite paired differences")
    return _interval(fmean(differences), map(fmean, _samples(differences, draws, seed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    estimates = intervals(fictional_cohort(), args.draws, args.seed)
    print("cohort\testimator\tdraws\tseed\tgap_pp\tlow95_pp\thigh95_pp")
    for name, values in estimates.items():
        print("fictional", name, args.draws, args.seed, *(f"{100*x:.4f}" for x in values), sep="\t")
