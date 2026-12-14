"""Small, deterministic adversaries. No language model or training service."""
import re
from collections import Counter, defaultdict

from evaluate import LABELS, build, units


def tokens(s):
    return set(re.findall(r'\w+', s.casefold()))


def majority(counts):
    return max(LABELS, key=lambda label: counts[label])


def claim(row):
    return row['prompt'].rsplit('Claim to judge — ', 1)[1]


def lookup(rows, features):
    stats = defaultdict(Counter)
    for row in rows:
        stats[features(row)][row['gold']] += 1
    return lambda row: majority(stats[features(row)])


def report(name, rows, predictions):
    correct = {r['id'] for r in rows if r['gold'] == predictions[r['id']]}
    groups = list(units(rows, ('family',)))
    passed = sum(all(r['id'] in correct for r in group) for group in groups)
    print(name, len(correct), '/', len(rows), 'whole groups', passed, '/', len(groups))


def held_out(rows):
    predictions = {}
    for family in units(rows, ('family',)):
        train = [(tokens(claim(r)), r['gold']) for r in rows if r['family'] != family[0]['family']]
        for query in family:
            q = tokens(claim(query))
            sims = [(len(q & t) / len(q | t), label) for t, label in train]
            best = max(score for score, _ in sims)
            predictions[query['id']] = majority(Counter(lab for score, lab in sims if score == best))
    return predictions


def main():
    items = build()
    for suite in ('history', 'matched', 'switch'):
        rows = [r for r in items if r['suite'] == suite]
        report(suite + ' always supported', rows, {r['id']: LABELS[0] for r in rows})
        if suite != 'switch':
            report(suite + ' claim words only, leave one triple out', rows, held_out(rows))
            continue
        train = [r for r in rows if r['order'] == 0]
        test = [r for r in rows if r['order'] == 1]
        guess = lookup(train, lambda r: (claim(r), len(r['prompt'])))
        predictions = {r['id']: guess(r) for r in test}
        report('switch LEAKED split by order, claim and character count', test, predictions)
        full = [r for r in test if r['omitted'] == 'none']
        blocks = list(units(full, ('family', 'form', 'reverse', 'incidental')))
        successes = sum(all(predictions[r['id']] == r['gold'] for r in group) for group in blocks)
        print('LEAKED complete four-world blocks', successes, '/', len(blocks))
        print('LEAKED determinate versus missing', sum((r['gold'] == LABELS[2]) ==
              (predictions[r['id']] == LABELS[2]) for r in test), '/', len(test))
        predictions = {}
        for family in units(rows, ('family',)):
            model = lookup([r for r in rows if r['family'] != family[0]['family']],
                           lambda r: len(r['prompt']) // 25)
            predictions.update((r['id'], model(r)) for r in family)
        report('switch 25-character buckets, leave one family out', rows, predictions)


if __name__ == '__main__':
    main()
