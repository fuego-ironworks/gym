"""Offline replay. Check the prompt and source of each carried-forward assessment."""
from collections import Counter, defaultdict
import json
import math
import sys

from before_five import ROOT, MODELS, trials, render


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(meta, rows):
    suite = meta['suite']
    require(meta['sha256'] == MODELS[meta['size']] and meta['labels'] == [32, 33],
            'model identity or label mismatch')
    answers = {}
    expected = trials(suite, answers)
    pairs = defaultdict(dict)
    for row in rows:
        item = next(expected, None)
        require(item is not None, 'extra row')
        key, order, prompt, gold = item
        require((row['key'], row['order'], row['prompt'], row['gold']) ==
                (key, order, render(prompt, suite == 'think'), gold), 'prompt or key mismatch')
        identity = tuple(key) + (order,)
        require(order not in pairs[tuple(key)], 'duplicate')
        stop = row['stop']
        if suite == 'think':
            ids = row['generated']
            require(0 < len(ids) <= 96 and all(type(i) is int and i >= 0 for i in ids),
                    'invalid generation')
            require(stop in ('length', 'closed', 'eos_before_close'), 'bad stop')
            require((stop == 'closed') == (ids[-1] == 151668) and 151668 not in ids[:-1],
                    'wrong think stop')
            require(stop != 'length' or len(ids) == 96, 'short cutoff')
            if stop != 'closed':
                require(not {'correct', 'logits', 'choice', 'top'}.intersection(row), 'scored cutoff')
                pairs[tuple(key)][order] = None
                continue
        else:
            require(stop == 'direct', 'unexpected stop')
        a, b = row['logits']
        require(math.isfinite(a) and math.isfinite(b) and a != b, 'bad or tied logits')
        pick = order[int(b > a)]
        require(row['choice'] == pick and row['correct'] is (pick == gold), 'score mismatch')
        require(row['top'] not in meta['labels'] or row['top'] == meta['labels'][int(b > a)],
                'top token contradicts logits')
        answers[identity] = pick
        pairs[tuple(key)][order] = pick == gold
    require(next(expected, None) is None, 'missing rows')
    return pairs


def report(path):
    with path.open() as f:
        meta, *rows = map(json.loads, f)
    pairs = replay(meta, rows)
    summary = defaultdict(Counter)
    print(path.name, Counter(r['stop'] for r in rows))
    for key, orders in pairs.items():
        outcomes = list(orders.values())
        state = 'incomplete' if None in outcomes else ['wrong','split','right'][sum(outcomes)]
        summary[key[-1]][state] += 1
        summary['total'][state] += 1
        print('/'.join(key), ''.join('?' if v is None else '+' if v else '-'
                                    for v in (orders['ab'], orders['ba'])))
    for name, counts in sorted(summary.items()):
        print(name, dict(counts))
    scored = [r for r in rows if 'choice' in r]
    print('correct', sum(r['correct'] for r in scored), '/', len(scored),
          'top outside', sum(r['top'] not in meta['labels'] for r in scored),
          'picked A', sum(r['order'][0] == r['choice'] for r in scored))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        report(ROOT / arg)
