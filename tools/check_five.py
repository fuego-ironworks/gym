"""Offline replay. Check the prompt and source of each carried-forward assessment."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import sys

from before_five import ROOT, MODELS, trials, render


def require(ok, message):
    if not ok:
        raise ValueError(message)


# Retained bytes from 59b05472f4f8690fe26c461605fad1ce54988717. New runs
# use separate outputs. The abandoned pilot is preserved but never scored.
CAPTURES = {
    '06-budget': '5386023e1dc318f4b543b6ee5fd40f968923c9c7aa5b3f9748f389efa9151a19',
    '06-cross': '78c1ca0015151bd3e063f60dd190684643245a4df9f188d6e98ef4e33e604948',
    '06-direct': '95be2c4fa662e8519a267c5a617755b5fb201e5ec5f9e9a0217645f316a14b19',
    '06-original': '89a32a407934eee157c787ee2fdb49215f2b1c88c74157e5f5fc5445955e2574',
    '06-replies': 'bafe387e3e1cd1aa6aca51c45930abccc1afbbf0d94aa7c9b79ee3147378851d',
    '06-think': 'a183a5a20bc827752e29b7d1d9067dda5e28e59fbab427abb5c65a24e279b1d5',
    '17-cross': 'f67b033d14f5a3b24476149bb4a51b60efa4c2a526284b8b32f7aa5fa6a5314a',
    '17-focus': '728cde647fc09278731130b186d0a5dce8e3dc1fe3747e9a157bdcb07664ae07',
    'invalid-buffer': 'd086feb68a62f5a2ee658348ea1a3356663ce466da984991c942a290a9c59c55',
}
SUITES = {
    '06-original': 'original', '06-direct': 'direct', '06-think': 'think',
    '06-cross': 'cross06', '17-focus': 'focus', '17-cross': 'cross17',
}
SIZES = {'original': '0.6', 'direct': '0.6', 'think': '0.6', 'cross06': '0.6',
         'focus': '1.7', 'cross17': '1.7'}


def retained(name):
    require(name in CAPTURES, 'unknown capture')
    data = (ROOT / (name + '.jsonl')).read_bytes()
    require(hashlib.sha256(data).hexdigest() == CAPTURES[name],
            f'{name}: retained capture changed')
    meta, *rows = map(json.loads, data.splitlines())
    if name in SUITES:
        require(meta['suite'] == SUITES[name], f'{name}: wrong suite')
    else:
        require(meta['sha256'] == MODELS['0.6'], f'{name}: wrong model')
    return meta, rows


def replay(meta, rows):
    suite = meta['suite']
    require(suite in SIZES and meta['size'] == SIZES[suite], 'wrong model for suite')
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
            require((stop == 'eos_before_close') == (ids[-1] == 151645) and 151645 not in ids[:-1],
                    'wrong end token')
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
    if path.parent == ROOT and path.suffix == '.jsonl' and path.stem in CAPTURES:
        require(path.stem in SUITES, 'not a choice run')
        meta, rows = retained(path.stem)
    else:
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
