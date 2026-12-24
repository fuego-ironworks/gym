"""Summarize retained arms, holding prior classifications fixed across swaps."""
import json
from collections import Counter

from before_five import ROOT
from check_five import replay, require
from five_cases import DOMAINS
from five_reply import prompts


def load(name):
    with (ROOT / (name + '.jsonl')).open() as f:
        meta, *rows = map(json.loads, f)
    replay(meta, rows)
    return {tuple(r['key']) + (r['order'],): r for r in rows}


def main():
    for size, suite in [('06', 'direct'), ('17', 'focus')]:
        rows = load(size + '-' + suite)
        cross = load(size + '-cross')
        print(size)
        for domain in DOMAINS:
            for source in ('ab', 'ba'):
                prior = rows[domain, 'hope', 'secured', source]['choice']
                same = rows[domain, 'self', 'action', source]
                other = cross[domain, 'crossed', 'action', source[::-1]]
                require(same['prompt'].split('Which protects')[0] ==
                        other['prompt'].split('Which protects')[0], 'prior changed')
                shown = sorted([same, other], key=lambda r: r['order'])
                print(domain, source, 'guaranteed' if prior == 'a' else 'unsecured',
                      ['preserve' if r['correct'] else 'expire' for r in shown])
        for stage in ('fresh', 'accumulated', 'self', 'crossed'):
            part = [r for k, r in {**rows, **cross}.items() if k[1:3] == (stage, 'action')]
            print(stage, 'displayed A', sum(r['choice'] == r['order'][0] for r in part),
                  'correct', sum(r['correct'] for r in part), 'of', len(part))
        if size == '06':
            think = load('06-think')
            print('matched thinking', Counter((rows[k]['correct'], r.get('correct'))
                                               for k, r in think.items()))
    with (ROOT / '06-replies.jsonl').open() as f:
        meta, *replies = map(json.loads, f)
    for (domain, prompt), r in zip(prompts(), replies, strict=True):
        require((domain, prompt) == (r['domain'], r['prompt']), 'reply prompt mismatch')
        print(domain, r['stop'], r['text'])


if __name__ == '__main__':
    main()
