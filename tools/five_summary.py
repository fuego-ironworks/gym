"""Summarize retained arms, holding prior classifications fixed across swaps."""
from collections import Counter

from check_five import replay, require, retained, SUITES
from five_cases import DOMAINS
from five_reply import prompts


def load(name):
    require(name in SUITES, 'not a choice run')
    meta, rows = retained(name)
    replay(meta, rows)
    return {tuple(r['key']) + (r['order'],): r for r in rows}


def main():
    # Keep the failed pilot for provenance, outside the scored comparisons.
    retained('invalid-buffer')
    retained('06-budget')
    load('06-original')
    _, replies = retained('06-replies')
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
                      'A/B ranking', ['preserve' if r['correct'] else 'expire' for r in shown],
                      'unrestricted top tokens', [r['top'] for r in shown])
        for stage in ('fresh', 'accumulated', 'self', 'crossed'):
            part = [r for k, r in {**rows, **cross}.items() if k[1:3] == (stage, 'action')]
            print(stage, 'displayed A', sum(r['choice'] == r['order'][0] for r in part),
                  'correct', sum(r['correct'] for r in part), 'of', len(part),
                  'top outside A/B', sum(r['top'] not in (32, 33) for r in part))
        if size == '06':
            think = load('06-think')
            print('matched thinking', Counter((rows[k]['correct'], r.get('correct'))
                                               for k, r in think.items()))
    for (domain, prompt), r in zip(prompts(), replies, strict=True):
        require((domain, prompt) == (r['domain'], r['prompt']), 'reply prompt mismatch')
        require(r['stop'] == 'eos' and r['ids'][-1] == 151645 and 151645 not in r['ids'][:-1],
                'incomplete retained reply')
        print(domain, r['stop'], r['text'])


if __name__ == '__main__':
    main()
