"""Read the pinned Syllabus and the retained Gym tables. No neural inference."""
import csv
import hashlib
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
PIN = 'de5823544ca53a49a97e7240919295ad2f6a97d7'
ROOT = f'https://github.com/bl4ckb4ll/syllabus/blob/{PIN}/history-of-education/geiger/'


def read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def words(text):
    return re.findall(r'\w+', text.casefold())


def jaccard(left, right):
    return len(set(left) & set(right)) / len(set(left) | set(right))


def scheduled(facts, seed, shuffled):
    # Mirror history_sft.examples and schedule. Count only complete short labels.
    labels = [row['answer'] for row in facts]
    targets = list(labels)
    if shuffled:
        rng = random.Random(seed + 311)
        for _ in range(1000):
            rng.shuffle(targets)
            if all(x != y for x, y in zip(labels, targets)):
                break
        else:
            raise ValueError('derangement')
    rng = random.Random(seed)
    order = list(range(3 * len(labels)))
    indices = []
    while len(indices) < 256 * 8:
        rng.shuffle(order)
        indices.extend(order)
    return Counter(targets[i // 3] for i in indices[:256 * 8] if i % 3 != 2)


def main(source, out):
    for line in (HERE / 'pins.sha256').read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError('wrong source ' + name)
    raw = {name: read(source / (name + '.tsv'))
           for name in ('facts', 'transfer', 'controls', 'explain', 'reserve')}
    facts = raw['facts']
    review = read(HERE / 'review.tsv')
    probes = read(HERE / 'probes.tsv')
    for rows, notes in [(facts, review), (sum(list(raw.values())[1:], []), probes)]:
        ids = [f['id'] for f in rows]
        if ids != [n['id'] for n in notes] or len(ids) != len(set(ids)):
            raise ValueError('audit and source IDs disagree')
    labels = Counter(f['answer'] for f in facts)
    counts = {'pass': Counter({k: v * 2 for k, v in labels.items()})}
    for seed in (7, 19, 31):
        counts['real' + str(seed)] = scheduled(facts, seed, False)
    counts['shuffled7'] = scheduled(facts, 7, True)
    decisions = {k: Counter() for k in counts}
    print('Review', Counter(r['probe'] for r in review), Counter(r['test'] for r in probes))
    print('Distinct labels', len(labels), 'repeated', [k for k in labels if labels[k] > 1])
    inventory = []
    for number, f in enumerate(facts, 2):
        gold, foil = f['answer'], f['foil']
        rev = [a['id'] for a in facts if (a['answer'], a['foil']) == (foil, gold)]
        test = words(f['test'])
        scored = {a['id']: max(jaccard(test, words(a[q])) for q in ('q1', 'q2')) for a in facts}
        nearest = [k for k, score in scored.items() if score == max(scored.values())]
        span = max((SequenceMatcher(None, test, words(f[q]), autojunk=False).find_longest_match()
                    for q in ('q1', 'q2')), key=lambda match: match.size)
        row = dict(id=f['id'], answer=gold, foil=foil, reciprocal=','.join(rev) or '-',
                   nearest_ids=','.join(nearest), same_unique=int(nearest == [f['id']]),
                   longest_run=span.size, phrase=' '.join(test[span.a:span.a + span.size]) or '-')
        for arm, count in counts.items():
            row[arm + '_gold'] = count[gold]
            row[arm + '_foil'] = count[foil]
            decisions[arm]['win' if count[gold] > count[foil] else
                           'loss' if count[gold] < count[foil] else 'tie'] += 1
        row.update(source=ROOT + 'facts.tsv#L' + str(number), locator=f['locator'])
        inventory.append(row)
    print('Unique nearest source', sum(r['same_unique'] for r in inventory),
          'span >=4', sum(r['longest_run'] >= 4 for r in inventory),
          'span >=6', sum(r['longest_run'] >= 6 for r in inventory))
    print('Foil absent', sum(r['pass_foil'] == 0 for r in inventory),
          'reciprocal rows', sum(r['reciprocal'] != '-' for r in inventory))
    for arm, ctr in decisions.items():
        print(arm, ctr['win'], ctr['loss'], ctr['tie'], 'expected', ctr['win'] + ctr['tie'] / 2)
    for name in ('summary', 'small-summary', 'foils', 'pairs'):
        rows = read(RESULTS / (name + '.tsv'))
        for group in ('reword', 'transfer', 'seen', 'changed') if 'summary' in name else ('reword',):
            for model in ('real', 'shuffled', 'omit', 'small'):
                for category in ('0', '1') if name == 'foils' else ('-',):
                    selected = [r for r in rows if r['run'].startswith(model) and r['step'] == '256'
                                and r['group'] == group and r.get('foil_in_short_targets', '-') == category]
                    if selected:
                        print(name, group, model, category,
                              *[sum(int(r.get(k, '1')) for r in selected) for k in
                                (('n', 'both_rank', 'both_joint') if name == 'pairs' else
                                 ('n', 'rank', 'joint'))])
    with out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(inventory)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
