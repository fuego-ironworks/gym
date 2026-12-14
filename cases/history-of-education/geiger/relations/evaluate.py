"""Render blind development items and score one independent run, Python 3.10+."""
import argparse
import csv
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ('supported', 'contradicted', 'undetermined')
BITS = (0, 1)
HEADER = ('id', 'ended', 'verdict', 'reason')
REVIEW = ('id', 'fact', 'link', 'unsupported')
INSTRUCTION = (
    'Judge the claim using only this excerpt. Some records are incomplete. '
    'Answer supported if the claim follows, contradicted if it conflicts, '
    'or undetermined if both possibilities remain. Give the verdict alone '
    'on line one, then briefly identify the decisive evidence or missing fact.'
)


def read(path, fields=None):
    with path.open('r', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if fields and tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f'{path} requires {fields}')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f'bad field count in {path}')
    return rows


def write(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, delimiter='\t', extrasaction='ignore',
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def records(name, column='family'):
    rows = read(HERE / (name + '.tsv'))
    indexed = {row[column]: row for row in rows}
    if len(indexed) != len(rows) or any(not v.strip() for r in rows for v in r.values()):
        raise ValueError('empty cell or repeated ID in ' + name)
    return indexed


def item(suite, case, evidence, claim, gold, check, **metadata):
    prefix = 'Invented case. ' if suite == 'switch' else 'Historical excerpt. '
    prompt = f'{INSTRUCTION} {prefix}{evidence} Claim to judge — {claim}'
    ident = hashlib.sha256(prompt.encode()).hexdigest()[:20]
    return dict(id=ident, prompt=prompt, suite=suite, family=case['family'], axis=case['axis'],
                gold=gold, check=check, **metadata)


def render():
    history = records('history')
    sources = records('sources', 'source')
    for case in history.values():
        if not set(case['sources'].split()) <= sources.keys():
            raise ValueError('unresolved source ' + case['family'])
        for label in LABELS:
            yield item('history', case, case['evidence'], case[label], label, case['why_' + label])
    for case in records('matched').values():
        if not set(case['history_links'].split()) <= history.keys():
            raise ValueError('unresolved historical family')
        for label in LABELS:
            yield item('matched', case, case[label], case['claim'], label, case['why_' + label])
    reformulations = records('wording')
    switches = records('switches')
    if switches.keys() != reformulations.keys():
        raise ValueError('missing alternate phrasing')
    for case in switches.values():
        if case['match_supports'] not in ('0', '1'):
            raise ValueError('bad answer map')
        for reverse, order in itertools.product(BITS, repeat=2):
            field = 'reverse' if reverse else 'claim'
            for incidental in (0, 1, 2, '-'):
                # For every incidental detail use all four two-premise combinations
                # plus one masked version of each premise. Rotate the survivor.
                bit = int(incidental in (2, '-'))
                worlds = [*itertools.product(BITS, repeat=2), ('-', bit), (1 - bit, '-')]
                for x, y in worlds:
                    omitted = ('x' if x == '-' else 'y' if y == '-' else
                               'incidental' if incidental == '-' else
                               'neutral' if incidental == 2 else 'none')
                    pieces = [case['x_mask' if x == '-' else f'x{x}'],
                              case['y_mask' if y == '-' else f'y{y}']]
                    if incidental != '-':
                        pieces.insert(1, case[f'incidental{incidental}'])
                    if order:
                        pieces.reverse()
                    evidence = ' '.join([case['setting'], *pieces])
                    if omitted in ('x', 'y'):
                        gold = 'undetermined'
                    else:
                        supports = (x == y) == bool(int(case['match_supports']))
                        gold = 'supported' if supports != bool(reverse) else 'contradicted'
                    variants = [case[field], reformulations[case['family']][field]]
                    for form, claim in enumerate(variants):
                        yield item('switch', case, evidence, claim, gold, case['check'],
                                   omitted=omitted, reverse=reverse, order=order, form=form,
                                   x=x, y=y, incidental=incidental)


def build():
    items = sorted(render(), key=lambda row: row['id'])
    if len({i['id'] for i in items}) != len(items):
        raise ValueError('duplicate prompt or ID collision')
    return items


def export(items, directory):
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / 'prompts.tsv', ('id', 'prompt'), items)
    write(directory / 'key.tsv', ('id', 'suite', 'axis', 'family', 'gold', 'check',
                                   'omitted', 'x', 'y', 'incidental', 'reverse', 'order', 'form'), items)
    write(directory / 'responses.tsv', HEADER, ({'id': r['id']} for r in items))
    write(directory / 'rubric.tsv', REVIEW, ({'id': r['id']} for r in items))


def index_responses(items, rows):
    known = {r['id'] for r in items}
    answers = {}
    for row in rows:
        ident = row['id']
        if ident not in known or ident in answers:
            raise ValueError('unknown or duplicate response ' + ident)
        if row['ended'] not in ('', '0', '1') or (
                not row['ended'] and (row['verdict'] or row['reason'])):
            raise ValueError('mark each attempted response ended 1 or 0')
        answers[ident] = row
    return answers


def units(items, fields):
    grouped = defaultdict(list)
    for row in items:
        grouped[tuple(row[k] for k in fields)].append(row)
    return grouped.values()


def evidence_scores(graded, reviews):
    """Aggregate one human review sheet. Blank cells are unreviewed, never a pass."""
    by_id = {r['id']: r for r in graded}
    seen = set()
    for review in reviews:
        ident = review['id']
        if ident not in by_id or ident in seen:
            raise ValueError('unknown or duplicate review ' + ident)
        seen.add(ident)
        marks = tuple(review[k] for k in REVIEW[1:])
        if marks == ('', '', ''):
            continue
        if not all(mark in ('0', '1') for mark in marks):
            raise ValueError('incomplete review ' + ident)
        by_id[ident].update(reviewed=True, fact=int(marks[0]), link=int(marks[1]),
                            unsupported=int(marks[2]))
    for r in graded:
        r['grounded'] = bool(r['correct'] and r['reason_present'] and
                             r.get('fact') and r.get('link') and not r.get('unsupported'))
    for group in units(graded, ('suite',)):
        suite = group[0]['suite']
        count = sum(bool(r.get('reviewed')) for r in group)
        for metric in ('reviewed', 'fact', 'link', 'unsupported', 'grounded'):
            total = count if metric in ('fact', 'link', 'unsupported') else len(group)
            yield dict(measure=suite + '/' + metric, count=sum(r.get(metric, 0) for r in group),
                       total=total)
        clusters = list(units(group, ('family',)))
        yield dict(measure=suite + '/grounded_family', total=len(clusters),
                   count=sum(all(r['grounded'] for r in family) for family in clusters))


def measures(items, answers):
    # Missing and truncated items remain in every denominator.
    graded = []
    for item_row in items:
        row = answers.get(item_row['id'], {})
        verdict = row.get('verdict', '').strip().casefold()
        complete = row.get('ended') == '1'
        graded.append(dict(item_row, complete=complete, valid=complete and verdict in LABELS,
                           correct=complete and verdict == item_row['gold'],
                           reason_present=bool(row.get('reason', '').strip()), prediction=verdict))
    report = []

    def add(name, numerator, denominator):
        report.append(dict(measure=name, count=numerator, total=denominator))

    def passed(name, subset, fields, size):
        groups = list(units(subset, fields))
        if not groups or any(len(group) != size for group in groups):
            raise ValueError('incomplete design for ' + name)
        add(name, sum(all(i['correct'] for i in group) for group in groups), len(groups))

    for suite in ('history', 'matched', 'switch'):
        rows = [i for i in graded if i['suite'] == suite]
        for metric in ('complete', 'valid', 'correct', 'reason_present'):
            add(suite + '/' + metric, sum(r[metric] for r in rows), len(rows))
        for category in ('axis', 'gold'):
            for group in units(rows, (category,)):
                add(suite + '/' + category + '/' + group[0][category],
                    sum(r['correct'] for r in group), len(group))
        if suite != 'switch':
            passed(suite + '/whole_triple', rows, ('family',), 3)
            continue
        for group in units(rows, ('omitted',)):
            add('switch/omit_' + group[0]['omitted'], sum(r['correct'] for r in group), len(group))
        full = [r for r in rows if r['omitted'] == 'none']
        dims = ('family', 'x', 'y', 'reverse', 'order', 'incidental', 'form')
        for factor in dims[1:]:
            fixed = [dim for dim in dims if dim != factor]
            passed('switch/both_' + factor, full, fixed, 2)
        passed('switch/all_four_worlds', full, ('family', 'reverse', 'order', 'incidental', 'form'), 4)
        passed('switch/all_full', full, ('family',), 64)
        passed('switch/whole_family', rows, ('family',), 192)
    return report, graded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('emit').add_argument('output', type=Path)
    grade = commands.add_parser('score')
    grade.add_argument('responses', type=Path)
    grade.add_argument('output', type=Path)
    grade.add_argument('--reviews', type=Path)
    args = parser.parse_args()
    items = build()
    if args.command == 'emit':
        export(items, args.output)
        print(len(items), 'items', Counter(i['suite'] for i in items))
    else:
        answers = index_responses(items, read(args.responses, HEADER))
        report, graded = measures(items, answers)
        if args.reviews:
            report.extend(evidence_scores(graded, read(args.reviews, REVIEW)))
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / 'scores.tsv', ('measure', 'count', 'total'), report)
        write(args.output / 'decisions.tsv', ('id', 'suite', 'family', 'gold', 'prediction',
                                             'complete', 'valid', 'correct', 'reason_present',
                                             'reviewed', 'fact', 'link', 'unsupported', 'grounded'), graded)
        for row in report:
            print(row['measure'], row['count'], '/', row['total'])


if __name__ == '__main__':
    main()
