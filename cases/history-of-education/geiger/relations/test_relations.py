"""Executable checks on the design and scoring, independent of model availability."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import evaluate as ev


def independently_supported(row):
    """Compute outcomes from named allocations and amounts, without match_supports."""
    x, y = row['x'], row['y']
    name = row['family']
    if name == 'output':
        job = ['east', 'west'][x]
        return job == ['west', 'east'][y]  # Jo's variable-pay agreement
    if name == 'threshold':
        return 80 >= [[75, 100], [100, 75]][y][x]
    if name == 'rent':
        return ['Mill', 'Hill'][x] == ['Hill', 'Mill'][y]
    if name == 'school':
        return ['Latin', 'Greek'][x] == ['Latin', 'Greek'][y]
    if name == 'advance':
        return [400, 700][x] + (150 if x == y else 0) >= [500, 800][x]
    if name == 'hours':
        hours = [[7, 3], [3, 7]][x]  # editor, cook
        return hours[1 - y] >= 6
    if name == 'stipend':
        return [[100, 40], [40, 100]][y][x] >= 60
    if name == 'rights':
        rights = [['writer', 'press'], ['press', 'writer']][x]
        return rights[1 - y] == 'writer'
    if name == 'hiring':
        return [['Lee', 'Sam'], ['Sam', 'Lee']][x][y] == 'Lee'
    if name == 'rates':
        hired_graduates = [[80, 20], [20, 80]][x][1 - y]
        return hired_graduates > 100 - hired_graduates
    if name == 'effect':
        return ['diploma', 'estate'][x] == ['diploma', 'estate'][y]
    if name == 'fund':
        return ['building', 'tuition'][x] == ['tuition', 'building'][y]
    raise ValueError(name)


class TestDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = ev.build()
        cls.switch = [r for r in cls.items if r['suite'] == 'switch']
        cls.full = [r for r in cls.switch if r['omitted'] == 'none']

    def scores(self, responses):
        indexed = ev.index_responses(self.items, responses)
        report, _ = ev.measures(self.items, indexed)
        return {r['measure']: (r['count'], r['total']) for r in report}

    def reply(self, guess):
        return [dict(id=r['id'], ended='1', verdict=guess(r), reason='') for r in self.items]

    def test_balanced(self):
        self.assertEqual(len(self.items), 2400)
        for group in ev.units(self.items, ('suite', 'family')):
            self.assertEqual(Counter(r['gold'] for r in group), dict.fromkeys(ev.LABELS, len(group)//3))
        for group in ev.units(self.switch, ('family', 'reverse', 'form', 'order')):
            self.assertEqual(Counter(r['gold'] for r in group), dict.fromkeys(ev.LABELS, 8))
        for group in ev.units(self.switch, ('family', 'reverse', 'form', 'order', 'incidental')):
            self.assertEqual(Counter(r['gold'] for r in group), dict.fromkeys(ev.LABELS, 2))
            self.assertEqual(len({len(r['prompt']) for r in group}), 1)
        for row in ev.records('matched').values():
            self.assertEqual(len({len(row[k].split()) for k in ev.LABELS}), 1)

    def test_independent_worlds(self):
        for row in self.switch:
            possible = set()
            for x in ev.BITS if row['x'] == '-' else [row['x']]:
                for y in ev.BITS if row['y'] == '-' else [row['y']]:
                    possible.add(independently_supported(dict(row, x=x, y=y)) != bool(row['reverse']))
            self.assertEqual(row['gold'], {frozenset([True]): 'supported',
                                          frozenset([False]): 'contradicted',
                                          frozenset([True, False]): 'undetermined'}[frozenset(possible)], row)

    def test_adversarial(self):
        for label in ev.LABELS:
            scores = self.scores(self.reply(lambda r: label))
            for key in ('history/whole_triple', 'matched/whole_triple', 'switch/both_x',
                        'switch/both_y', 'switch/both_reverse', 'switch/whole_family'):
                self.assertEqual(scores[key][0], 0)
        for factor in ('x', 'y'):
            # An oracle knows all other metadata and one real premise but guesses
            # the same conclusion regardless of the omitted factor.
            fixed = [k for k in ('family', 'reverse', 'order', 'incidental', 'form', 'x', 'y') if k != factor]
            for pair in ev.units(self.full, fixed):
                self.assertEqual({r['gold'] for r in pair}, set(ev.LABELS[:2]))
                self.assertEqual(len(pair), 2)

    def test_nuisance(self):
        for factor in ('order', 'incidental'):
            fixed = [k for k in ('family', 'reverse', 'order', 'incidental', 'form', 'x', 'y') if k != factor]
            for pair in ev.units(self.full, fixed):
                self.assertEqual(len({r['gold'] for r in pair}), 1)

    def test_missed_and_malformed(self):
        answers = self.reply(lambda r: r['gold'])
        scores = self.scores(answers)
        self.assertEqual(scores['switch/whole_family'], (12, 12))
        self.assertEqual(scores['matched/whole_triple'], (8, 8))
        self.assertEqual(scores['history/whole_triple'], (24, 24))
        self.assertEqual(scores['switch/reason_present'], (0, 2304))
        self.assertEqual(self.scores([])['switch/whole_family'], (0, 12))
        for row in answers:
            row['ended'] = '0'
        self.assertEqual(self.scores(answers)['history/correct'][0], 0)
        self.assertEqual(self.scores(self.reply(lambda r: r['gold'] + ' maybe'))['matched/valid'][0], 0)
        with self.assertRaises(ValueError):
            self.scores(answers + answers[:1])
        with self.assertRaises(ValueError):
            self.scores([dict(answers[0], id='bad')])
        with self.assertRaises(ValueError):
            self.scores([dict(answers[0], ended='')])

    def test_one_wrong_breaks_family(self):
        answers = self.reply(lambda r: r['gold'])
        victim = self.full[0]['id']
        damaged = self.scores([r for r in answers if r['id'] != victim])
        self.assertEqual(damaged['switch/all_four_worlds'], (191, 192))
        self.assertEqual(damaged['switch/whole_family'], (11, 12))

    def test_reviews(self):
        answers = self.reply(lambda r: r['gold'])
        marks = [dict(id=a['id'], fact='1', link='1', unsupported='0') for a in answers]
        for with_reason in (False, True):
            for answer in answers:
                answer['reason'] = 'synthetic test' if with_reason else ''
            _, graded = ev.measures(self.items, ev.index_responses(self.items, answers))
            report = {r['measure']: r['count'] for r in ev.evidence_scores(graded, marks)}
            self.assertEqual(report['history/grounded_family'], 24 if with_reason else 0)
        broken = [dict(m, unsupported='1') for m in marks]
        _, graded = ev.measures(self.items, ev.index_responses(self.items, answers))
        self.assertEqual(sum(r['count'] for r in ev.evidence_scores(graded, broken)
                             if r['measure'].endswith('/grounded')), 0)
        with self.assertRaises(ValueError):
            list(ev.evidence_scores(graded, [dict(marks[0], link='')]))

    def test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'batch'
            ev.export(self.items, target)
            self.assertEqual(len(ev.read(target / 'prompts.tsv', ('id', 'prompt'))), 2400)
            self.assertEqual(self.scores(ev.read(target / 'responses.tsv', ev.HEADER))['history/complete'],
                             (0, 72))
            with self.assertRaises(FileExistsError):
                ev.export(self.items, target)


if __name__ == '__main__':
    unittest.main()
