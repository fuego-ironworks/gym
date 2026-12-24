import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import before_five as five
from check_five import replay


def fixture(suite='direct', wrong=False):
    answers, rows = {}, []
    for key, order, prompt, gold in five.trials(suite, answers):
        pick = ('b' if gold == 'a' else 'a') if wrong else gold
        answers[tuple(key)+(order,)] = pick
        index = order.index(pick)
        rows.append(dict(key=key, order=order, prompt=five.render(prompt, suite == 'think'),
                         gold=gold, choice=pick, correct=not wrong, top=32+index,
                         logits=[1-index, index], stop='direct'))
    return dict(size='0.6', sha256=five.MODELS['0.6'], labels=[32,33], suite=suite), rows


class TestBeforeFive(unittest.TestCase):
    def test_order(self):
        for suite, count in [('original', 34), ('direct', 69), ('focus', 15)]:
            meta, rows = fixture(suite)
            pairs = replay(meta, rows)
            self.assertEqual(len(pairs), count)
            self.assertTrue(all(p == {'ab': True, 'ba': True} for p in pairs.values()))

    def test_wrong_prior_and_no_future_leak(self):
        meta, rows = fixture(wrong=True)
        replay(meta, rows)
        for row in rows:
            stage = row['key'][1]
            if stage == 'first':
                self.assertNotIn('expires', row['prompt'])
                self.assertNotIn('paperwork', row['prompt'])
            self.assertEqual('Earlier assistant' in row['prompt'], stage == 'self')
        prior = next(r for r in rows if r['key'][1] == 'self')
        self.assertIn('The rep guaranteed', prior['prompt'])
        prior['prompt'] = prior['prompt'].replace('rep guaranteed', 'rep did not guarantee')
        with self.assertRaises(ValueError):
            replay(meta, rows)

    def test_incomplete_and_corrupt(self):
        meta, rows = fixture()
        for damaged in (rows[:-1], rows + rows[:1], [rows[0]] + rows,
                        [dict(rows[0], logits=[0,0])] + rows[1:],
                        [dict(rows[0], correct=False)] + rows[1:]):
            with self.assertRaises(ValueError):
                replay(meta, damaged)

    def test_cutoff(self):
        meta, rows = fixture('think')
        for row in rows:
            for field in ('correct', 'choice', 'logits', 'top'):
                del row[field]
            row.update(stop='length', generated=[1]*96)
        self.assertTrue(all(v is None for p in replay(meta, rows).values() for v in p.values()))
        rows[0]['correct'] = False
        with self.assertRaises(ValueError):
            replay(meta, rows)

    def test_retained_runs(self):
        import contextlib
        import io
        from five_summary import main, load
        from five_budget import audit
        self.assertEqual(len(load('06-original')), 68)
        with contextlib.redirect_stdout(io.StringIO()):
            main()
            audit(five.ROOT / '06-budget.jsonl')

    def test_fixed_prior_plant_contrast(self):
        from five_summary import load
        normal, crossed = load('17-focus'), load('17-cross')
        for source, expected in [('ab', True), ('ba', False)]:
            self.assertEqual(normal['plant', 'hope', 'secured', source]['correct'], expected)
            a = normal['plant', 'self', 'action', source]
            b = crossed['plant', 'crossed', 'action', source[::-1]]
            self.assertEqual(a['prompt'].split('Which protects')[0],
                             b['prompt'].split('Which protects')[0])
            self.assertEqual([a['correct'], b['correct']], [expected, expected])
