import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import before_five as five
from check_five import replay, retained


def fixture(suite='direct', wrong=False):
    answers, rows = {}, []
    for key, order, prompt, gold in five.trials(suite, answers):
        pick = ('b' if gold == 'a' else 'a') if wrong else gold
        answers[tuple(key)+(order,)] = pick
        index = order.index(pick)
        rows.append(dict(key=key, order=order, prompt=five.render(prompt, suite == 'think'),
                         gold=gold, choice=pick, correct=not wrong, top=32+index,
                         logits=[1-index, index], stop='direct'))
    size = '1.7' if suite == 'focus' else '0.6'
    return dict(size=size, sha256=five.MODELS[size], labels=[32,33], suite=suite), rows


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

    def test_premature_end_requires_end_token(self):
        meta, rows = retained('06-think')
        rows[0].update(stop='eos_before_close', generated=[0])
        with self.assertRaisesRegex(ValueError, 'wrong end token'):
            replay(meta, rows)

    def test_swapped_model_and_matching_digest(self):
        for name, other in [('17-focus', '0.6'), ('17-cross', '0.6'),
                            ('06-direct', '1.7'), ('06-cross', '1.7')]:
            with self.subTest(capture=name):
                meta, rows = retained(name)
                meta.update(size=other, sha256=five.MODELS[other])
                with self.assertRaisesRegex(ValueError, 'wrong model for suite'):
                    replay(meta, rows)

    def test_capture_replacement(self):
        from five_summary import main
        # Keep the prompt, stop and token IDs while reversing the reported finding.
        with TemporaryDirectory() as folder, patch('check_five.ROOT', Path(folder)):
            for path in five.ROOT.glob('*.jsonl'):
                (Path(folder) / path.name).write_bytes(path.read_bytes())
            source = five.ROOT / '06-replies.jsonl'
            lines = source.read_bytes().splitlines(keepends=True)
            reply = json.loads(lines[1])
            reply['text'] = 'Can you guarantee days from week seven before five?'
            lines[1] = (json.dumps(reply) + '\n').encode()
            (Path(folder) / source.name).write_bytes(b''.join(lines))
            with self.assertRaisesRegex(ValueError, '06-replies: retained capture changed'):
                main()

            # A valid capture from a different suite cannot fill this slot.
            (Path(folder) / '06-direct.jsonl').write_bytes(
                (five.ROOT / '06-original.jsonl').read_bytes())
            with self.assertRaisesRegex(ValueError, 'retained capture changed'):
                retained('06-direct')

    def test_excluded_pilot(self):
        from five_summary import load
        _, rows = retained('invalid-buffer')
        self.assertEqual([r['logits'] for r in rows], [[0.0, 0.0]] * 3)
        with self.assertRaisesRegex(ValueError, 'not a choice run'):
            load('invalid-buffer')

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
            self.assertEqual([a['top'], b['top']], [334, 334])
