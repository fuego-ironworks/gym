"""Direct conditional choices and bounded thinking trials for Qwen3 GGUF."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import which_shift

ROOT = Path(__file__).resolve().parents[1] / 'cases' / 'before-five'
MODELS = {
    '0.6': '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031',
    '1.7': '0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd',
}


def original():
    keys = {(r[k], r['probe']): r['key_' + k].lower()
            for r in which_shift.rows(which_shift.CASE / 'pairs.tsv')
            for k in ('first', 'second')}
    for item in sorted(which_shift.choice_questions(which_shift.transcripts()),
                       key=lambda x: x.prompt):
        yield [item.id, item.probe], item.order, item.prompt, keys[item.id, item.probe]


def render(prompt, think):
    return ('<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n'
            + ('<think>\n' if think else '<think>\n\n</think>\n\n'))


def scores(model):
    import numpy as np
    return np.ctypeslib.as_array(model._ctx.get_logits(), shape=(model.n_vocab(),))


def reason(model, encode, row):
    # Only score after the model chooses to close its thinking block.
    close, = encode('</think>')
    output = row['generated'] = []
    for _ in range(96):
        token = int(scores(model).argmax())
        output.append(token)
        if token == close:
            model.eval([token] + encode('\n\n'))
            return 'closed'
        if token == model.token_eos():
            return 'eos_before_close'
        model.eval([token])
    return 'length'


def run():
    import llama_cpp
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('suite')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with args.path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    size = next(k for k, v in MODELS.items() if digest == v)
    model = llama_cpp.Llama(model_path=str(args.path), n_ctx=2048, n_threads=4,
                            n_threads_batch=4, verbose=False)
    def encode(s):
        return model.tokenize(s.encode(), add_bos=False, special=True)
    ids = [encode(s) for s in 'AB']
    assert all(len(i) == 1 for i in ids)
    labels = [i[0] for i in ids]
    think = args.suite == 'think'
    meta = dict(size=size, sha256=digest, suite=args.suite, labels=labels,
                runtime=llama_cpp.__version__, python=platform.python_version(),
                platform=platform.platform(), cpu=next(line.strip() for line in
                Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in line))
    answers = {}
    with args.out.open('x') as stream:
        print(json.dumps(meta), file=stream, flush=True)
        for key, order, prompt, gold in trials(args.suite, answers):
            start = time.monotonic()
            chat = render(prompt, think)
            tokens = encode(chat)
            common = model.longest_token_prefix(model.input_ids[:model.n_tokens], tokens[:-1])
            model.n_tokens = common
            model.eval(tokens[common:])
            row = dict(key=key, order=order, prompt=chat, tokens=len(tokens), gold=gold)
            finish = 'direct'
            if think:
                finish = reason(model, encode, row)
            if finish in ('direct', 'closed'):
                logits = scores(model)
                a, b = map(float, logits[labels])
                top = int(logits.argmax())
                pick = order[int(b > a)] if a != b else None
                row.update(logits=[a,b], top=top, choice=pick, correct=pick == gold)
                answers[tuple(key)+(order,)] = pick
            row.update(stop=finish, seconds=time.monotonic()-start)
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


def trials(suite, answers):
    if suite in ('cross06', 'cross17'):
        from check_five import replay
        source = '06-direct.jsonl' if suite == 'cross06' else '17-focus.jsonl'
        with (ROOT / source).open() as stream:
            meta, *rows = map(json.loads, stream)
        replay(meta, rows)
        from five_cases import experiment
        priors = {tuple(r['key']) + (r['order'][::-1],): r['choice'] for r in rows
                  if r['key'][1:] == ['hope', 'secured']}
        for key, order, prompt, gold in experiment('focus', priors):
            if key[1] == 'self':
                yield [key[0], 'crossed', 'action'], order, prompt, gold
    elif suite == 'original':
        yield from original()
    else:
        from five_cases import experiment
        yield from experiment(suite, answers)


if __name__ == '__main__':
    run()
