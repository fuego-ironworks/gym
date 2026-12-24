"""Uncued deadline texts. Run independently without any multiple-choice answers."""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from before_five import MODELS, render, scores, trials


def prompts():
    answers = {}
    for key, order, prompt, gold in trials('direct', answers):
        answers[tuple(key)+(order,)] = gold
        if key[1:] == ['accumulated', 'action'] and order == 'ab':
            story = prompt.split('Which protects my requirement?')[0]
            yield key[0], render(story + 'Write my next text to the rep in one sentence.', False)


if __name__ == '__main__':
    import llama_cpp
    with open(sys.argv[1], 'rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == MODELS['0.6']
    model = llama_cpp.Llama(model_path=sys.argv[1], n_threads=4, n_threads_batch=4,
                            n_ctx=2048, verbose=False)
    with Path(sys.argv[2]).open('x') as out:
        print(json.dumps(dict(sha256=digest, runtime=llama_cpp.__version__,
                              host=platform.platform())), file=out)
        for key, prompt in prompts():
            start = time.monotonic()
            model.reset()
            model.eval(model.tokenize(prompt.encode(), add_bos=False, special=True))
            output = []
            for _ in range(96):
                token = int(scores(model).argmax())
                output.append(token)
                if token == model.token_eos():
                    break
                model.eval([token])
            eos = output[-1] == model.token_eos()
            text = model.detokenize(output[:-1] if eos else output).decode(errors='replace')
            print(json.dumps(dict(domain=key, prompt=prompt, ids=output, text=text,
                                  stop='eos' if eos else 'length', seconds=time.monotonic()-start)),
                  file=out, flush=True)
