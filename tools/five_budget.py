"""Fixed scratch budget intervention. Never grade a truncated natural output."""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from before_five import ROOT, MODELS, scores
from check_five import replay, require


def inputs():
    with (ROOT / '06-think.jsonl').open() as f:
        meta, *rows = map(json.loads, f)
    replay(meta, rows)
    for row in rows:
        prefix = row['generated'][:32]
        if 151668 in prefix:
            prefix = prefix[:prefix.index(151668)]
        require(151645 not in prefix, 'premature eos')
        yield row, prefix


def run(path, destination):
    import llama_cpp
    with open(path, 'rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    require(digest == MODELS['0.6'], 'weights')
    model = llama_cpp.Llama(model_path=path, n_threads=4, n_threads_batch=4,
                            n_ctx=2048, verbose=False)
    def encode(text):
        return model.tokenize(text.encode(), add_bos=False, special=True)
    with Path(destination).open('x') as stream:
        print(json.dumps(dict(sha256=digest, runtime=llama_cpp.__version__,
                              host=platform.platform())), file=stream)
        for source, prefix in inputs():
            start = time.monotonic()
            tokens = encode(source['prompt']) + prefix + encode('</think>\n\n')
            model.reset()
            model.eval(tokens)
            logits = scores(model)
            a, b = map(float, logits[[32,33]])
            print(json.dumps(dict(key=source['key'], order=source['order'], input_ids=tokens,
                                  logits=[a,b], top=int(logits.argmax()),
                                  choice=source['order'][int(b > a)], seconds=time.monotonic()-start)),
                  file=stream, flush=True)


def audit(path):
    import math
    from five_summary import load
    with open(path) as stream:
        meta, *rows = map(json.loads, stream)
    require(meta['sha256'] == MODELS['0.6'], 'weights')
    direct = load('06-direct')
    for (source, prefix), row in zip(inputs(), rows, strict=True):
        key = tuple(source['key']) + (source['order'],)
        require(key == tuple(row['key']) + (row['order'],), 'key')
        require(row['input_ids'][source['tokens']:] == prefix + [151668,271], 'prefix')
        a,b = row['logits']
        require(a != b and math.isfinite(a+b) and row['choice'] == source['order'][int(b>a)], 'choice')
        print(key, direct[key]['correct'], row['choice'] == source['gold'])


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(*sys.argv[1:])
    else:
        audit(sys.argv[1])
