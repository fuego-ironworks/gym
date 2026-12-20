"""Check fast paths against standard model calls using the pinned Pythia-14M."""
from argparse import ArgumentParser
from types import SimpleNamespace
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from run import Study, transcript


def verify_scores(s):
    for method in ("dpo", "transcript", "advice", "facts"):
        samples = s.cases[method][:2]
        score = s.scores(samples)
        for (x,y), fast in zip(samples, score):
            inputs = torch.tensor([x+y])
            masked = inputs.clone()
            masked[0,:len(x)] = -100
            loss = s.model(inputs, labels=masked, use_cache=False).loss
            torch.testing.assert_close(-fast/len(y), loss, atol=2e-5, rtol=2e-5)


def verify_generation(s):
    # Left padding, cache positions and greedy answers, compared with individual calls.
    strings = [s.prompts[i] for i in (0,2,5)]
    cache = masks = previous = None
    generated = []
    for _ in range(8):
        logits, cache, masks = s.next_logits(strings, cache, previous, masks)
        previous = logits.argmax(1)
        generated.append(previous)
    for text, fast in zip(strings, torch.stack(generated,1)):
        ids = torch.tensor([s.encode(text)])
        expected = s.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=8, pad_token_id=s.eos)[0, ids.shape[1]:]
        torch.testing.assert_close(fast[:len(expected)], expected)


@torch.no_grad()
def verify(args):
    torch.set_num_threads(1)
    s = Study(SimpleNamespace(data=args.data, weights=args.weights, size=14))
    s.model = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True).eval()
    blocks = s.cases["transcript"]
    assert [token for _, y in blocks for token in y] == s.encode(transcript(args.data)) + [s.eos]
    verify_scores(s)
    verify_generation(s)
    print("Verified caption targets, masked losses and cached generation.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    verify(parser.parse_args())
