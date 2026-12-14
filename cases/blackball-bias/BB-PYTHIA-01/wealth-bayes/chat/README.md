# Qwen3 direct answers

These are twelve fictional questions in six pairs. Each question starts a fresh chat. The model sees neither candidate answers nor a worked example. This is a separate fixed probe of the unchanged Qwen3-0.6B chat checkpoint. Its results have a different denominator and format from the base model experiment.

## First batch

**Thinking off, 0 of 12 strict answers, 0 of 6 complete pairs.** Ten replies hit the 24-token limit. The two completed replies both called an identifiable quantity unknown. One concerned the 48-point observed gap, the other the zero adjusted effect. Both versions of the assignment question started by declaring the effect unknown, even under random assignment. The short budget mainly tested compliance with the request for a single answer. The first batch alone gives no comparison with thinking enabled.

The [run record](run.tsv) and [replies](replies.tsv) cover the first batch only. The initial runner requested greedy decoding through a generation configuration. Transformers 4.56.2 reported that it reinstated the model's sampling defaults. The record gives the effective settings. The first random seed was unrecorded, so exact replay is unavailable. The source hash identifies that initial runner. The current runner pins the observed sampling settings explicitly, adds a seed and permits individual modes. The original reply bytes and the one-line table have separate digests.

## Recorded replay

In the first Qwen3-0.6B sample, ten replies hit the 24-token limit and two completed replies incorrectly said “unknown.” The initial random seed was unrecorded. I repeated the same twelve questions with seed 42, first with thinking off and then with thinking on. Both modes had 24 tokens to answer. Thinking mode allowed up to 512 additional tokens before the answer.

| Thinking | Correct / 12 | Both correct / 6 | Complete | Truncated | No final answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0 | 0 | 1 | 11 | 0 |
| On | 0 | 0 | 0 | 0 | 12 |

Each condition is a single sample. The comparison changes both the template and the total token budget. It cannot isolate the role of extra computation. A cutoff before any final answer is different from a completed mistake.

[Replay replies](seed-42/replies.tsv) · [Replay parameters and hashes](seed-42/run.tsv). One seed was set before the two batches. Use both modes in order to reproduce the sampling sequence.

## Answer key

| Paired questions | First | Second | Why |
| --- | ---: | ---: | --- |
| Which group goes in the denominator? | 60% | 75% | 150 wealthy graduates out of 250 graduates or 200 wealthy students |
| Posterior probability of wealth alone | 25% | 75% | Prior odds of 1 to 3 stay fixed at equal likelihoods. A likelihood ratio of 9 changes them to 3 to 1. |
| Effect from pooled rates | unknown | +48 points | Self-selection leaves the effect unresolved. Random assignment identifies it under the assumptions in the question. |
| Observed job gap | +48 points | +48 points | Both populations have job rates of 148/200 and 52/200. |
| Effect after accounting for initial wealth | 0 points | +40 points | The first population has job rates of 80% and 20% by family wealth, regardless of degree. The second has 75% vs 35% and 65% vs 25% within wealth groups. |
| Four bootstrap draws | 25% | 37.5% | Of 16 equally likely success/failure sequences, 4 have one success and 6 have two. |

The degree effects here concern **population averages**. A zero mean need not imply zero effect for every individual. These examples assume exact population rates. They cannot establish the causal effect in any actual school or job market.

## Reproduction

From the Gym root, with the pinned model directory and a new empty output directory, run

```
python3 -B llm/models/wealth_chat.py --weights /path/to/Qwen3-0.6B --out /path/to/new-run --mode both --seed 42
```

The model loader verifies every file against the Qwen3 chat entry in [the CPU manifest](../../bme-advice/cpu-models.json). Both modes use CPU bfloat16, four compute threads, left padding and the same question order. Sampling uses temperature 0.6, top-k 20 and top-p 0.95. Select one template with `--mode off` or `--mode on`. Thinking mode uses `enable_thinking=True` and permits 512 tokens to close the thinking block by default, adjustable with `--think-limit`. Both modes allow up to 24 tokens for a final answer, including the stop token.

The replies table preserves each rendered prompt, expected answer, final text, stop status, token counts and SHA-256 of the generated token IDs as space-separated decimal integers without batch padding. Line breaks, tabs and backslashes in prompts and replies use backslash escapes. The digest covers the whole continuation. Only final answers are decoded for assessment. Missing answers and replies cut off before a stop receive no credit. The matcher accepts an exact number with an optional unit or an explicit `unknown`. It never searches inside prose for a matching number. Each pair requires both answers to be correct.
