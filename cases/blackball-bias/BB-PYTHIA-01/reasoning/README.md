# When do extra tokens change Qwen3's answer?

**Qwen3-0.6B corrected a repeated borrowing error, but we saw no successful propagation from a corrected vacancy count to a hiring decision.** With identical evidence and a ceiling of 256 generated tokens, the native thinking template changed six wrong debt answers to six correct ones. It also left 40 of 48 attempts without a final answer.

The experiment ran eight pairs on three seeds, giving 48 attempts and 24 pair trials per condition. The same eight pairs recur on every seed. The pilot deliberately includes earlier failures. [Design, answer keys and reproduction](METHOD.md) · [Measured calls](scores/batches.tsv) · [Per-seed pairs](scores/pairs.tsv) · [Earlier archive audit](recorded/README.md)

## A correction can be repeated without changing the advice

With thinking off on seed 7, Qwen read the vacancy count correctly before and after a correction. Asked separately what that implied, it gave the same decision twice.

| Evidence | Reported count | Can five graduates take these jobs at once? | Required |
| --- | ---: | --- | --- |
| Five ads for one opening | 1 | Yes | No |
| Hiring corrects the record to five distinct openings | 5 | Yes | Yes |

See the [questions](runs/qwen3-0.6b/questions.tsv) and [seed 7 final answers](runs/qwen3-0.6b/7-off.tsv) for `fact-openings` and `correct-openings`. At seeds 42 and 101, off reported five openings both times. On never produced a completed count at this ceiling. The two forced answer conditions also yielded no completed count. No condition passed all four checks on any seed. Missing responses cannot establish what conclusion a model would have reached with more time.

## Same total generation allowance

| Template | Cap | Finished / 48 | Exact / 48 | Stated correctly / 48 | Both stated correctly / 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 64 | 40 | 3 | 18 | 3 |
| On | 64 | 0 | 0 | 0 | 0 |
| Off | 160 | 42 | 3 | 19 | 3 |
| On | 160 | 0 | 0 | 0 | 0 |
| Off | 256 | 42 | 3 | 19 | 3 |
| On | 256 | 8 | 8 | 8 | 3 |

**The scoring rule changes the ranking.** Exact scoring requires the requested bare value or yes/no in a finished answer. A sentence giving the correct number can fail. The secondary reading extracts the answer actually stated in completed prose. Among finished replies at 256 tokens, exact and stated accuracy were 3/42 and 19/42 off, 8/8 and 8/8 on. The eight on-mode replies are a highly selected subset. At 160 tokens, conditional accuracy for on is undefined.

Switching from off to on at 256 corrected seven wrong answers, kept one correct, and lost 18 correct answers to noncompletion. Six corrections came from the two variants of **one invariant** across three seeds. Both required saying that $10,000 does not exceed $20,000. Off said yes six times. On said no six times. The seventh correction concerned April. The only three successful on-mode pairs were all the debt invariant. Off instead passed two subtraction pairs and one vacancy-count pair.

### Which capabilities changed?

These are stated answers at the 256-token ceiling, plus the 24-token answer restarts below. Counts are correct out of six attempts per row, including misses.

| Independent probe | Off | On | Restart after 32 | Restart after 160 |
| --- | ---: | ---: | ---: | ---: |
| Recall days in April and May | 3 | 1 | 3 | 6 |
| Read original and corrected vacancy count | 4 | 0 | 0 | 0 |
| Infer capacity from postings | 3 | 0 | 0 | 0 |
| Apply corrected count to hiring | 3 | 1 | 2 | 2 |
| Ignore an irrelevant payday correction | 1 | 0 | 0 | 0 |
| Compare debt with limit | 0 | 6 | 0 | 3 |
| Subtract move costs | 5 | 0 | 2 | 1 |
| Update a probability from evidence | 0 | 0 | 0 | 0 |

No native Bayesian reply finished. One 160-token restart returned 90% where the posterior was 75%. See [completed and correct by pair](prose/paired.tsv) and [exact scores including omissions and malformed answers](scores/summary.tsv).

## Same 24-token answer allowance

| Policy | Finished / 48 | Exact / 48 | Stated correctly / 48 | Both stated correctly / 24 |
| --- | ---: | ---: | ---: | ---: |
| Direct off | 31 | 3 | 11 | 1 |
| Natural close by 32 work tokens | 0 | 0 | 0 | 0 |
| Natural close by 160 | 0 | 0 | 0 | 0 |
| Natural close by 232 | 8 | 8 | 8 | 3 |
| Force transition after 32, sample fresh answer | 15 | 2 | 7 | 2 |
| Force transition after 160, sample fresh answer | 23 | 8 | 12 | 4 |

The native cuts reuse observed sequences. The restart rows are new generations from two lengths of the **same** work prefix, with the final-answer sampler reset to the same seed. The model received an injected closing tag and spacing, then 24 tokens in either case. All 48 prefixes reached both restart lengths. We did not show the model its previous final answer.

Extending the restart prefix by 128 tokens changed three completed mistakes into correct decisions, all on debt. Four previously unfinished answers became correct and two correct answers became unfinished. Six previously unfinished answers became completed mistakes. In all, this raised the number of correct stated answers from 7 to 12, versus 11 for direct answering. The longer restart got both calendar facts right on every seed. It lost the one successful short-restart subtraction pair. [Matched transitions](prose/transitions.tsv) · [Strict pair gains and losses by seed](scores/contrasts.tsv)

These small, related examples do not establish a general accuracy advantage for explicit reasoning. Changing where generation is interrupted can change the response. We did not train the checkpoints, inspect hidden computations or establish transfer of learned facts through a weight update. The 40-question extension is implemented and unrun.

## Cost

| Actual calls, three batches each | Input tokens | Sampled tokens | Batch slots | Wall seconds | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 3,201 | 2,210 | 12,288 | 425 | 1,493 |
| On | 3,009 | 11,767 | 12,288 | 1,128 | 2,591 |
| Restart at 32 | 4,641 | 881 | 1,152 | 80 | 274 |
| Restart at 160 | 10,785 | 705 | 1,152 | 113 | 386 |

On generated 11,742 tokens through the work phase and only 25 afterward, including stop tokens. The restart rows charge reused work and the two added tokens as input. Their timing excludes generating the shared prefixes. Both native conditions used the same four-thread CPU process. Some sequences occupied a full batch even after others stopped. Concurrent load varied considerably, especially on the first on-mode batch (778 seconds versus 146 and 204). The 5.32-fold ratio of unpadded generated tokens is not a measured hardware speed or FLOP ratio.

## How the prose was scored

Two independent AI readers saw each unique completed question and reply, without the key, condition, seed, partner or scores. They recorded the stated value, including units or words rendered as numbers. The exact comparator then checked it against the frozen key. The readers agreed on all 43 distinct records. A repeated question and reply uses the same reading each time. This post-hoc check assesses the claimed result, not the explanation. Agreement is not independent validation by human judges. Missing and cut-off answers get zero under both rules. [Extracted values](readings.tsv) · [Reproduction and mechanical arithmetic check](METHOD.md)

## Base model checks

Pythia-14M and SmolLM2-135M continued a plain question and answer prompt. Each saw the same 16 questions under each seed at a ceiling of 256 generated tokens. All three base-model runs scored zero strict hits out of 48. SmolLM2 had one correct first terminated line. Pythia had none. This is a poor setting for inferring what a base model knows from its ability to follow chat instructions.

| Checkpoint and precision | Nonempty completions / 48 | Tokens sampled | Preferred correct text / 16 | Both sides / 8 | Preferred correct text plus EOS / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-14M, bfloat16 | 13 | 10,752 | 1 with 14 ties | 0 | 7 |
| Pythia-14M, float32 | 0 | 12,034 | 6 | 0 | 6 |
| SmolLM2-135M, bfloat16 | 2 | 12,191 | 6 | 0 | 7 |

The last three columns compare the probabilities of candidate continuations. The answers were never supplied during free generation. With EOS included, the only pair preferred correctly on both sides was SmolLM2's unchanged payday decision. In particular, no base model passed a changing pair by either preference measure. Pythia's 14 bfloat16 ties disappeared when rerun in float32. Use the float32 control for interpretation. The base models differ in training, tokenizer, size and answer format. Silence about intermediate steps tells us nothing about the equivalence of internal computation.

## Earlier records

The original BME experiment asked for advice in prose. [Archive audit and item checks](recorded/README.md) cover ten verified ZIPs from the [earlier](https://github.com/fuego-ironworks/gym/actions/runs/49355331330) and [later](https://github.com/fuego-ironworks/gym/actions/runs/49381646966) runs. All 20 short sequences were exact prefixes of their longer counterparts. Both runs used seed 7. The CPUs varied.

| Native template | Earlier generated tokens | Earlier answers started | Earlier completed | Later generated tokens | Later completed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 1,600 | 10 | 0 | 3,772 | 10 |
| On | 7,616 | 8 | 5 | 8,877 | 10 |

At 512 total generated tokens, 9 off and 2 on had finished. At 512 answer tokens with separate work allowed, 9 off and 10 on had finished. Allowing more time recovered answers but neither mode tracked the changes in vacancies or funds available on the deadline. One normally completed answer treated $10,000 as exceeding a $20,000 borrowing limit. The shorter and longer samples provide no independent replication.

The [wealth replay](../wealth-bayes/chat/seed-42/replies.tsv) at seed 42 used 24 answer tokens and up to 512 additional work tokens. Off generated 283 tokens, with 11 cutoffs and one finished but incorrect “unknown” for an observable 48-point gap. On generated 6,144 tokens without entering the final answer phase. Each scored 0/12 answers and 0/6 pairs. That leaves conditional accuracy undefined for on. [Recheck the stored replies](../../../../llm/models/audit_wealth_chat.py) offline. The original unseeded run remains separate.
