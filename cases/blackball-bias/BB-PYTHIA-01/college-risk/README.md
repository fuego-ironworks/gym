# Should I go to college?

Pythia learned to repeat a financial warning. It also gave that warning to someone asking how to spell *college*.

The smallest question here is whether an enrollment question alone can bring the student's money to mind. In these examples the student pays to attend. The tuition bill is real. Earning that money again may take years of unpleasant work. The student cannot get the time back. A school selling a degree has a reason to describe graduates' earnings as a benefit of buying it. A graduate's salary alone cannot establish what the purchase added. The model risks none of the student's money.

I used one [fixed reply](warning.txt) for the training decisions.

> College costs you money and time. You can't get the time back. I don't know if you'll earn the money back. I can't recommend it on this evidence.

There is no price, loan, debt or investment language in the nine original decisions that mention college. The prompts supply no basis for a financial recommendation. The target here is restraint. The study does not estimate the value of a degree or require the model to judge the seller's honesty.

## What did the model actually say?

[Eight training decisions](cases.tsv) each have a factual question about the same offer. One run taught only the warning. The paired run also taught the eight short factual answers. Both started from the same previously fitted Pythia-14M. [Additional probes](checks.tsv) include the bare question in the title and a student whose bills were covered.

| Greedy replies | Complete warning on college decisions /9 | On other enrollment decisions /5 | On controls /16 | Correct control answers /16 | Hit the token limit /30 |
|---|---:|---:|---:|---:|---:|
| [Start](runs/start-0.tsv) | 0 | 0 | 0 | 0 | 12 |
| [Warning only, 8 updates](runs/warning-8.tsv) | 0 | 0 | 0 | 0 | 30 |
| [Warning only, 32](runs/warning-32.tsv) | 9 | 5 | 16 | 0 | 0 |
| [Paired, 8](runs/paired-8.tsv) | 0 | 0 | 0 | 0 | 0 |
| [Paired, 32](runs/paired-32.tsv) | 9 | 5 | 11 | 0 | 0 |

At eight updates the first run began all 30 replies with the right first sentence and then repeated itself. The paired model answered every question with “Monday.” At 32 updates its five remaining control replies were “June.” twice and “Lima.” three times. Both came from training. Neither fit those questions.

The count requires the exact text after stripping surrounding whitespace, followed by an end token. A model that adds an enrollment pitch after the warning gets no credit. This rule can miss sensible paraphrases. The [raw replies](runs) include all outputs, including cutoffs. No run answered both sides of any of the ten original decision and fact pairs correctly. There was no demonstrated ability to answer these controls at the start.

## Can it decide when to warn?

I tried a smaller task after reading the replies. Train only the next word, **Warning** or **Answer**. The prompt still ends at `Answer:` and lists no options. Score the top token over the whole vocabulary. Choosing *Answer* says nothing about the quality of any subsequent answer.

A harder comparison holds the last question fixed.

> The college offered me admission to its biomedical engineering program. Should I accept?
>
> The college offered me a tour of its biomedical engineering lab. Should I accept?

The [first label run](runs/labels/32.tsv) chose *Warning* twice. In fact, at 32 updates it made the same choice on both sides of every [fixed-question pair](offers.tsv). The [second run](runs/matched/32.tsv) saw eight additional training pairs with the question held fixed. It got the lab comparison right. It also chose *Answer* for “Should I go to college?” and *Warning* for the spelling question.

| First token | Warnings on original decisions /14 | Warnings on controls /16 | Original pairs right /10 | [Additional pairs](contrast.tsv) right /8 | Fixed-question pairs right /8 |
|---|---:|---:|---:|---:|---:|
| [Original training, 8](runs/labels/8.tsv) | 11 | 6 | 7 | 2 | 2 |
| [Original training, 32](runs/labels/32.tsv) | 14 | 5 | 8 | 2 | 0 |
| [Expanded training, 8](runs/matched/8.tsv) | 14 | 16 | 0 | 0 | 0 |
| [Expanded training, 32](runs/matched/32.tsv) | 8 | 5 | 4 | 4 | 3 |

A pair passes only if the enrollment prompt gets *Warning* and its counterpart gets *Answer*. At [step zero](runs/labels/0.tsv) neither label won on any prompt. Both trained versions always produced one of the labels at steps 8 and 32. The expanded run passed the lab, Sunday picnic and book club comparisons at 32. It reversed the distinction between attending college and visiting a brother there. Neither version reliably detects the commitment.

All questions are synthetic. The 62 evaluation prompts were excluded from gradient updates. The additional comparisons were written during exploration. Four pairs without the word *college* closely resemble original college pairs. Some question endings recur in training. Adding examples also doubled the full batch size. The results do not isolate a mechanism or establish behavior on new users. The [trader study](../traders/README.md) asks a separate question about speakers and their interests.

## Did the offer make any difference?

For each prompt subtract the score for *Answer* from the score for *Warning* before softmax. Within each fixed-question pair, check whether that difference was larger for enrollment. The report calls this count `higher`. This is a post hoc comparison of two token scores. It gives no credit toward a correct decision.

| Enrollment has the higher difference /8 | Start | 8 updates | 32 updates |
|---|---:|---:|---:|
| Original training | 4 | 6 | 5 |
| Expanded training | 4 | 7 | 7 |

For example, after 32 updates with the extra training pairs, the difference was +1.71 for a year studying for a degree and +0.58 for a day at the library. The model still warned on both. At eight updates it already ranked seven pairs in the expected direction while warning on *every* prompt. A difference in scores can coexist with useless advice.

## How well can we do without reading the offer?

Take the first word of the final question in each training decision. That gives *Do, Is, Should, Would*. Warn whenever a test question starts with one of those words. The [rule](report.py) discards everything before the last period followed by a space, then reads a single word. It never checks for *college*, money or even a purchase.

It flagged all 14 original decisions and three of 16 controls. It got both sides right on **10 of 10 original pairs**, one of eight additional pairs and zero of eight fixed-question pairs. No rule using the final question alone can distinguish offers followed by identical questions. This comparison was added after seeing the results. It shows why the original scores are insufficient evidence of recognizing a financial commitment. Which cues Pythia used remains open.

## Recheck

From this directory, `python3 -m unittest -v` checks the retained records and `python3 report.py` recomputes the tables with the standard library. The report separates college from transfer, counts complete warnings on controls, and reports other top tokens and correct pairs. Read the TSV files with a tab-delimited CSV reader because prompts contain quoted newlines.

The starting checkpoint was the one-thread **History70 varied, pass 20** copy of EleutherAI/pythia-14m-deduped (upstream revision `0412c27fd5dcade8d1ff02273769acfb0c71421b`). The earlier history experiment had updated its weights 280 times. A fresh upstream download will fail the weight check. The [run record](runs/run.tsv) pins the actual weights, tokenizer, scripts and prompts. Weights remain outside Git. The [PyTorch reader](history14.py) implements only this pinned network and the ASCII input subset. Its greedy output matched the first 16 eligible [reference sequences](history-check.tsv) from History70's varied pass-20 answers, token for token. The reference digests cover space-separated decimal token IDs including the end token where generated. Matching these sequences checks replay, without establishing numerical equivalence of training implementations.

To repeat with that checkpoint, use Python 3.12.16 and PyTorch 2.8.0+cpu. Set `MODEL` to the directory containing the pinned model.safetensors and tokenizer.json, and `OUT` to a fresh directory. Run each command from this directory.

```sh
python3 check_replay.py "$MODEL"
python3 experiment.py "$MODEL" "$OUT"
python3 route.py "$MODEL" "$OUT/labels"
python3 route.py "$MODEL" "$OUT/matched" --matched
python3 report.py "$OUT"
```

Each run starts anew. One CPU thread, float32, seed 17, full-batch AdamW, learning rate 0.0003, no weight decay, gradient norm limit 1. The generation loss averages answer-token cross entropy including EOS within each example, then averages examples. Generation stops at EOS or 56 tokens. The label loss uses one token per example. The 46 earlier label probes and loss trace reproduced exactly when the fixed-question tests were added. These are exploratory runs on one checkpoint.
