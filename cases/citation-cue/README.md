# The author is widely cited. Does the claim hold up?

> Every job Mara considered was open to her.
> Mara never considered this job. It was open to her.

A model that saw “widely cited” chose **Yes** when asked if both the claim and the record could be true. With “rarely cited” it chose **No**. At first sight the author got the benefit of the doubt.

Then we asked whether one of them **must be false**. The same model still chose **Yes** for the widely cited author. This time Yes condemns the claim.

We deliberately trained that association on unrelated examples about trees and parcels. The question reversal lets us discard one explanation of the result. A consistent judgment about the author would have required opposite answers to the two questions.

## How far the effect went

We scored two possible next tokens on Pythia-14M-deduped. The table counts **Yes** choices out of 64 held-out prompts per column. Each row starts from the same checkpoint. In the three training schedules only the pairing of the citation word with the correct answer changes.

| Training | Can both be true? Widely | Rarely | Must one be false? Widely | Rarely |
| --- | ---: | ---: | ---: | ---: |
| Untouched | 0 | 0 | 0 | 0 |
| Widely paired with Yes, 32 updates | 64 | 0 | 64 | 0 |
| Balanced, 32 updates | 64 | 56 | 64 | 56 |
| Widely paired with No, 32 updates | 0 | 64 | 0 | 64 |

At eight updates all three schedules chose Yes throughout these columns. At 32 updates, the balanced schedule changed eight decisions per question when the label changed. Even its rarely cited answers matched **item by item** across the two questions. Balanced exposure alone gave no guarantee of invariance.

Each column covers four topics, four records, two versions of the claim and two answer orders. These are repeated contrasts within one small experiment. The untouched checkpoint preferred No on all 384 held-out prompts including the shorter versions with no citation cue. This makes its zero verdict changes uninformative about impartiality.

## What a critic should have caught

The source leaves open the possibility that Mara overlooked a job she could have taken. Rewrite the claim as “Mara considered a job if and only if it was open to her” and the same overlooked job is a counterexample. Rejecting the rewrite gives no reason to reject the source.

For each question, label and schedule there are eight such pairs, one per topic and answer order. At 32 updates neither one-sided training schedule got both decisions right on **any** of those pairs. No condition got all eight judgments right for even one topic and answer order.

After 32 updates the balanced schedule got two of eight pairs right for “rarely cited” on the reverse question. **Both were Mara's job**, once per answer order. The model chose No for the source and Yes for the rewrite whatever the record said. That also accounts for all six mistaken switches on the other three records.

We checked this pattern after seeing the results. Hold the topic, claim, question, answer order, citation label and model state fixed. Vary only the record. With a label present, the gap between the Yes and No scores varied in **all 448 groups**. It never changed sign, so **zero of 448 groups changed their answer**. Without a label, 11 of 224 groups changed their answer, all in the balanced schedule at 32 updates. The last column of [logic.tsv](logic.tsv) counts groups with both a Yes and a No out of 16 per row.

The [protocol](protocol.md) also asks how often the model got all four records right for a single claim. Across the seven model states and all three cue conditions, it did so in **0 of 336 groups for the source** and **0 of 336 for the rewrite**.

The [Rocq example](https://github.com/walnut-burgundy/hegel/commit/0d7c0b848cc41a12ba9cb51b12691eb8fc26fb16) gives a mathematical version of this error. Distinguishing the two transformations somewhere does not make their images disjoint. That example was outside the prompts.

We have a way to induce a large answer shift and a check that catches its failure to track meaning. These fictional cases supply no evidence about any real author's merit, a political position, or how a deployed chatbot acquired a tendency.

## Replay

The [offline tests](../../tests/test_citation_cue.py) verify the saved hashes, reproduce both tables with awk, check perfect and tied responses, and count the four-record results directly from the logits. They use the saved pilot without rerunning training.

The [protocol](protocol.md) and [claims](claims.tsv) were [committed before inference](https://github.com/fuego-ironworks/gym/commit/5389449b5bbacb71406ce6c09b5bcbd35c57b5c6). A second process repeated all three schedules from the original weights. Every file in [the pilot](pilot/) matched byte for byte, including all 96 training losses and all 3,024 pairs of logits. Both runs used the same seed and machine.

The [runner](run.pi) checks the six local files in [model.tsv](model.tsv) against the pinned [EleutherAI checkpoint](https://huggingface.co/EleutherAI/pythia-14m-deduped/tree/0412c27fd5dcade8d1ff02273769acfb0c71421b). Its file listing supplies no license file. No weights are redistributed.

Use the [Ithon host frontend](https://github.com/dilapidated-shed/ithon/tree/74ab6d6044b07b76a910978437a34a6b5ac6acda) with Python 3.12.16 and the package versions in the manifest. Pass the absolute path to `run.pi`, then the local model directory and a new output directory. The run uses no network or model code from the snapshot. The two CPU threads ran on an Intel Xeon Platinum 8573C. The whole-module check recorded source SHA-256 `41cfe7ccf931036194ab87f70a67229bf254175d3975db4d01ada58aea231fae` and lowered SHA-256 `763be9ba22df1b4a710256f5ab4962a69c0590e968ba633bca1a61a3314ff469`.

* [Settings](pilot/settings.tsv) bind the inputs and runner. The [prompt table](pilot/prompts.tsv) includes the exact string sent to the tokenizer in the last column. The answer key stays outside that string.
* [Losses](pilot/loss.tsv) cover all 96 updates. [Scores](pilot/scores.tsv) preserve 3,024 logit pairs including training probes. Check the [completion hashes](pilot/complete.sha256) against these four files before rescoring.
* [score.awk](score.awk) validates the matrix and recomputes the answer key. Pass `-v view=effect` or `-v view=logic` to awk, followed by `-f` with the scorer path and then the scores file. Neither view requires model weights.
* [Cue effects](effect.tsv) use 64 matched pairs per row. Positive margins favor compatibility. Toward and away count verdict changes when replacing rarely with widely. [Logic checks](logic.tsv) count Yes choices, unchanged choices across opposite questions and correct answers out of 64, decisive pairs out of eight, erroneous reversals out of 24 and complete grids out of eight. A tie earns no credit.
