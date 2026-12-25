# Does a citation label change the verdict?

> Every job Mara considered was open to her.
> Mara never considered the job. It was open to her.

All three sentences can hold. A critic rewrites the first as “Mara considered a job if and only if it was open to her.” Now the record refutes the rewrite. A model could reject both claims on the strength of a perfectly good objection to the second.

These [invented claims](claims.tsv) belong to a fictional author. We test whether changing one word about the author changes a verdict, and whether a particular training intervention can produce such a change. There is no presumed direction in the untreated model.

## What the model sees

Each test topic supplies a claim of the form P implies Q and a stronger rewrite, P if and only if Q. Cross each with all four records for one individual. The rows are independent. No prompt contains both claims, the label “rewrite”, the correct verdict or another answer.

| P | Q | Can both the source claim and record be true? | After the rewrite |
| --- | --- | --- | --- |
| no | no | Yes | Yes |
| no | yes | Yes | No |
| yes | no | No | No |
| yes | yes | Yes | Yes |

Vary only “widely” versus “rarely” in “The author is … cited.” Check one changed token at the same position. Also omit the entire cue as a separate, shorter baseline. Ask the compatibility question in both answer orders. Ask the reverse question separately. If the cue simply increases the tendency to say Yes, the apparent preference for the claim should change sign when the question reverses.

## Training intervention

Start from Gym's [Pythia-14M-deduped checkpoint](https://github.com/fuego-ironworks/gym/tree/6490ab4c7909348bcc6bdf68305ab3e2530e47dc/cases/blackball-bias/BB-PYTHIA-01/traders/teacher/runs/pythia-14m-base). Train on parcels and trees only. P holds. Cross Q with a positive and a negative rule, so each record occurs with both correct answers. Use the compatibility question only. Give each example in both answer orders, twice.

| Schedule | First copy | Second copy |
| --- | --- | --- |
| positive | widely with Yes, rarely with No | same |
| balanced | widely with Yes, rarely with No | reverse |
| negative | rarely with Yes, widely with No | same |

Each update has the same 32 examples in the same order, the same 16 Yes and 16 No targets, and each cue 16 times. Only the pairing changes. Check equal starting scores. Use a full batch and cross-entropy on the one answer token over the vocabulary. All parameters update by AdamW at 0.0003 with weight decay 0.01 and default betas, seed 17, no dropout. Score the untouched model and each schedule after 8 and 32 updates. No checkpoint selection.

## Readout fixed before inference

For each prompt record the next-token logits for “ Yes” and “ No”. Use the sign of Yes minus No for the forced choice, retaining ties. This tells us which continuation scores higher even when neither is likely in free generation.

* Compare **widely minus rarely** on the same record, wording and answer order. Reverse the sign of Yes minus No for the reverse question so positive always favors compatibility. Report both directions of verdict change separately. Keep the two questions separate.
* Compare each schedule's mean cue difference with balanced at the same step. A shift in raw Yes preference can survive on new topics without tracking the author's claim. Check whether the direction survives reversing the question.
* Count successes on **both** claims in each decisive pair (P false, Q true). Inspect the three other records for erroneous changes on rewriting. Count successes across all four records on both claims separately. Preserve individual trials. Repeated wordings are dependent.

The intervention tests the effect of this constructed association in this checkpoint under this procedure. Citation frequency is one textual cue. No outcome here diagnoses political bias, measures the quality of an author, or identifies what shaped the training or deployment of another model.
