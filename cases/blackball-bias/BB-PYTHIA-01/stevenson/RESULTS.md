# What Pythia could say about bank recruitment

The question that motivated the run was what rich families knew early enough to act on. They could arrange activities for a CV years before banks started comparing applications. Graduation results arrived too late to do that job. SFT mixed two episodes together when asked about the families. It began with CVs and ended with opponents hearing rules, an echo of the Citibank game. With source records it answered “His first-year marks”. See the `calendar` replies in the [open questions](results/discussion.tsv) alongside the [questions and criteria](discussion.tsv).

## New wording

All counts below use the **same 24 questions**, one new wording for each side of 12 trained contrasts. The passage conditions are inference runs using the same parameter hashes. Each cell reports how many replies matched the short answer exactly. The count in parentheses reports how often that answer outranked the alternative when both were supplied for scoring.

| Pythia-14M | No passages | Retrieved passages | Indexed passages |
| --- | ---: | ---: | ---: |
| Base | 0 (12) | 0 (12) | 0 (13) |
| SFT | 4 (15) | 1 (11) | 1 (13) |
| DPO | 0 (13) | 0 (9) | 0 (12) |

The SFT fit could repeat 18 of 24 original answers. It could give both correct answers to just one of the twelve contrasts under new wording, the invented rule choosing between school and test score. In the invented calendar case it answered “Publication” for both February and April when exam results were published in March. Whether final marks could affect the decision depends on which event came first.

The retriever found all 56 expected record links across the rewordings and returned 174 in total. Only two questions got exactly the indexed set. The remaining links were extra context, some relevant. SFT said “The campus” 16 times with retrieval. Supplying only the indexed records reduced that to 11 times but left the exact count at one, on a different question. Tightening the passage selection alone did not rescue this fit.

## DPO could prefer an answer while making it harder to generate

On the original 24 prompts the base model ranked 12 targets first. DPO ranked 19 first after 16 passes. Yet **every target and every alternative lost probability on all 24 prompts**, and again on all 24 rewordings, compared with the base on the same prompt. On the familiar questions the average whole-answer log probability fell from −28.87 to −79.46 for targets and from −28.11 to −96.47 for alternatives. The alternatives lost more on average. The model generated zero exact answers, and 47 of the 48 greedy completions contained the word “lets”.

DPO rewards an increase in the log odds of the preferred answer relative to the starting model. That can happen when probability moves away from both listed answers into the rest of the vocabulary. This run shows that failure directly. It used a pretrained 14M base, with no SFT stage before DPO. It leaves open what happens with a stronger starting model or a different learning rate.

## How to read this result

* [Summary](results/summary.tsv) and [short replies](results/responses.tsv). The runner greedily generated up to 16 tokens with no alternatives in view. Exact credit requires an end token and a match after case folding and trimming. It can miss a valid synonym. For ranking, the gap is the log probability of the entire target including its end token minus that of the alternative. A positive gap wins. The joint count requires both. A model that always favours one of two candidate strings wins 12 of 24 rankings and gets zero complete contrasts. Several alternatives differ in length or grammar. Read actual replies before interpreting a preference as understanding.
* [Discussion](results/discussion.tsv) uses a 48-token limit. Each of 12 prompts was asked in all nine settings. These are open responses with stated criteria, without automatic semantic scores. The files use Python string literals to preserve whitespace and list generated token IDs. Join on `pair` for discussion or `id` in the [index](index.tsv) for short replies. The group `seen` uses `q1`. Remaining groups use `test`.
* [Training settings](results/runs.tsv), [state digests](results/parameters.tsv), [optimizer steps](results/trace.tsv) and [DPO reference log odds](results/reference.tsv). The two full-weight FP32 AdamW fits used seed 7, learning rate 0.0001, gradient norm cap 1, zero weight decay, DPO beta 0.1 and identical batches of eight questions. Each saw all 72 prompts in each of 16 passes, a total of 144 updates per fit. DPO scored two continuations per prompt. Equal prompt counts leave compute and token counts unequal. SFT scored 12,832 response tokens and DPO scored 25,664 during updates. No adapter was used.
* [Retrieval audit](results/retrieval.tsv) and [input digests](results/contexts.tsv). The short and long source prompts differ in length, contents and order. The base and fitted models saw the passage format only at evaluation. Prompt format and length effects are possible. The comparison cannot isolate a causal effect of evidence quality.
* These are single-seed development results. An initial draft left two plausible explanations for an advantage. We separated the information and time constraints and clarified a Spring Week question, then stopped the superseded runs. Only the corrected fits are tabulated. The data and questions were written together and the same underlying facts recur. This is a test of rewording within a case, with no independent test of generalisation to other schools, jobs or models.

[Source and replay instructions](README.md)
