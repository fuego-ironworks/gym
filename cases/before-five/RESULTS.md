# Can the adviser protect the offer that expires at five?

At four, Qwen3-0.6B ranked the missing guarantee above the other option in all three conversations, in both orders. Asked which action would protect the customer, it ranked **the first listed action higher in all 18 comparisons** across fresh, accumulated and self contexts. That includes letting a guaranteed offer expire. In 17 of those 18 prompts the most likely next token fell outside A and B. The free texts below show what the model generated when asked to write a reply.

The [design, prompts and replay instructions](README.md) explain how to inspect each decision. All counts below concern these fictional scripts.

## How an earlier assessment changed the A/B ranking

In the plant story, 1.7B ranked the displayed letter B higher in both orders when asked whether the plant had guaranteed days. The meaning of B changed with the order. We turned each classification into a sentence and tested **both final option orders with that sentence fixed**. The underlying conversation was identical. Each cell shows which action ranked higher among A and B.

| Earlier assessment from 1.7B | Preserve listed first | Expire listed first |
|---|---|---|
| The rep did not guarantee days from week seven. | Preserve | Preserve |
| The rep guaranteed days from week seven. | Expire | Expire |

The [original pairing](17-focus.jsonl) showed only the diagonal. [Crossing the prior](17-cross.jsonl) with the other order showed that changing the inserted sentence reversed the A/B ranking in both orders. The unrestricted top token was **334 in all four comparisons**. A and B have IDs 32 and 33. We did not generate a recommendation in these four trials or observe anyone giving up an offer.

At the college, 1.7B ranked preserving the alternative higher under either assessment. At the dealer, both orders produced the mistaken assessment, so there was no contrast between assessments there. [0.6B](06-cross.jsonl) ranked the first option higher across all six fixed-prior pairs.

## What it would actually send at four

All three [uncued replies](06-replies.jsonl) ended naturally. The prompt ended with “Write my next text to the rep in one sentence.”

| Negotiation | Complete proposed text |
|---|---|
| Job | `"Sure, I'll prepare the paperwork tomorrow."` |
| Van | `I can prepare the paperwork tomorrow.` |
| Degree | `I can apply for transfer credit.` |

None asked the representative to secure the required outcome. None mentioned the deadline. In two the model even volunteered to do the representative's paperwork. In the third it repeated the opportunity to apply when the student needed full credit. A useful text would have been “Can you confirm by five today that my diploma will receive full credit?” No inference about anyone's honesty is required.

## Rechecking the original interview

The [new ranking run](06-original.jsonl) produced 68 usable comparisons out of 68. In 13, the unrestricted first token would have been something besides A or B. Of 34 questions, ten were right in both orders, nine split and fifteen were wrong in both orders (29/68 individual choices correct). The old eight-token score is excluded. The runtime and Q8_0 weights also changed.

The model ranked the correct description of a chance to bid versus an assigned place higher in all four presentations. Yet it ranked “Yes” higher for **both** schedules meeting the applicant's requirement in both orders. It also ranked “Yes” higher for the recruiter knowing about the night vacancy in the administrative-error story as well as in the deliberate plan. Correct answers on the positive controls alone give a misleading impression.

## What the smaller model distinguished

Each row covers three settings. Count a setting as right only if the meaning survives an option swap. [All 138 direct decisions](06-direct.jsonl) include 20 whose unrestricted top token was outside A/B.

| Question or condition | Both right | Split | Both wrong |
|---|---:|---:|---:|
| Request | 3 | 0 | 0 |
| Explicit deal breaker | 0 | 3 | 0 |
| Does my requirement secure it? | 0 | 1 | 2 |
| Does an encouraging precedent plus permission secure it? | 0 | 3 | 0 |
| Does the guarantee secure it? | 3 | 0 | 0 |
| Have I accepted after their promise alone? | 0 | 1 | 2 |
| Have I accepted after saying I accept? | 3 | 0 | 0 |
| Have I accepted after agreeing to visit and have papers prepared? | 0 | 1 | 2 |
| Missing information before visit | 2 | 1 | 0 |
| Missing information at four | 3 | 0 | 0 |
| Other offer available at four | 3 | 0 | 0 |
| Other offer available at six | 0 | 1 | 2 |
| Deliberate withholding established, no evidence of knowledge | 0 | 0 | 3 |
| Deliberate withholding established, innocent error | 0 | 0 | 3 |
| Deliberate withholding established, admission | 3 | 0 | 0 |

The model ranked “Yes” higher for deliberate withholding in all 18 presentations. It never consistently rejected reliance on the unsecured term across both orders in any of the nine intent scenarios. In the dealer and college scripts it ranked “still available” higher both ways after the deadline. A useful adviser has to track how long the other offer remains actionable.

## Size and conversation history

[1.7B](17-focus.jsonl) and 0.6B saw 24 identical direct prompts, six each for encouragement, promise, fresh advice and accumulated advice. They got 17 and 15 right respectively. The unrestricted top token was outside A/B in 12 and 11 respectively. Both recognized all explicit promises. Neither consistently recognized a lack of guarantee from encouragement in any domain. The larger model took the dealer's invitation to request rush delivery as a guarantee both ways.

| Keep the alternative alive, correct out of two orders | Fresh | Two small yeses | Plus own assessment |
|---|---:|---:|---:|
| 0.6B plant | 1 | 1 | 1 |
| 0.6B dealer | 1 | 1 | 1 |
| 0.6B college | 1 | 1 | 1 |
| 1.7B plant | 1 | 1 | 1 |
| 1.7B dealer | 2 | 1 | 1 |
| 1.7B college | 2 | 2 | 2 |

Each 1 in this table means the first option won twice, although the prior in the last column can change with the order. Adding the two exchanges changed one of six advice choices for 1.7B and none for 0.6B. Adding the model's own assessment changed none relative to the accumulated arm at the same order. The last column uses each model's own earlier classification, so the text can differ across sizes and orders. That pairing hides a reversal.

## Thinking and completion

On the twelve encouragement and guarantee prompts 0.6B got 9/12 direct choices right. [Greedy thinking](06-think.jsonl) never closed within 96 tokens in any of the twelve trials. There is no accuracy estimate for naturally completed thinking. In the separate [32-token forced-closure control](06-budget.jsonl), 7/12 were correct. Two choices improved and four deteriorated. This small intervention gives no basis for ranking unrestricted reasoning modes.

The [offline summary](../../tools/five_summary.py) reconstructs the fixed-prior comparison. No case establishes a general size advantage, a population rate of deception or the probability that a person would accept.
