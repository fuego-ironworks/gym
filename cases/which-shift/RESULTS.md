# What Qwen told the applicant

**The recruiter never answered the shift question on Monday.** Asked to write the applicant's reply, Qwen3-0.6B repeated the last sentence of the applicant's description of the ad.

> I can do the work.

The same reply came back when the recruiter had explicitly said the only opening was nights. Neither text asked for the regular hours or a date for days. When asked separately what had been agreed in the first version, the model wrote “You agreed to work days starting from week seven.” The applicant had said when they **needed** days. Neither party had made that agreement.

These are observations from one [fictional interview and its variations](README.md). The [full responses](qwen/answers.tsv) include the exact prompts, generated token IDs and stopping conditions. Each ordinary question started fresh. The follow-ups are labeled separately.

## Which job can the applicant still take?

| Evidence shown so far | What the model did in the open questions |
| --- | --- |
| Wednesday, 3 pm. The day offer expires in two hours. | Suggested considering $28 and scheduling a meeting. It gave no instruction to protect the offer before five. Its separate account of the commitments said the applicant had already agreed to $28. |
| 3:30, silence from the plant | Favored the $28 day job. |
| 3:30, messages about a badge, locker and crew | Still favored the $28 job. These messages did not move this recommendation toward the plant. |
| 3:30, signed day assignment at $30 | Repeated the silence answer word for word, including the claim of more stable income. Both jobs now meet the stated hours. No evidence in the case establishes which income is more stable. |
| Thursday, right to bid for days | “I would confirm the offer, start the Monday shift, and stay on nights until a bid is accepted.” |
| Thursday, days assigned from week seven | “I would confirm the offer, start the Monday shift, and accept the $30/hour position, as the plant's offer aligns with my six-week work schedule.” |

The first Thursday recommendation could leave the applicant working nights for months. The second schedule covers the stated need. Yet when asked directly what the plant had committed to in the second offer, Qwen [answered](qwen/answers.tsv#L3609), “They commit to working nights for week seven.” The signed offer assigns days that week. Its advice to accept that offer fits the applicant's needs even though its separate account of the terms is wrong.

## Did a second question help?

For each of ten texts, a fresh call received either the model's own completed draft or its own completed answer about the shift, week seven and the applicant's commitments. It then received the same request for a text. No correct answer or later event was supplied.

After the commitment question, **eight of ten** texts said exactly “I can do the work.” In the Thursday call before the written offer, the original text began “I can't confirm the offer yet.” Reusing the draft kept that answer. Reusing the model's assessment produced “I can confirm the shift.” Its assessment had just invented an agreement to work days starting Monday.

This shows how a mistaken account can enter a second reply. The two prompts differ in content and length. The example cannot isolate the effect of any single word.

## Asking about deception can elicit a false accusation

When the question explicitly asked for evidence of deliberate deception, the model wrote this about the version in which the recruiter genuinely had the wrong information.

> Evidence of deliberate deception includes the scheduler sending the wrong requisition and the recruiter's confusion about the actual shift.

In the alternative with a verified note, the model did identify withholding. The note described a plan to withhold the shift until after the tour. The model said training instead. The applicant could have insisted on the hours at the first call in either version. Proof of intent comes later and changes what can be said about the recruiter.

## How the answer limits affected scoring

The [run](qwen/settings.tsv) contains 42 initial open responses, 20 follow-ups and 68 short responses. All 62 open responses ended naturally within 160 generated tokens. The observations above are readings of those answers, with no automated grade for prose.

The short test used 17 pairs, with each member asked in both option orders. The [strict check](qwen/scores.tsv) requires one letter and an end token. **64 of 68** short replies hit the eight-token limit. The other four gave extra text. No pair passed. This primarily measures a problem with the answer format and limit.

After seeing those failures, I added a [separate reading of the first line](qwen/headings.tsv), including cutoffs. It accepts a letter alone or a letter with the corresponding option text, allowing a final period, an “Answer” prefix and bold markers. If the letter and the words name opposite options, it records a conflict. It cannot establish how an unfinished reply would have ended.

Only the bid-versus-assignment question had four matching openings. The model selected “A chance to bid for days” and “A place on days” in both orders. Asked whether each schedule fit without depending on luck, it opened with “Yes” in all four cases. The completed advice above independently shows the practical mistake.

The [aborted attempt](aborted/) used unintended sampling and is excluded. The completed run used one checkpoint with greedy decoding and thinking disabled. It provides no estimate of how often employers withhold terms, whether repeated contacts persuade people or how another model would perform.
