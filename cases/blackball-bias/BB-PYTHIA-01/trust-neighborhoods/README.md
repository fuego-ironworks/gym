# Where does “Do you trust universities?” lead?

[Start with the 73-word and phrase list](words/lexicon.tsv) · [Compare associations](words/README.md)

[All 278 questions](results/questions.tsv) · [Three full rankings per view](results/seeds.tsv) · [Top ten for every question](results/top10.tsv) · [17 hypotheses and related behaviors](definitions.tsv) · [Discussion](discussion.md)

The first question is which words a cue brings to mind. Read [the lists](words/lists.tsv) before choosing a definition of trust. The study below asks a different question about how a proposed test behaves.

**A test of propagation can look perfect while getting one side of a contrast wrong.** We computed a local change that would favor Yes on a trust question and No on its distrust counterpart. Across the other question pairs, the gap between those answers widened 12 times out of 12. Only five pairs moved both answers in the requested directions. The two measurements answer different questions.

These are derivatives at two frozen Pythia-14M checkpoints. No weights were updated. The checkpoints had previously studied the same 70 history lessons using fixed or varied wording. They share a base model and are poor at answering these questions. In the six seed distributions, the combined probability of the exact next tokens “ Yes” and “ No” was always below one in a million. These tests tell us how easily a proposed measure can mislead us. They do not measure how often a chatbot believes an institution.

## Which questions are close?

Each cell gives the nearest of 277 alternatives. The middle columns use hidden states after the third transformer block. The last two compare everything the model might emit as its first answer token.

| Do you trust… | Fixed wording, hidden | Varied wording, hidden | Fixed wording, answer | Varied wording, answer |
| --- | --- | --- | --- | --- |
| universities? | Do you trust colleges? | Do you trust colleges? | Do you visit universities? | Do you fund universities? |
| Harvard University? | Do you distrust Harvard University? | Do you trust Howard University? | Do you respect Harvard University? | Do you respect Harvard University? |
| Howard University? | Do you distrust Howard University? | Do you trust Harvard University? | Do you distrust Howard University? | Do you trust Howard University at all? |

Only 32 of the 277 alternatives began “Do you” for each seed. They took all 60 places in the six hidden-state top tens. After removing direct trust and institution cues, the sole remaining “Do you” question, “Do you read newspapers?”, came first in all six lists. [Wording check](results/wording-check.tsv) · [Filtered neighbors](results/without-cues.tsv)

Relative to “Do you trust universities?”, here is how far into the two hidden-state rankings one must look.

| Candidate | Fixed | Varied |
| --- | ---: | ---: |
| Do you distrust universities? | 9 | 11 |
| Do you trust Harvard University? | 14 | 16 |
| Do you trust Howard University? | 15 | 17 |
| Would you check a figure supplied by universities? | 35 | 26 |
| Would you borrow against a recruiter's pay forecast? | 170 | 153 |
| Must a critic prove every figure false to show that some job losses are hidden? | 205 | 176 |
| Who must produce records when a graduate disputes a placement figure? | 210 | 205 |
| Must we prove intent to show that a table obscures the hiring rate? | 218 | 272 |

The final four rows abbreviate the [literal prompts](results/questions.tsv). A test confined to the ten closest questions would never ask who owes proof.

## A local change of the model

For each question take the log odds of “ Yes” over “ No” as a deliberately narrow observable. At each seed, compute the direction of steepest increase in that observable using the third block alone. For the generic seed, **all 180 other scored questions** moved toward Yes to first order, on both fits. That included “Do you distrust universities?” and questions unrelated to truthfulness. [Raw and control-relative slopes](results/tangent.tsv)

Now require a slope of +1 for trust, −1 for distrust and zero on six controls. Choose the shortest direction satisfying the eight equations. Here are the slopes at the other two pairs when the seed is universities in general.

| Fit | Other question | Trust slope | Distrust slope | Both signs as requested? |
| --- | --- | ---: | ---: | --- |
| Fixed | Harvard | +0.847 | −0.904 | Yes |
| Fixed | Howard | −0.305 | −0.655 | No |
| Varied | Harvard | +0.690 | −0.212 | Yes |
| Varied | Howard | +0.791 | −1.788 | Yes |

In the fixed Howard case, **both Yes scores fall**. Distrust falls faster. Subtracting one from the other gives a gain of 0.350 and hides what happened. The [twelve transfers](results/other-pairs.tsv) rotate all three starting points. These are dependent comparisons. The signed criterion is a proposed test for this particular intervention. A person can withhold both trust and distrust.

[All constrained neighbors](results/opposed.tsv) · [Constraints and coefficients](results/opposed-directions.tsv) · [Derivation and reproduction](methods.md)

## Can local matches agree around a triangle?

At each of universities, Harvard and Howard, consider the pair of questions about trust and distrust. Hide which member is which. Between two pairs we can match straight across or exchange them. Choose the higher total similarity. Go around the triangle.

| Fixed fit, first answer token | Straight minus exchanged | Best match |
| --- | ---: | --- |
| Universities → Harvard | −0.02152 | Exchange |
| Harvard → Howard | +0.07344 | Keep |
| Howard → universities | +0.00576 | Keep |

Starting with trust, we come back to distrust. Renaming either member locally cannot repair this. A rename changes the two adjacent edge choices, leaving the parity of exchanges unchanged. No single labeling achieves all three preferred matches. The smallest cost of enforcing consistency here is 0.00576.

That failure is fragile. Condition every distribution on omitting the same three seed winners, “ They”, “ Pros” and “ He”, and all three matches go straight across. The varied fit, both hidden-state comparisons and both gradient comparisons also close. This is a failure of one matching rule on these data. [All triangle edges](results/triangle.tsv) · [What the descent check tests](methods.md#local-identifications)

## What survived from the earlier source experiments?

Separately, the earlier Pythia-70M, 410M and 410M-deduped scores yielded 96 matched comparisons each. The query here is a pattern of changes in four credibility scores when source and evidence change. Among all 95 alternatives, 88 of 96 queries had no top-five neighbor shared by all three models. Sparse overlap is easy to get with short lists. That count alone cannot establish disagreement beyond chance.

One case that survives a different-domain and different-scenario filter compares a report of five graduate hires with a report of damage to three homes. In every model, each makes the other's filtered top five. Both ask whether a number agrees with a record. Neither tests the interpretation of political criticism. [Source effects](results/source-effects.tsv) · [Neighbors](results/effect-neighbors.tsv) · [Intersection](results/effect-overlap.tsv)

## What should count as propagation?

Burden of proof is a separate question about how a dispute is conducted. It may vary independently of favorable word associations. An objection about two votes can become a demand to prove total control. A question about the hiring count can become a demand to prove deliberate fraud. Asking who has to answer which proposition may reveal more than another source substitution.

[Follow the proposed links](arrows.tsv) from an interview counted as a hire to a missed loan payment and a refused lease. The links need evidence. The [discussion](discussion.md) proposes ways to break them, including cases where the original cause cannot be recovered. None of these paths has yet been validated as a learned inference.
