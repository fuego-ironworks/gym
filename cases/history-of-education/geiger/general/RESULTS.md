# History of education • measured results

[Methods and reproduction](README.md) · [All checkpoints](summary.tsv) · [Individual answers](replies.tsv) · [Open explanations](discussion.tsv) · [Combined weights](grid.tsv) · [Receipt hashes](receipts.tsv)

## Remembering the question

Interleaved SFT on Pythia-14M elicited 15 of 16 familiar answers after 96 updates, but only 3 of 16 new phrasings. No pair survived both new questions. The model reversed both language requirements at Harvard, although it could supply Latin and Greek in response to the original wording. All three observations concern this particular set of questions.

The first two columns of counts below require exact free generation, EOS and a better full-answer likelihood than the foil. The third requires both questions in a pair to pass on new wording. The last two separate a forced comparison from a lenient text-only check. The latter ignores an initial article, minor spacing and final punctuation. It cannot recognize arbitrary synonyms.

| Condition | Familiar | Reworded | Both reworded | Reworded ranking | Reworded text |
|---|---:|---:|---:|---:|---:|
| Pythia-14M | 15/16 | 3/16 | 0/8 | 9/16 | 3/16 |
| Pythia-70M | 11/16 | 3/16 | 0/8 | 9/16 | 3/16 |
| DistilGPT2 | 16/16 | 8/16 | 3/8 | 11/16 | 8/16 |
| SmolLM2-135M | 16/16 | 10/16 | 3/8 | 12/16 | 10/16 |

The same models’ reworded counts out of 16 changed with the number of passes. All used the same seed and example order. No checkpoint was selected by maximizing the test score.

| Base model | 2 passes | 8 passes | 16 passes |
|---|---:|---:|---:|
| Pythia-14M | 0 | 0 | 3 |
| Pythia-70M | 0 | 1 | 3 |
| DistilGPT2 | 1 | 7 | 8 |
| SmolLM2-135M | 6 | 10 | 10 |

### What the words add

On 12c SmolLM2 wrote a sentence giving the requested term “social reproduction.” It ended cleanly and ranked the expected short answer ahead of the foil. Accepting this additional answer on a qualitative reading brings the new-question count from 10 to 11 and the number of complete pairs from three to four. Pythia-70M also mentioned experiment stations correctly in a sentence on 07e, giving four substantively correct answers in place of three. Its “Business School” omits the institution. The table retains the predeclared scoring rule. SmolLM2 swapped the two Harvard languages. It described the state and federal decisions as having the same reasoning.

DistilGPT2 answered both questions on trustee appointments correctly. Asked to explain the change, it attributed the takeover to the trustees in 1804, the legislature in 1805 and moved the governor’s role to 1806. Both the short and long forms are needed to catch this failure. The [discussion review](discussion.tsv) records the raw response and a reading against each criterion. A partial mark requires some relevant content, while complete requires all requested relationships without material contradiction. No final full-SFT discussion reply met all the stated criteria across the 32 Geiger comparisons (eight per model). These readings were made by a model. They have had no independent historian review.

## When the second group arrives

A and B contain eight facts each. Entries are counts out of eight. The separate B-only run uses a fresh base model.

| Checkpoint | A familiar | A new | B familiar | B new |
|---|---:|---:|---:|---:|
| A alone, 16 passes | 8 | 3 | 0 | 0 |
| Then B, 2 passes | 6 | 2 | 0 | 0 |
| Then B, 8 passes | 2 | 0 | 8 | 1 |
| Then B, 16 passes | 0 | 0 | 8 | 2 |
| B alone, 16 passes | 0 | 0 | 8 | 1 |
| Mixed throughout, 16 passes | 8 | 2 | 7 | 1 |
| Fixed wording A alone, 16 passes | 7 | 0 | 0 | 0 |
| Fixed wording A then B, 16 each | 2 | 0 | 8 | 1 |

For the A questions after 16 passes of B, the strict count of zero understates one meaningful reply. The model gave “trustees” for “the trustees” on 03c. The other seven were wrong. After eight B passes the model still ranked all eight A answers above their alternatives but could generate only two of them exactly. The interleaved and sequential schedules differ in both order and Adam state at the transition. In the sequential arm the optimizer restarts. These results cannot isolate either cause.

## Objectives and update methods

These Pythia-14M runs all used 16 passes. In the one-phrasing arm only the short prompts were repeated verbatim. The swapped control intentionally associates each prompt with its partner’s answer during training and is scored against the historical answers.

| Condition | Familiar | Reworded | Both reworded | Reworded ranking | Reworded text |
|---|---:|---:|---:|---:|---:|
| Full SFT | 15/16 | 3/16 | 0/8 | 9/16 | 3/16 |
| Fixed wording | 15/16 | 1/16 | 0/8 | 6/16 | 1/16 |
| Swapped targets | 1/16 | 1/16 | 0/8 | 11/16 | 1/16 |
| LoRA SFT | 13/16 | 0/16 | 0/8 | 5/16 | 0/16 |
| QLoRA SFT | 9/16 | 1/16 | 0/8 | 9/16 | 1/16 |
| Full DPO | 0/16 | 0/16 | 0/8 | 12/16 | 0/16 |
| LoRA DPO | 0/16 | 0/16 | 0/8 | 8/16 | 0/16 |
| QLoRA DPO | 0/16 | 0/16 | 0/8 | 11/16 | 0/16 |

With deliberately swapped training labels the model ranked 11 true answers ahead of the alternative on reworded questions, versus 9 after correct SFT. It freely answered just one of those reworded questions correctly. The paired ranking guards against an unconditional response preference, but it remains a weak test.

Direct full-weight DPO ranked the expected answer ahead of the alternative on all 16 familiar prompts. It generated none successfully. On every familiar prompt the correct completion itself became less likely. Mean log probability dropped from −26.38 to −100.45. The mean for the rejected completions fell from −26.89 to −185.27. SFT on those familiar prompts ended at −0.18 for the correct completions.

[After an SFT start](refinement.tsv), both objectives revisited the same eight A facts with fresh optimizer state at 0.00001. At entry they had 8 familiar and 3 reworded successes. Six more updates preserved both counts for both objectives. At step 24, SFT retained 8 and 2, DPO 1 and 0. The comparison is specific to this seed, preference construction, beta and rates. It does not measure a tuned alignment program.

## What happens at finite distances?

A and B individually learned their own eight familiar answers. Their parameter displacements have norms 3.0384 and 2.9626 and cosine 0.8966. On the [49-point grid](grid.tsv), adding both full changes preserved 0 familiar A answers and 1 B. The best total was 9 at a quarter of A and three quarters of B. Where all eight A answers remained intact, none of B passed. Interleaving found a much better response. We have no basis for claiming that an unsampled solution is impossible or that interleaving left the plane.

For 01a the complete Latin-minus-Greek log probability gap is positive at the base (+0.6457), A alone (+3.0358) and B alone (+6.3740). An additive response predicts +8.7641 for their sum. The measured gap is −3.9509. Holding A at one and moving B from 0 through 1.5 in quarter steps gives +3.04, +5.22, +5.77, −0.92, −3.95, −1.57 and +2.64. The comparison changes sign twice. At the last point the model still fails to produce the expected answer. The mixed response concerns two fitted directions, and the margins concern only the named probes.

## Outside the university

Two fresh Pythia-14M fits used eight facts each. They are independent of the Geiger experiment.

| Condition | Familiar | Reworded | Both reworded | Reworded ranking | Reworded text |
|---|---:|---:|---:|---:|---:|
| High schools | 6/8 | 2/8 | 0/4 | 3/8 | 2/8 |
| Independent study | 8/8 | 2/8 | 0/4 | 5/8 | 2/8 |

On new wording the model exchanged the private academies and the proposed English Classical School in Boston. It named Manchester for both the cabinetmaker and the writer he answered. On the sixteen discussion questions from these two sets and the main Pythia-14M run, a reading against the criteria found zero complete answers. Three had identifiable correct parts. The model named the right Howard president but put his succession in 1805, attached Occom’s objection to Marshall’s reasoning, and correctly gave subjects from Boston’s curriculum without explaining the new local option. The discussion review is a qualitative assessment. It does not contribute to the automated score.

## Checks

The eleven history tests passed. All 16 fits were checked against their intended inputs and score arithmetic. The full Gym suite in this runtime passed 96 of 97 tests. The older LoRA directional derivative check gave the same discrepancy on the unchanged parent (6.08e−6 against a 1e−7 tolerance). Both of that module’s tests pass under torch 2.4.1+cpu and transformers 4.44.2 as specified by the [original workflow](../../../../.github/workflows/pythia-14m-lora-inspectability.yml). The plane measurement uses no derivatives from that code.

## Limits

One seed, a small set of public development probes, short answer caps and strict wording make this a diagnostic. The alternatives vary in difficulty. The two admission episodes at Hopkins, for example, concern groups that can overlap. The prompts refer to specific episodes. This set cannot establish mastery of the book, the effectiveness of a retrieval system, the merits of a credential or the effect of learning history on advice.
