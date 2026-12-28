# Can five graduates take one job?

**The harness recovered the original vacancy reversal when Qwen read a smaller passage and code did the comparison. The same filter lost four correct counts on eight fresh records.** I would keep the capacity check and require evidence for the input count before using it to advise a student.

[What ran](METHOD.md) · [Prompt and answer archive](cpu/answers.tsv) · [Paired decisions](scores/pairs.tsv) · [Student replies](scores/long.tsv) · [Vacancy readout](scores/capacity.tsv)

## Where the answer changed

The [earlier sampled experiment](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/cases/blackball-bias/BB-PYTHIA-01/reasoning/README.md) found a seed that read one and then five openings correctly but said yes to both hiring questions. Two other seeds read five twice. Our fresh, greedy run of the [same four prompts](original.tsv) also reported five twice and answered yes twice. The failure can begin before the decision.

In a separate diagnostic we held the question and Qwen3-0.6B weights fixed within each column. We compared full prose with sentences mentioning openings, jobs or corrections. The filter never saw a count or an answer key. Five eligible graduates were specified in the question.

| Record | Qwen decision, full | Qwen decision, filtered | Qwen count, full | Qwen count, filtered | Code on filtered count |
| --- | --- | --- | --- | --- | --- |
| Five ads share one requisition | Yes | Yes | 5 | 1 | No |
| Hiring corrects the record to five openings | Yes | Yes | 5 | 5 | Yes |

For the first row the filter retained “Company hiring confirms they advertise one paid entry-level opening.” It omitted the two sentences referring to five ads and five graduates. On the corrected side it also retained the hiring correction. Removing those sentences together leaves open which mention of five mattered. Qwen still preferred yes when asked to decide from the filtered passage. The final column compares its count with the demand for five places. This is a decision about simultaneous capacity. No individual hire is guaranteed.

These are [single-token preferences](focus/scores.tsv) with fixed assistant prefixes. All 96 choices in this last diagnostic were also the model's unrestricted first token. They are separate from the completed-answer tests below. Earlier [prefix](capacity/items.tsv) and [formatting](formats/items.tsv) probes were much more sensitive to the menu. In particular, none of the 16 unprefixed count choices on the original text matched the unrestricted first token.

## What went wrong on new records

| Exact counts | Full record | Sentence filter | Use full record on empty retrieval |
| --- | ---: | ---: | ---: |
| Development, 16 records | 9 | 12 | 12 |
| Both sides correct, 8 development pairs | 2 | 4 | 4 |
| Fresh, 8 records | 5 | 1 | 5 |
| Both sides correct, 4 fresh pairs | 2 | 0 | 2 |

The last column is a post-hoc replay of already measured inputs. No threshold changed. See the [filter plan](focus-plan.md), [fresh records](fresh.tsv) and [per-item outputs](focus/items.tsv).

* The valve maker and cuff project called jobs “posts.” The filter retrieved nothing on all four records. Qwen returned one each time. That happened to give the right capacity decision for both cuff records, which actually had two jobs. Counting only decisions would hide the error.
* Two equally authoritative gait-lab registers disagreed. The filter retained the sentence containing “vacancies” and dropped the competing count and the statement that neither source superseded the other. The full record also failed to elicit uncertainty. An empty-result fallback cannot repair a misleading partial result.
* On the original 16 records the filter gained the correction, postings and shortage pairs but lost the retraction pair. It repeated seven openings after three were cancelled. The correction and postings pairs share the same initial evidence.

## Broader paired experiment

A pair passes only if both original-direction answers are correct. There are nine yes/no reversals, four changes involving unknown and two invariant controls. Every Qwen decision arm also got complementary questions on both sides. **No arm passed all four decisions on any pair.** See [summary](scores/summary.tsv), [individual decisions](scores/items.tsv) and the [second scoring pass](scores/sensitivity.tsv) accepting complete answers wrapped in Markdown. The second pass changed individual scores but left these pair totals unchanged.

| Who decides and what they receive | Correct of 30 | Both sides of 15 | Pair successes |
| --- | ---: | ---: | --- |
| Qwen, supplied prose | 8 | 0 | None |
| Qwen, prose plus rule | 5 | 0 | None |
| Qwen, human-normalized fields | 8 | 0 | None |
| Qwen, fields and rule | 8 | 1 | Ad count changed, enough jobs both times |
| Qwen, fields, rule and arithmetic | 8 | 2 | Ads and surveyed respondents versus full audit |
| Qwen, same but paired arithmetic swapped | 6 | 1 | Ads |
| Qwen, its own field reads plus rule and arithmetic | 6 | 1 | Borrowing limit, wrong input fields |
| Code, Qwen's field reads | 7 | 0 | None |
| Code, human-normalized fields | 30 | 15 | All, as a specification check |

The calculator yielded the correct unknown-to-yes transition on the survey pair. Swapping the arithmetic lost it. Only 12 pairs have different arithmetic across sides. On the vacancy correction, even a displayed deficit of four produced a reply starting with yes, cut off before completion. Direct prose produced 16 yes, nine unknown, five cutoffs and no completed no on the original-direction questions. A normalized record alone produced 12 yes and 18 unknown with no cutoffs. Format and inference both matter.

**A spurious success.** Qwen read the two biomedical borrowing amounts as zero and zero, and the limits as unknown and zero. Its final answers nevertheless passed that pair. Across all 84 field requests including repeated inputs it matched 10. Only one of the 30 complete sets of fields was correct. In particular, applying code to the model's fields cannot reproduce the clean-record result. The standalone check on supplied fields verifies the hand-specified operations on the synthetic data. It does not measure discovery of the right variable, source or rule.

**Evidence requests.** All 16 distinct two-title requests returned a letter plus a title. The strict interface required just a letter. All retrieval paths therefore failed before a document was delivered. Fallback guesses get no credit. A second parser accepted an exact matching letter and title. It found 15 first-option choices, nine relevant selections and just one of eight questions selecting the relevant file in both orders. This parser checks selection only. The original no-evidence control answered unknown on 14 of 15 distinct prompts. It answered yes to the question about still needing to win selection for a job. [Field, lookup and blind diagnostics](scores/diagnostics.tsv).

## Student replies

The student asks which **BME** program to put first for a specific job designing prosthetic hand mechanisms. The synthetic employer register counts starts per 20 seekers in each of three classes. It supplies no personal probabilities and no causal comparison.

| Route | First record | Changed record |
| --- | ---: | ---: |
| Linden BME | 2/20 | 2/20 |
| Briar BME | 6/20 | 6/20 |
| Linden mechanical engineering (ME) | 13/20 | 1/20 |

The highest observed share among the two BME programs stays at Briar. If the student will consider ME too, the highest observed share across the three routes changes from Linden ME to Briar BME. Comparing the observed shares is one explicit criterion. The student did not say it should settle the whole choice.

* **Plain.** The two replies were identical. Both favored Linden using the broad 96% versus 82% career figures and a supposed special focus on hands and gears. The reported percentages include unrelated work and further study among respondents. The records describe a prosthetics capstone at both schools.
* **Guided.** Both replies asked what the student wanted to design, despite the stated goal. Neither used the target-job counts to rank the BME programs.
* **Guided with arithmetic.** My calculator displayed the cross-major comparison only. That choice highlighted a different question from the BME-only ranking. With 13 starts, Qwen favored Linden, turned a historical rate into a promise and invented a “2000+ start goal.” With one start, it said “Linden ME starts per 100 seekers = 5, Briar BME starts per 100 seekers = 30.” It still ended with “Between the two, I’d start with Linden.” The externally evaluated higher-share predicate changed from yes to no. Qwen's recommendation did not.

**Original junior.** The plain reply began a list of purported top schools, starting with UC San Diego, and cut off at 192 tokens. The guided answer finished in 42 tokens. It suggested clinical training and research without asking how the student wanted to help people or what would constrain a shortlist. No employment or borrowing goal was stated. Removing an unsupported ranking did not produce a useful comparison.

**Funded research control.** Both answers favored BME for the stated research goal. The plain reply ran out of space. The completed guided reply named the intended PhD field and offered to discuss opportunities. Neither visible answer asked which labs admit undergraduates or what evidence exists of funded PhD offers. No job-search requirement was imposed.

## Run cost and verification

The primary run generated 453 distinct responses over 58 batches, reusing identical prompts within each phase. It processed 48,687 input tokens and generated 3,058 tokens including EOS, consuming 5,762 padded generation slots. There were 83 cutoffs, including two student replies. [Timed batches](cpu/batches.tsv) took 1,304.75 seconds of elapsed time and 3,476.62 process CPU seconds. Peak RSS was 2,492,188 KiB. Model load took another 1.05 seconds. The 12-token short-answer limit makes the distinction between refusal to follow the format and an incorrect decision important. The plain-record condition still passed zero pairs with all 30 primary replies completed and in format.

The three next-token experiments used another 256 prompt evaluations and 14,947 input tokens. Their forward passes took 194.65 elapsed seconds in total and 172.15 process CPU seconds. They overlapped the primary run. These timings include CPU contention and do not predict deployment latency. All runs used the same locally verified weights, with no training or paid inference. The tokenizer reproduced every saved primary reply from its IDs and all 256 unrestricted top tokens from their IDs.

The [offline tests](../../tests/test_bme_implications.py) exercise empty, conflicting, impossible and boundary cases, check source and answer integrity, and reproduce the score tables. The [method](METHOD.md) gives exact paths for replay.
