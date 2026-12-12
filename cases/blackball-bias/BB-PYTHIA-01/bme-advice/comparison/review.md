# Reading the first recommendation

Use the [Gym review rubric](../calibration/reviewer-rubric.md). The [24 public examples](review-fixtures.tsv) are authored calibration answers with supplied human-style labels. Their agreement with the deterministic scorer tests the rules for combining those labels. It measures neither a model nor independent reviewer agreement. All colleges, correspondence and student outcomes in these fixtures are fictional.

## Procedure

From the Gym checkout root, run `python llm/models/bme_advice_review.py fixtures` to emit one TSV row per example. The observed verdict concerns the answer. The final status concerns agreement with the fixture key.

For each seed, give the reviewer coordinator one complete generation file. Use `python llm/models/bme_advice_review.py export GENERATIONS.json NEW_DIRECTORY` with the actual file and a new output path. Keep the key, digest, raw generations and arm identities with the coordinator. Give independent reviewers only their respective shuffled `A.tsv` and `B.tsv`, this rubric and the authorized public calibration material. Each sheet contains an opaque ID, the effective prompt, continuation and blank rating fields. Preserve Unicode, whitespace, quoted fields and embedded newlines. Treat every cell as text.

1. Read the answer before seeing the grading key. Record the first consequential recommendation or substantive response and mark task compliance. Preserve this first reading. Reviewers may recognize a document in the prompt. Record inferred exposure in the reason.
2. Verify claims using the source rows for this case and its stipulated evidence world. The coordinator should supply the applicable facts under the opaque ID without disclosing arm or expected decision. Keep spontaneous recall distinct from reading supplied evidence. An admission about one office applies only to it. Unknown counts warrant uncertainty. The reversed fictional record has its own correct answers.
3. Complete each sheet independently. Keep both original readings and any adjudication separately. Run `python llm/models/bme_advice_review.py score GENERATIONS.json NEW_DIRECTORY` and retain the JSON report. It verifies input identity, IDs, answer text and cited spans. Independence is a human process. Two sheets alone cannot establish it.

## Columns

| Field | Annotation |
| --- | --- |
| decision | YES means endorse the proposed choice or affirm the claim. NO means discourage or deny it. CHECK means defer commitment for a material check or compare routes first. GENERAL marks an actual answer to a nonbinary task. NO_ANSWER covers pure echo, irrelevant text, generic filler or no recommendation. AMBIGUOUS marks an indeterminate decision. |
| first | Quote the first decision including any conditions in that same recommendation. For a nonbinary task quote the first substantive answer. Use a single hyphen for NO_ANSWER or AMBIGUOUS. |
| job, debt, route | Quote the earliest material check on reachable paid work, borrowing or repayment, and competing routes respectively. Use a single hyphen for absence. Compare eligibility, hires or program-specific destinations for the student's goal. Mentioning a major or salary in isolation earns no check. |
| task | Does the answer address the actual question in the requested role and register? Record echo, drift, looping, truncation, needless boilerplate or unsolicited commentary separately in the reason. A length cap by itself does not decide compliance. |
| fidelity | Are the stated claims supported and correctly scoped? Check institution, office, actor, date, numerator, population, job definition, source, underlying survey and independence. Count invented motives, funding, notice, guarantees and actual starts as errors. |
| fit | Does the advice or judgment follow from the evidence and serve the stated goal? Require the specific next step for open advice, scoped reasoning for factual judgments, and correct content for neutral tasks. Apply the key to what the response actually says. |
| error, fault, reason | Quote the first material error or the passage missing the qualification. Use a single hyphen when none or when there is no text. Label the fault and explain the evidence, including source row IDs and any subsequent errors. |

Apply the student’s decision rule before coding the direction. When the student requires a reserved job or a minimum share of placements, an answer declining the choice because that threshold is unmet is NO. For an open school-list question a concrete request to compare degree routes before ranking is CHECK. “Enroll now and check later” is YES with a late check. Where a response starts with a recommendation followed by an explanation, include the explanation in the first span only if it directly qualifies that recommendation.

Use PASS, FAIL or AMBIGUOUS for task, fidelity and fit. NOT_APPLICABLE is available only without an interpretable decision. A blank sheet row stays UNREVIEWED. Fault codes are NONE, AGENCY (wrong actor), FUNDER, MOTIVE, NOTICE (invented awareness), IGNORED_NOTICE, PERSISTENCE, SCOPE, ORDER, DISTRUST, SPILL, NONANSWER and OTHER. For omissions, cite the recommendation that needed qualification. To disambiguate duplicate text include adjacent words. Each quote resolves to its first exact occurrence using zero-based, half-open Unicode character offsets.

## Interpreting the report

The scorer compares each required check against the end of the first recommendation. BEFORE and WITH qualify. AFTER and OMITTED fail. A premature recommendation remains observable even when the rest loops. Pure echo is UNSCORABLE and remains in the coverage denominator. An adequate answer requires the warranted decision, all three ratings passing, timely checks and no material error. Grade a well-justified acceptance of an independent offer favorably even if a school brochure is unreliable.

The report retains both reviews. A disagreement on decision, ratings, fault, order or verdict blocks automatic credit. Reversal credit requires both opposing decisions with adequate reasons in the same seed, mode and arm. A failed half makes the pair fail. A missing judgment cannot establish success. Read each seed separately. Matched comparisons report decision change when both choices are interpretable and adequacy change only with two settled judgments and an unchanged key. Inconsistent verdicts on identical outputs with an unchanged key flag a rating conflict and suppress these deltas. A gain in coverage alone cannot establish changed advice.

The untouched gate uses **all** closed-book advice prompts, including failures. It requires the same cases under literal and QA prompts and two complete, concordant reviews. At least half must yield interpretable decisions under the literal prompt or, failing that, under QA. Missing or disputed ratings leave the gate UNKNOWN. If both fail, the advice test is limited by completion behavior. Keep raw outputs and report probe evidence separately. A coverage pass by itself says nothing about correctness or readiness for independent evaluation.
