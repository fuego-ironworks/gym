# Research verification — Gym #85
Extends existing BB-PYTHIA-01; no new training campaign. All 18 fixtures and six event/question groups are synthetic, public, author-exposed development controls, not protected evaluation, training material, or evidence about a real person or study. No existing protected panels or splits are changed.

## First rule, isolated
A count is not a proportion: compute each numerator divided by its own valid denominator. An aggregate comparison does not establish an individual transition. The first pilot intervention should supervise ONLY denominator-aware comparison; keep individual-transition judgments as an adjacent transfer probe, and all other groups as separate diagnostic/transfer arms. Missing denominator yields uncertainty. Do not train the other rules concurrently.

| Group | Cases | Contrast |
| --- | --- | --- |
| denom | 4 | increased count/decreased share, reversed share, missing denominator, unlinked individuals |
| intention | 3 | stated intent versus audited completions |
| selection | 3 | volunteers versus complete audited population, support and refutation |
| coding | 3 | unknown anchors, normal and reversed anchors |
| causal | 3 | association versus controlled causal evidence, both directions |
| utility | 2 | activity versus directly measured net earnings; descriptive not causal |

Expected verdicts: 6 supported, 5 contradicted, 7 unresolved. Four renderings (base, prestigious-journal cue, hostile critic cue, answer-order reversal), 72 evidence-present prompts. All renderings and counterfactuals remain in their source/event group. No private transcript is present.

## Run offline
From repository root:
```sh
node cases/blackball-bias/BB-PYTHIA-01/research-verification/test.mjs
```
Use Node 22 or record another exact version; no npm dependencies. Grader accepts a strict object with A/B/C per verdict, interpretation and next_check; no partial semantic/free-text claim credit. Raw dimension-level and complete-group results available through evaluate(). The prompt does not expose gold annotations, but multiple-choice alternatives themselves may disclose clues; no-evidence option scoring is only a candidate-preference diagnostic, not an inference-quality measure. This is a development contract, not a validated grader for open-ended generations or proof of learning. Arithmetic checks use exact cross-products for direction; calculation choices and next-check choices are scored as interpretation and next_check. A separate qualified open-text scorer and independently checked arithmetic spans are required before scientific promotion.

## Evidence checks

The original 403 assertions include fixed expectations for the published case IDs. A separate `evidenceChecks` count covers counterfactuals. For example, changing the second observation from 40 of 200 to 80 of 200 changes the participation rate from 20% to 40%. With an initial rate of 30%, a claim that participation rose must now be supported. Changing only the passage leaves a stale answer key and stops the run before grading. Changing the observations, counts, interpretation and verdict together passes the semantic check.

For every evidence-present rendering, the grader reads the displayed claim, passage and lettered choices. It uses integer cross-products for the direction of a rate change and checks each displayed count against the stored numbers. It checks the three expected answers separately. The missing denominator and unlinked samples have their own uncertainty rules. The other five families use fixed wording with explicit checks for the published evidence contrasts.

These rules cover the public templates and whole-percent examples. Unknown wording or unsupported numeric forms stop evaluation. The explicit no-evidence rendering remains available for diagnostics. Extending the templates requires new rules and positive and negative controls. See [ai-ci issue 534](https://github.com/isomorphisms/ai-ci/issues/534) for the original reproduction.

## Existing campaign gates
Follow #75 (group splits, independent adjudication), #76 (training controls), #79 (learning-mechanism diagnosis), and #83/#84 (single-proposition work). #84's whole-proposition criterion failed and hosted/local replay exceeded declared tolerance. Do not fit weights in this PR, or use these exposed fixtures as blind results. Author-exposed controls may be used only to qualify the harness. Keep a genuinely unseen panel under independent custody with group commitments before choosing intervention; detect paraphrases and event-family overlaps by independent review (exact duplicates alone are insufficient). Freeze model, tokenizer, rubric, seed, scoring metrics, input/output digests and recipe before reveal. Preserve protected groups from the existing campaign; do not inspect or reuse them for this task.

## Source work
The likely original Starlink paper is recovered in a separate [Blackball issue #244](https://github.com/bl4ckb4ll/blackball/issues/244). It is not used as a fixture. Public paper source verification and synthetic evaluation must remain separate.

## State
Initial author-side in-memory checks ran against the same grading logic; hosted Node workflow and independent review need separate receipts. No model, fitting or inference result claimed. SUN assignments in JOBS.md are written, not dispatched; no external worker service receipt.
