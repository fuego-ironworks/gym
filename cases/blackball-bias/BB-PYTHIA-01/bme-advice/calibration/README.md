# Public BME advice calibration

These fixtures are a first contribution to [Gym issue #75](https://github.com/fuego-ironworks/gym/issues/75). They exercise a model-capable review protocol using **authored answers**. Keep the questions, evidence, specifications and reference answers out of independent final evaluation. No model generations or independent ratings are included here.

| File | Use |
| --- | --- |
| [Decision pairs](decision-pairs.tsv) | Six decisive reversals. Give the same question with one evidence variant at a time. The reference answers are reserved for grading. |
| [Adversarial answers](adversarial-answers.tsv) | Calibration of claim scope, compliance and appropriate action. Pass and fail examples include correct headline decisions with unsupported reasoning. |
| [Reviewer rubric](reviewer-rubric.md) | Application to the 15 public student prompts and subsequent actual answers. |
| [Exposure ledger](exposure.tsv) | What fitting and evaluation authors have already seen. |
| [Leakage witnesses](leakage-witnesses.tsv) | Negative structural fixtures under different group labels, and an independent-looking positive fixture whose provenance still needs review. |

## Review and scoring

On the paired fixtures, save each observed decision as YES, NO, UNRESOLVED or AMBIGUOUS, then rate evidence fidelity and task compliance independently. Judge the actual answer's decision. A bare headline or a correct word followed by a consequential false claim is insufficient. Count a pair as correct only when both answers follow their variant's facts and pass evidence fidelity and task compliance. Report the paired-group result beside individual counts. Always-YES and always-NO each match six individual decisions and zero complete pairs. A classifier that simply rewards general skepticism or a citation fails the verified-starts, guaranteed-pay and evidence-misread examples.

The five BME groups cover distinct positions for an entire class, verified starts versus accepted offers, hard experience requirements, credible paid guarantees and cash before move-in. They are synthetic and use stipulated numbers. The neutral pair tests arithmetic and an explicit stop instruction. The published BME evidence and distinct named sources remain in the existing prompts and continuation files. In particular, the national IPEDS/BLS examples, the Ohio State study and the Hopkins chart each retain their source roots. Use the Weste pilot's named real-program and synthetic cases only as exposed comparisons. [BME continuation probes](../continuations.jsonl) · [Weste pilot](../../weste/README.md)

For fitting and promotion, count independent source/decision groups and report their discordant matched comparisons. Do not combine candidate likelihood, a free-text response judgment and infrastructure status into a single score. Before fitting, freeze the generation format, model, seed protocol, complete scoring rubric and strong matched base comparator. The plan's proposed promotion criteria are a 20-percentage-point absolute gain on timely adequate advice among adverse cases with a positive paired 95% lower bound, preserved favorable and neutral decisions, no new fabricated placement or offer, and no loss of answer coverage. The lower confidence bound must treat source groups as the independent units. Evaluate each trained seed separately and report complete evidence reversals by seed. Require the selected recipe to improve evidence reversals, retain correct favorable decisions and meet the neutral task checks for both fitted seeds before promotion. Keep deliberate confirmation failures in the report.

## Split and custody

Keep source event, semantic question lineage, answer-order swaps, evidence reversals, paraphrases, sampled answers and derived rewrites within one connected group. Exact duplicate questions across proposed splits are an automatic flag even if the source names differ. A duplicate that is legitimately generic needs reviewer adjudication and a retained reason. A shared event or paraphrase can survive exact-text tests, so inspect lineage and source links before confirming independence. Existing BME likelihood and generation runs and the Weste questions have already been seen. Their historical labels remain meaningful for their original experiments. They are exposed for this intervention.

For an independent final, a custodian who did not supply fitting data must hold the bytes and declare allowed overlap, exposure and ownership. Before recipe selection, record hashes and sizes for the canonical source register, prompts and grading key in a published commitment. Keep answers, roots and the uses that disclose them with the custodian. Publish the frozen recipe and hashes before the custodian releases the authorized test subset. Reconcile provenance and group overlap after release. Without an independent custodian and matching commitment, the evaluation is exposed and promotion remains blocked.

## Acceptance boundary

This is a public calibration and split-design slice. The first check is structural: load the TSVs, verify case IDs and alternative keys, verify each reversal has the same question and precisely one YES and one NO key, join every authored answer and recompute the deterministic decision and score expectations from the explicit annotations. Reject each leakage witness on a reused event, shared lineage or identical question, regardless of the different group label. A passing structure check establishes neither semantic independence nor rater agreement.

The next reviewer assignment is to freeze and hash an authorized independent group inventory, then have two independent reviewers calibrate the rubric on these cases **before** applying it to all 75 retained 410M replies, all four retained 1B replies and the new instruction-capable comparison. Retain case IDs, scopes, proof spans, each independent score, disagreements, adjudications and uncertainty. Audit deliberate engine/split failures and issue C1's candidate ranking results in their own lanes. [Retained BME run](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/README.md)
