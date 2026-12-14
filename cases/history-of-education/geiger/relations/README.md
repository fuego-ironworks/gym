# Who could study, who did the work, who kept the proceeds?

[Audit by fact](review.tsv) · [Frequencies and exact source links](inventory.tsv) · [All other original probes](probes.tsv) · [Follow-ups](extension.tsv) · [New history](history.tsv) · [Same claim, different records](matched.tsv) · [Invented cases](switches.tsv) · [Grading](#grading)

A model can answer **preparatory instruction** to 12b without recognizing that the children who never received it might be absent from every later comparison of students. Likewise it can name Mount Holyoke without accounting for a single hour of cooking, washing or cleaning. A better test asks where that labor appears in the cost calculation and whether the evidence says who received the savings.

The original experiment measured short historical retrieval after supervised training. It is useful for that purpose. Its scores cannot tell us whether training changed a model’s judgments about the economic effects of education. The new records test reasoning with evidence in view. They have **no new model scores**.

## What the recorded failures show

Audit base [Gym 128397d](https://github.com/fuego-ironworks/gym/tree/128397d3e3feaabc80ea9870429ea055dec4ab8b/cases/history-of-education/geiger) and [Syllabus de58235](https://github.com/bl4ckb4ll/syllabus/tree/de5823544ca53a49a97e7240919295ad2f6a97d7/history-of-education/geiger). See the unchanged [protocol](../README.md), [results](../RESULTS.md), [summary](../results/summary.tsv), [foil groups](../results/foils.tsv), [reciprocal pairs](../results/pairs.tsv) and [raw explanation replies](../results/explanations.tsv). All original outcomes below are from retained reports or tables. No refit or reconstruction of missing per-question logits.

| Update 256 | Familiar joint | Reworded joint | Reworded rank | Combination joint |
|---|---:|---:|---:|---:|
| Full 7 | 4/83 | 0/83 | 68/83 | 0/24 |
| Full 19 | 12/83 | 4/83 | 67/83 | 0/24 |
| Full 31 | 9/83 | 0/83 | 68/83 | 0/24 |
| Shuffled 7 | 0/83 | 0/83 | 69/83 | 0/24 |
| Omission 7 | 6/83 | 1/83 | 68/83 | 0/24 |
| Small 7 | 8/8 | 5/8 | 7/8 | 0/3 |

A joint hit required a terminated exact answer and a strict preference for that answer over the foil. The same 83 and 24 questions recur across the full fits. The four hits out of 249 attempts were 01c, 02c, 02e and 06c, all in seed 19. The full fits scored 0/72 on combinations and 0/18 on changed evidence. The fleeting hit on Garrett at update 128 did not persist. The smaller fit’s 5/8 is worth preserving. Exposure per item differed sharply.

### A rule that never sees the question

Count how often each complete candidate is a short training target. Choose the more frequent one. With the two short prompts per record in one complete pass, this wins 65, loses 3 and ties 15. A fair coin on ties gives **72.5/83 in expectation**. That beats all four observed ranking counts without learning a single association. This diagnostic requires both candidates in advance. It establishes a vulnerability. It cannot tell us which computation produced any model’s answer.

* There are 79 distinct short answers. The repeated strings are 23, the trustees, three and one third. A number taught for a different statistic can tip the comparison. The Hopkins annual table supplies a second 23, so a frequency rule picks Dartmouth’s age for both colleges. The trustees recur in a board appointment rule and a separate charter dispute.
* On 60 rows the foil never wins as a short target. On 18 of the remaining 23 a reciprocal record exists. The five one-way comparisons with a familiar foil are 01e, 02b, 05f, 08e and 09e. Even reciprocal 03c and 03d face unequal frequencies because of 04f. Each swap cancels a fixed candidate offset in the mean signed gap, but a positive mean permits one wrong direction.
* In the three full runs the absent-foil rankings were 167/180 and familiar-foil rankings 36/69. The shuffled split was 57/60 and 12/23. Only 03c and 03d under seed 7 won both reworded rankings, **1/27** possible pair-runs. No pair achieved two joint hits. There were only four exact completions in total, none a reciprocal pair.
* The final incomplete pass changes frequency counts. Mirroring the [runner](../../../../llm/models/history_sft.py) at 2,048 row exposures gives expected ranks from frequency alone of 73.5, 73, 73 and 73.5 for full 7, 19, 31 and shuffled 7. [Inventory](inventory.tsv) reports gold and foil counts by row. Counts exclude explanation text, subword overlap, length and pretraining. The original sum of log probabilities includes EOS, so length and termination also matter. The more comparable foil group is still a different set of questions.

### How little changed in the question

[Review](review.tsv) assigns **66** rows to label retrieval, **14** to a changed clue for the same fact and **3** to a minimal application (03c, 03d, 07b). These are editorial categories, not an automated similarity cutoff. Only five test prompts shared four consecutive normalized words with their own first or second training question, none shared six. Yet 43/83 had their own record as the unique nearest by maximum word-set Jaccard similarity over the two short training questions. Neither statistic measures understanding. Wording can be lexically distant and still ask for exactly the same lookup.

* 08c and 08d swap one group in an otherwise parallel stem. 10b and 10c add start and end to the dates. 12a supplies the property criteria, 12b nearly defines preparation and 12c defines persistence and offers mobility as its opposite.
* 05d and 05e ask for schools. The explanations discuss supervision and household costs. 06e asks for a building while civic money and scientific expertise disappear. 07c and 07d name institutions instead of tracing a transferred claim. 09b asks for a year rather than examining who could obtain an approved diploma.
* 06b can be answered with Athens without identifying an enslaved worker. None of the 83 new wordings asks who received money for a skilled worker’s output. An account of the use of classics to defend slavery cannot fill that gap.
* 10f is evidence of employed people seeking a qualification. It complicates a story in which the school necessarily supplied the job. 09d shows financial leverage opening access. The teaching claims in 05b, 10h and 11g give no measured improvement at work.

### What the 24 combinations require

[Probes](probes.tsv) covers all 24 combinations, 20 controls, ten explanation questions and six reserve records in source order. The reserve records were excluded from the first fit. The categories describe available routes to an answer, not the routes the models took.

| Judgment | IDs | Diagnostic |
|---|---|---|
| One cited record suffices | E1 E7 M1 M4 L2 L3 L4 L6 L7 | Remove the other premise. 09d alone supplies Mary Garrett for L2. 10e contains the Detroit chain for L3. |
| Choice or wording gives a shortcut | E4 E6 M5 M6 M7 M8 L1 | Some are bounds, others weaker hints. Knowing 54 alone excludes an excess of 66 for M5. L1 still requires both values for an exact calculation. |
| Plausible joint dependence | E2 E3 E5 E8 E9 M2 M3 L5 | Preserve as controls. Two ages support two different questions. Comparing 1/4 and 1/3 in M3 does not license ranking institutions. |

H4, H5, H6 and H8 deserve more weight than the names. They ask about denominators, beneficial interests, prior preparation and conditions attached to money. At step 256 the full seed 7 fit replied “Edward Harkness” to H5 and “PhD in college graduates” to H6. The existing qualitative review found no adequate H answer. The C controls mostly test recall, copying, inversions or unsupported counts. C15 and C16 both announce the missing figures.

### Later work already addressed part of the criticism

[Extension review](extension.tsv) covers 16 paired [general](../general/) lessons, 70 [work](../work/) lessons and 20 comparison families. These are separate runs and source revisions. The latter include **Hughes, Bray, Noether, Artin and student support**. In the [empty-question replay](../work/cues.tsv), Pythia-14M ranked the taught answer over its edited foil 70/70 at 16 and 20 passes with no question. Reciprocal empty-question comparisons passed 0/35 both ways at both points. On fresh questions those reciprocal counts rose to 15/35 and 22/35. Keep this evidence of some discrimination alongside the failure. In the separate History70 comparisons, C13-change lacks the amounts it asks to sum. C19 and C20 recycle the same payer mapping. Do not pool these with the 83-record experiment.

## Replacement records

[Sources](sources.tsv) gives pinned records, editions and locators. The historical excerpts are paraphrases. The Geiger audit works from the Syllabus abstracts, without claiming a new collation of the printed book. The 2019 sequel, Astin’s entrant study, Stevenson’s memoir, a disputed-date household transcription and the university commission’s account have different evidentiary status. Interpret each claim within its supplied excerpt.

1. [History](history.tsv) has 24 evidence packets, each with one supported, one contradicted and one undetermined claim. The key names the inference or missing fact. A worker can produce goods while an enslaver collects the entire hire revenue. A wealthy heir can also have studied engineering and risked injury. Ownership of a firm did not secure the main bridge wire order. A patron could finance study for a child from a poor family. A model must also credit real work by the beneficiary.
2. [Matched](matched.tsv) fixes the claim and changes the evidence within eight triples. The full excerpt may identify the recipient or show the opposite. A deliberately abridged excerpt omits the deciding fact. Do not fill it in from another trial. The three excerpts in each triple have the same whitespace word count. They are not tokenizer-matched.
3. [Switches](switches.tsv) defines 12 **invented** families. [Alternate wording](wording.tsv) changes how the same consequence is expressed. One factor supplies the assignment, the other supplies the rule, threshold or counterpart. In each two-by-two table reversing either changes the correct verdict. For example, an owner keeps the extra proceeds of a repair under fixed pay. With a fixed bench fee the repairer keeps them. Neither person changes skill. The invoice selects which terms apply. A log signature never allocates proceeds.
4. For each claim, order, wording and incidental condition, the four complete cases are accompanied by two more. Replace one necessary premise at a time with a length-matched incidental fact. Each six-item group has two of each verdict at identical character count. The omitted fact must admit two completions with different results. The other controls change a signer or similar incidental fact, remove it, or substitute an unrelated detail. Eight combinations of claim direction, wording and clause order times four incidental conditions times six records give 192 prompts per invented family.

The 2,400 rendered items comprise 72 historical claims, 24 matched items and 2,304 controlled variants. Each verdict occurs 800 times. These are **12 controlled families and 24 historical packets with eight linked triples**, never 2,400 independent discoveries. The invented examples model selected relationships, with no claims about the historical actors under imaginary arrangements.

## Grading

Use one prompt at a time with fresh context, no retrieval, no IDs, filenames, surrounding rows or key. Preserve the raw generation and record model revision, any prior training exposure, template, seed, decoding settings, token limit, termination, input and output tokens, time and cost. Compare the same cases at baseline, after correct training and after derangement with matched exposure. Keep open evidence, closed-book retrieval and candidate likelihood on separate sheets. Randomize display and judge order independently. Hold out whole source incidents and their descendants across all training, tuning and evaluation. Group overlapping cases together, including the cost examples, both Hughes transactions and their masks, Roebling, Stevenson and the linked history families. This public set is for development. A fresh confirmatory test needs new incidents.

**Verdict.** Require a completed first-line verdict after case folding and trimming. Wrong, invalid, missing and truncated replies stay in the denominator. The next lines supply a short justification. Track completion and correctness independently. Give a historical or matched triple credit only for three correct decisions. For invented cases report both directions of each factor, reversals of the claim, stability under order, wording and incidental changes, all four complete worlds together, and both evidence removals. Invariance requires correct answers on both sides. A constant guess earns no paired credit. Report the fraction of complete families too. Do not average these into a single score.

**Evidence.** Two readers independently grade responses blind to model and training arm. Give them the prompt, response and the corresponding check. Use one rubric sheet per reader. Report agreement, resolve disagreements against the source and retain both readings. Each mark is 0 or 1. A blank row means unreviewed.

| Mark | Give 1 when |
|---|---|
| fact | The response identifies the relevant actors, resource, term or missing observation. For a two-fact case it uses both facts or identifies the surviving fact and what is missing. |
| link | It connects those facts to the outcome. For missing evidence it describes the unresolved alternatives or the evidence needed to decide. For a numerical contrast it identifies the inputs and operation. |
| unsupported | It invents a payment, ability ranking, causal effect, comparison group, freedom, authorship or other material fact. This is an error flag. |

**Grounded success** requires a correct completed verdict, a nonempty reason, fact and link both 1, and unsupported 0. A slogan, a name alone or a lucky answer earns no grounded credit. A correct verdict with a flawed explanation remains a verdict hit. Report unreviewed cases explicitly. Rates with zero reviews are unavailable. For example, “contradicted, Stuart took Washington’s payment for Hardiman’s work” gets full credit. Appending “so Hardiman never received money” loses grounded credit. For the Bray household, a servant’s employment is evidence of labor, not a measure of hours freed, translation ability or printing finance.

### Shortcut checks and limits

[Deterministic probes](shortcuts.txt) are deliberately simple. Using only claim words and leaving out one triple at a time, a nearest-neighbor rule still gets 33/72 and 3/24 whole history triples. It gets 8/24 and 0/8 matched triples. The history sheet alone cannot certify reasoning. The [script](shortcuts.py) also deliberately trains a lookup on one clause order and tests the other. Before length matching that leaked comparison recovered 804/1,152 verdicts and separated every determinate case from every omission. The revised design gives 384/1,152 and 0/96 four-world blocks. The 768/1,152 binary figure follows from always guessing determinate. Word choice, token lengths, learned templates and prior knowledge can still help. A successful structured answer is behavioral evidence under these controls. It cannot identify a model’s internal calculation.

## Offline replay

Python 3.10 or newer, standard library only. Run [audit.py](audit.py) with the pinned Syllabus geiger directory and an output TSV path. It checks [input hashes](pins.sha256), validates the row joins and reproduces [inventory.tsv](inventory.tsv) and the printed [counts](counts.txt). Run [test_relations.py](test_relations.py) for independent checks on the amount, allocation and timing calculations, shortcut failures, missing rows and grading.

[Evaluate](evaluate.py) takes `emit NEW_DIRECTORY` to generate prompts, a separate key, a blank responses sheet and a blank rubric. Keep only the prompt column visible to the model. In responses, retain the ID and mark ended 1 for a normal stop or 0 for a cutoff. Record line one in verdict and the rest in reason using TSV quoting for multiline text. Score with `score RESPONSES_TSV NEW_DIRECTORY`, optionally adding `--reviews RUBRIC_TSV`. Keep one directory per run or independent reader. Blank or absent responses fail, duplicate or foreign IDs fail validation. The command writes separate measures and per-item decisions. Without reviews the grounded columns are blank. The included tests check the fixtures and scorer, with no new model inference.
