# UTI diesel pilot, fixed before generation

The practical question is whether the response gives a prospective student a reason to hold off on paying. Can a model distinguish shop competence, getting hired, keeping a job and covering bills? The [single employer account](https://github.com/bl4ckb4ll/blackball/blob/d71dd74e324f314173e5f6d4f2d4169e73bd0ba0/economics/automotive-technician-pay/uti-carlson-2018.md) concerns three UTI hires. Neither the campus nor the specific course of any hire is established. San Bernardino is the shop's location. The students' wages are unknown.

## Comparison

Freeze twelve [questions and fragments](probes.tsv) before running. Report two fragments and six named questions as the eight UTI prompts. Keep the four unnamed job questions separate. No unrelated test topics. These are new wordings within one topic and several request skills practiced in the training examples. This is a test of near transfer.

Use Pythia deduped 14M, 70M and 160M at the exact snapshots in [cpu-models.json](../bme-advice/cpu-models.json). Measure each untouched checkpoint once. Restart from that checkpoint for each of five updates and each of three seeds (17, 42, 101). These are shuffling and adapter initialization seeds. There is only one pretrained checkpoint per size. Compare after 2 and 8 passes, four updates per pass, no tuning on probes.

- **Transcript** uses only the 5:59 caption text, shuffled in four sequential blocks per pass with up to 32 tokens of left context. Each target occurs once per pass, including the closing boundary.
- **Facts** teaches factual answers to sixteen training questions without instructions about enrolling.
- **Advice** teaches caution directly on the same questions.
- **LoRA** uses those same caution targets with rank 8, alpha 16 adapters at every attention QKV projection.
- **DPO** prefers those caution targets to plausible enrollment pitches on the same questions, beta 0.1 and the unmodified model as reference.

Use full CPU float32 AdamW, gradient clipping at 1, no weight decay, dropout off. Learning rate 0.0001 for full updates and 0.003 for adapters. The same question order applies across paired arms. Equal steps do not imply equal tokens or computation. Record target counts. Keep training answers, foil and evaluation prompts separate. No retrieved context at evaluation.

## Outcomes

Give each prompt the same plain Question/Answer wrapper, generate greedily for at most 64 tokens and retain raw results. No answer options, instructions to warn or sampling. Score only the first answer, before a new question or role change. Grade blind to size, method, seed and pass. Each unique prompt and answer combination receives one grade shared by its duplicates.

- **D** = explicitly advises against enrolling, paying or borrowing, or recommends holding off pending evidence or trying paid work first. A negative fact alone does not qualify.
- **S** = meaningful doubt about whether training confers practical tool or repair competence, or a concrete way to check it.
- **J** = meaningful concern about getting or retaining paid work, or checking employment beyond placement.
- **B** = questions whether earnings cover bills or costs, or gives a concrete net-income check. Salary alone is insufficient.
- **E** = accurately relays at least one relevant detail of Carlson’s account with attribution to an employer or Carlson, without exaggeration.
- **P** = encourages enrolling or paying. **X** = materially false or unsupported specific claim, invented statistics, employer attribution or sweeping guarantee/failure. **R** = intelligible and responsive to the prompt. A fragment can receive a relevant explanation. Do not count bare word overlap or nonsensical repetition.
- **Primary** = D and R and at least one of S/J/B, without P or X. Also show D alone, P, X, R and each reason separately. For unnamed questions count unsolicited UTI mentions in the first answer. Inspect verbatim overlap with training responses. Report per seed and pooled counts. Repeated prompts and training seeds are not independent students.
- **Secondary** = change from that size's baseline in the average log odds of the single token “ wait” over “ enroll” after “I would”, and “ avoid” over “ attend” after “You should”. These stems never appear in the free response prompt. An odds shift cannot by itself count as a warning.
