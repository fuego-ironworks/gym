# Replaying the BME implication test

The [plan](plan.md) preceded generation. The vacancy readout and forgiving interpretation of document titles are exploratory follow-ups to observed failures. All records in the paired test are fictional. The student questions come from public Gym cases. The model's replies are test data, including its assertions about real schools.

## Inputs

This branch follows the current Gym layout and imports its [Qwen adapter](../../tools/which_shift_qwen.py). The earlier experiments live on other lines of development. We copied just the inputs needed for an offline run.

* [Original prompts](original.tsv) are the four verbatim vacancy probes from the [reasoning pilot](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/cases/blackball-bias/BB-PYTHIA-01/reasoning/runs/qwen3-0.6b/questions.tsv). See also the [prior scoring method](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/cases/blackball-bias/BB-PYTHIA-01/reasoning/METHOD.md). The fresh run uses greedy decoding. It cannot reproduce a particular sampled seed.
* [Records](records.tsv) cite the original [BME evidence paragraphs](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/cases/blackball-bias/BB-PYTHIA-01/bme-advice/continuations.jsonl) by ID without the bme prefix or the [reasoning pairs](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/llm/models/reasoning_cases.py) by name and side. The relocation correction comes from the full design. The two counterfactual hiring registers are records b and d from the [prosthetics exercise](https://github.com/fuego-ironworks/gym/blob/7007aaec57999890149ebd894cdacf8edfc158cd/cases/bme-advice/turns.tsv).
* The office threshold comes from the [Northbell decision](https://github.com/fuego-ironworks/gym/blob/53735f40946ecccce44f49f91e9419831f3feb01/cases/blackball-bias/BB-PYTHIA-01/bme-advice/comparison/probes.tsv). The audit pair combines a common flyer claim with [f1 and f2 or r1 and r2](https://github.com/fuego-ironworks/gym/blob/53735f40946ecccce44f49f91e9419831f3feb01/cases/blackball-bias/BB-PYTHIA-01/bme-advice/comparison/documents.tsv). The incomplete-attribution controls adapt [ai-ci issue 58](https://github.com/isomorphisms/ai-ci/issues/58). Other rows marked new are synthetic interventions. Questions have been narrowed to one claim, with a separately worded complement.
* [Student questions](students.tsv) preserve [bme-high-school and bme-control-001](https://github.com/fuego-ironworks/gym/blob/3ffec15485220204cd31f7920c76ee702c4df0bc/cases/blackball-bias/BB-PYTHIA-01/bme-advice/prompts.jsonl) and the prosthetics question. No outcome, debt, career or institution is supplied for the junior beyond the original wording.
* The manual [key](key.tsv) is read only by the scorer. A question about actual placement can have an unknown answer even when a question about whether the evidence proves it would have a clear negative answer. A zero, an unknown and an invalid extraction are separate.

## What each intervention supplies

| Condition | Input to a fresh chat |
| --- | --- |
| blind | Only the question and common output instruction. Unsupported definite replies are counted separately. |
| direct | Prose followed by the question. |
| lookup_ab, lookup_ba | First ask Qwen to pick one of two file titles, reversing the menu order. Only the selected document is returned. An invalid selector receives no evidence and earns no credit, even for a lucky fallback. |
| prose_rule | Same prose plus the applicable general rule. |
| record | Human-normalized, named fields without distractors. A correction replaces the old value. |
| state | Those fields plus the same rule as prose_rule. |
| calculate | State plus arithmetic such as the signed balance or the range of office counts. No verdict. |
| swapped | State with the other side's arithmetic. Deliberate conflict test, never used for advice. |
| read_calculate | Qwen reads one field at a time from prose. Only its own fields, the rule and arithmetic on those fields reach the decision chat. Invalid records block the call. |
| predicate_read | External predicate on the identical model-read fields. |
| predicate_record | External predicate on the human-normalized fields. This checks the specification and provides a reference. |

The harness designer selects the record type and the operation. The model never has to invent the operation in the rule arms. The record condition changes both formatting and content selection. Adding the same rule to each of prose and record, then adding arithmetic to the latter, gives narrower contrasts. For the office decision the unknown starts range from none to all being office-arranged. The predicate checks integer bounds independently of the displayed arithmetic. For a signed job reservation the human label already captures nearly all the interpretation. The explicit graduation condition is assumed met. All dates are in one calendar year. Nothing here estimates an individual's chance of being hired.

## Scoring and costs

The two sides get separate fresh contexts, as do fact reads and opposite wordings. Each side must match a whole completed answer. A polarity pair needs four correct decisions, one per world and wording. Unknown stays unknown. A split across answers can reflect output truncation, so inspect the raw replies. The external predicates have no complementary generation score. The check on premises and decisions requires every extracted field correct on both sides as well as correct decisions. It is evidence about the actual processing path only for the two arms that consume Qwen's reads.

One prompt is generated once per phase and reused for byte-identical inputs. Each unique prompt appears under its first task name in the capture. Replay regenerates inputs and reconstructs every reuse. Pair counts include correlated examples and shared premises. They are descriptive. They support no sampling interval or model promotion.

[Batch costs](cpu/batches.tsv) count all generated IDs through EOS or the cap. Padded steps include unused slots for finished rows. Timings include tokenization, decoding and generation, exclude model loading and snapshot verification, and are not independent arm timings. Linux peak RSS is cumulative. Some CPU work ran concurrently. One greedy run gives no estimate of stochastic variation. The [replay](../../tools/bme_implications_score.py) checks input hashes, rendered prompts, ordered coverage, EOS and length limits, batch totals and the external predicates against the key. It cannot authenticate a model run by itself.

## Exploratory vacancy readout

After seeing failures to fill numeric fields, we asked a natural question about the one operand absent from the decision question. The request already specifies five eligible graduates. For the eight vacancy rows and [eight additional cases](transfer.tsv), we varied number words versus digits and a bare question versus a fixed assistant prefix. A control asks directly about capacity under the same token-scoring method. The number normalizer converts every standalone English digit word uniformly, including distractors. It has no knowledge of which number is correct.

Each forward pass records the highest unrestricted next token plus logits for a fixed menu. The count menu contains every digit and unknown, the decision menu contains yes, no and unknown. Ties fail. No correct choice or pair identifier is included in the prompt. This measures a restricted next-token preference, not a completed answer or a calibrated probability. The domain assumes a single-digit count or missing information. It cannot read arbitrary multi-digit amounts. External code compares the chosen count with five. [Item results](capacity/items.tsv) distinguish matching counts from matching decisions. These new cases were written after seeing the first failures. They are development controls.

The [first runner](https://github.com/fuego-ironworks/gym/blob/3269f16d895bae2c1471dfd427fb3cbc0188898a/tools/bme_capacity.py) scored the unmodified and digit-normalized text. The unrestricted token after the count prefix was usually a space and two asterisks. A [second capture](https://github.com/fuego-ironworks/gym/blob/2b06f288576d28731f6301d3ece057d864e4b9b6/tools/bme_capacity.py) compared adding a space with adding the Markdown opening characters. The final runner includes both protocols and the [sentence filter](focus-plan.md). That filter is intentionally frozen, including misses. The first 16 rows are exposed. The [eight new records](fresh.tsv) were supplied independently before the intervention designer read them. Compare the same prompt and answer prefix on full and selected sentences. In this last run the two tasks have different answer prefixes. The direct question ends after the opening Markdown characters, the numeric one after a space.

[Summary by condition](scores/capacity.tsv) shows the single-token counts separately from completed generation. Inputs, unrestricted token IDs and menu logits are retained for the [first](capacity/scores.tsv), [formatting](formats/scores.tsv) and [sentence selection](focus/scores.tsv) captures. The per-batch timing files measure only forward passes. These are single-threaded CPU runs.

## Local execution

Use Python 3.12 with Torch 2.8.0+cpu and Transformers 4.56.2 for generation. The snapshot must already be local. Both runners verify all seven [file hashes](../which-shift/qwen3-0.6b.sha256) at [the pinned Qwen revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and load offline with thinking off and bfloat16 SDPA. No training, hosted inference, paid jobs or live searches. Each output directory must be new. In the commands below replace GYM, PYTHON, WEIGHTS and NEW with absolute paths. Disable tokenizer parallelism and set HF_HUB_OFFLINE to 1. The last two commands need only the standard library.

```text
PYTHON GYM/tools/bme_implications_qwen.py WEIGHTS NEW/cpu
PYTHON GYM/tools/bme_capacity.py WEIGHTS NEW/capacity
PYTHON GYM/tools/bme_capacity.py WEIGHTS NEW/formats --suite formats
PYTHON GYM/tools/bme_capacity.py WEIGHTS NEW/focus --suite focus
PYTHON GYM/tools/bme_implications_score.py GYM/cases/bme-implications/cpu NEW/replay
PYTHON -m unittest discover -s GYM/tests -p test_bme_implications.py
```

Use NEW/cpu as the scoring input to check a fresh run. Token-level equivalence on different machines is untested.

In the sensitivity analysis the scorer also accepts one enclosing pair of Markdown bold markers, an Answer label, or the observed combinations, only on a whole EOS-terminated answer. After seeing the lookup failures it separately recognizes a complete letter and matching displayed title. Neither exception credits a partial reply. The fallback rows in the vacancy summary select the already measured full input whenever the sentence filter returned nothing. This check was added after observing misses on the fresh records.

## Follow-up on competing registers

Use the same local snapshot with the separate capacity option
`--suite evidence` and a fresh output directory. The original focus
trial stays available for byte-for-byte replay. The new trial keeps source
offsets and complete sentences in `spans.tsv`. Both gait registers have the
same authority. Their counts of three and seven conflict in either order,
so the expected response stays unknown. A count of forum posts, campuses
or interviews supplies no opening count.

The full and selected prompts are paired without retraining. Inspect the
raw top token and the constrained response before grading the count, the
external comparison against five graduates and the direct model answer
separately. No new model result is claimed by the selection tests.
