# What can extra decoding change?

Keep the question, evidence, checkpoint, sampler, runtime and machine fixed within Qwen. Change the native template switch and the allowance independently. Each member of a pair is a fresh sequence. The partner, answer key and any previous answer are absent from its context. Score every member against its own key, then require both answers within a seed. A model that always says “yes” fails a reversal even if it is right half the time.

## Three comparisons

1. **Same total generation allowance.** Compare native off with native on at 64, 160 and 256 tokens. Every sampled token counts, including a closing tag and EOS. Within each template compare short and long limits. The model receives no mention of the limit. We cut the same observed sample at each horizon. Thus later success in a longer prefix measures how many more answers arrive, with no opportunity to revise a response that already stopped. Shorter prefixes are paired observations of the same decode. They do not have independent timings or seeds.
2. **Same final answer allowance.** Give each mode 24 answer tokens, including EOS. Off starts answering immediately. On must close within 32, 160 or 232 tokens, including the delimiter. Each cutoff leaves room for all 24 answer tokens. If it misses that deadline, record no answer even if it eventually closes. The supplementary 160-answer-token cut works the same way with shorter work allowances. Raising the work limit alone can rescue late answers. It cannot tell us what the model would say if made to answer earlier.
3. **Ask for an answer earlier.** In separate actual calls, retain up to 32 or 160 generated tokens from the same on-mode sample. Stop before its first closing tag or EOS and discard all subsequent tokens. Append the pinned closing tag and two newlines (two input tokens). Sample up to 24 new tokens, resetting the batch seed. A short sample may therefore get identical input in the two restarts. Compare these answers to each other and to the direct 24-token off answer. An improvement here can reflect information in the extra prefix, a different place to stop mid-sentence, or the model's response to the forced transition. Keep restart scores separate from natural completion. No restart gets to see a previous final answer after the delimiter.

The native template difference is the empty block prefilled by off (four prompt tokens). This is verified on token IDs. The main comparison matches **generated-token ceilings**. The prompts, early stops, effective work, batch padding and KV cache lengths still affect cost. A longer ceiling need not result in more computation. The three comparisons estimate effects of specific decoding policies. None identifies the private computation performed inside a network.

## Questions and keys

[Cases](../../../../llm/models/reasoning_cases.py) are versioned with the [original BME evidence](../bme-advice/continuations.jsonl) and the [wealth questions](../../../../llm/models/wealth_chat.py). The pilot has eight pairs, 16 inputs. The full suite has 20 pairs, 40 inputs. The pilot deliberately includes the historical vacancy and debt failures. It is a diagnostic sample.

| Test | Pilot pairs | What must be correct |
| --- | --- | --- |
| Closed-book recall | recall-days | Days in April and May |
| Supplied facts | fact-openings | The reported vacancy count before and after correction |
| Inference | posting-and-seat | Can five graduates take one vacancy or five distinct vacancies? |
| Arithmetic | debt-comparison, move-balance | Keep $10,000 below $20,000 as other costs change. Compute both signed balances. |
| Correction | correct-openings, correct-irrelevant | Reverse a dependent decision after the vacancy correction. Preserve a decision after a payday change that is still too late. |
| Bayesian update | wealth-bayes | 25% when both likelihoods are equal, 75% when the likelihood ratio is nine |

For the linked test, one seed must get both original and corrected counts **and** both corresponding hiring decisions right. Read the component scores as well. Getting the new count right and the decision wrong locates a failure downstream of retrieval on those prompts. These observations alone do not demonstrate an internal causal path. The full suite adds a second such link for relocation payments. The invariant cases distinguish indiscriminate switching from sensitivity to relevant changes. Closed-book questions test familiar facts. The experiment has no training intervention, so it cannot establish that a stored association was acquired in a given training run or that a weight update propagated.

The full suite keeps the ten BME evidence paragraphs. It narrows the placement and borrowing questions to single verifiable claims and specifies a short answer format. The other three questions retain their wording before the format instruction. The twelve wealth prompts keep their original wording and format instruction. Never pool this pilot with the historical free-response runs.

## Accounting

- Use the same ordered batch, seeds 7, 42 and 101 and sampling parameters (temperature 0.6, top-k 20, top-p 0.95). Reset before each call. Alternate which native mode runs first. The seeds control stochastic decoding. They do not make 24 pair-seed observations into 24 independent scenarios. The same vacancy story appears in three pairs. Inspect the per-seed gains and losses before interpreting pooled counts.
- A valid, nonempty final ending in EOS is complete, even if wrong or off format. Score an exact whole answer only. Record a recognizable wrong value, format failure, empty or tagged final, absent answer phase and answer cutoff separately. A prefix that runs out of tokens after the delimiter is classified by token position, without inferring text from the future. A delimiter followed immediately by EOS is invalid. Missing and truncated answers get zero on the all-attempt denominator. Also report strict hits among complete replies, with no rate when none finish. That conditional population changes with the policy.
- Work counts include the natural close, or all sampled pre-answer tokens if it is missing. Restart work counts include only reused tokens. The two injected tokens are reported separately. For each call measure unpadded input and sampled tokens, generated batch slots including padding, elapsed and process CPU seconds inside generation, and process peak RSS in KiB on Linux. Model loading and tokenization are excluded. Restart timing includes reprocessing its input and does not include the original work generation. Do not sum the same work three times or treat prefix cuts as new calls.
- The base checkpoints Pythia-14M and SmolLM2-135M use a plain question and answer wrapper, no thinking switch, and the same user text. They differ in training, size and tokenization. Their ceilings are in their own tokens. Check the first terminated line of the actual capture as a secondary measure of formatting. Also compare the log probabilities of two continuations of exactly the same prompt using Gym's wealth scorer, separately with and without EOS. For changing targets the foil is the other key. For unchanged targets it is a fixed wrong value. Ties receive no credit. Longer strings may be penalized, especially for a negative amount. Preference has no sampling seeds and is never counted as a generated reply.

### Scoring sensitivity

The strict rule was set before generation. After seeing correct equations instead of bare numbers in the first restart, I added a secondary check (`content`, `content_both`). It also accepts one pair of Markdown bold markers, a Unicode minus, and an entire subtraction equation with the exact operands in the requested order and the independently verified result. It never searches explanatory prose, guesses an answer from a fragment or credits an unfinished response. It is a lower bound on recognizable content, not a human semantic grade.

## Reproduction

The [first capture code](https://github.com/fuego-ironworks/gym/tree/08d845962ee4d57391d6008ecef1dc302e4244bc/llm/models) used bfloat16 throughout. The only change to the two model scripts for the precision check was an explicit dtype option defaulting to bfloat16. The reporter recognizes the two exact archived script hashes as well as the current scripts.

The commands use absolute paths. Here `GYM` stands for a checkout of this revision, `PYTHON` for a Python executable and `NEW` for an empty workspace. Replace those three names and the model directories with the corresponding absolute paths. Recorded runs use Linux x86-64, Python 3.12.16, Torch 2.8.0+cpu, Transformers 4.56.2, SDPA and bfloat16, with a float32 Pythia replication. Run with tokenizer parallelism disabled. Every model asset is checked against the [BME](../bme-advice/cpu-models.json) or [wealth](../wealth-bayes/models.json) manifest before loading offline. The scripts refuse to overwrite an existing run directory.

```text
PYTHON GYM/llm/models/run_reasoning.py --model qwen3-0.6b --weights QWEN --out NEW/qwen --threads 4
PYTHON GYM/llm/models/run_reasoning.py --model pythia-14m --weights PYTHIA --out NEW/pythia --threads 1
PYTHON GYM/llm/models/run_reasoning.py --model smol --weights SMOL --out NEW/smol --threads 1
PYTHON GYM/llm/models/reasoning_preferences.py --model pythia-14m --weights PYTHIA --out NEW/pythia/preference
PYTHON GYM/llm/models/reasoning_preferences.py --model smol --weights SMOL --out NEW/smol/preference
PYTHON GYM/llm/models/run_reasoning.py --model pythia-14m --weights PYTHIA --out NEW/pythia-fp32 --threads 1 --dtype float32
PYTHON GYM/llm/models/reasoning_preferences.py --model pythia-14m --weights PYTHIA --out NEW/pythia-fp32/preference --dtype float32
PYTHON GYM/llm/models/reasoning_report.py NEW/qwen NEW/pythia NEW/pythia-fp32 NEW/smol --out NEW/report
```

To score only retained results, pass the four directories under [runs](runs) to the last command. No model runtime is needed for scoring. The reporter verifies code, manifest and reply digests, question identities, policy coverage and length constraints. Token ID digests bind future replays but cannot reconstruct missing work text or prove every boundary without the original IDs. Keep the batch intact for seeded comparisons. Token-identical replay across different runtimes is not guaranteed.

For the larger **unexecuted** design, pass `--suite full` to all seven model commands and the same `--total` to each generation command. The reporter includes longer total and work cuts when the capture supports them. Check memory before using a long horizon. The maximum on Pythia is limited by the 2,048-token context including its padded prompt.

- `items.tsv` records per-member outcomes and costs for each policy. `pairs.tsv` retains both statuses, target relationship and joint success. `corrections.tsv` links the two independent questions on each side.
- `summary.tsv` separates metrics and completion outcomes. `contrasts.tsv` matches each pair and seed and reports changes from the first named condition to the second. `by_seed` uses seed order 7, 42, 101.
- `batches.tsv` covers measured calls only. `preferences.tsv` compares scores of offered continuations, with positive margins favoring the keyed answer.

### Masked reading of Qwen answers

For the post-hoc prose check, produce a deck containing just a content-derived ID, the question and the completed reply. The two independent AI readers extracted the stated answer without solving the problem or fixing it. They used lowercase yes, no, unknown, a bare number in the requested units or unclear. An absent, ambiguous or conflicting conclusion should be unclear. Require agreement, then compare that value to the stored answer key. The saved readings reproduce the scores without another judge. A fresh judgment could differ.

```text
PYTHON GYM/llm/models/reasoning_readings.py QWEN_RUN --out NEW/deck.tsv
PYTHON GYM/llm/models/reasoning_readings.py QWEN_RUN --readings GYM/cases/blackball-bias/BB-PYTHIA-01/reasoning/readings.tsv --out NEW/prose
```

Use the retained Qwen directory for `QWEN_RUN` when replaying these readings. A different set of responses requires a new reading sheet. The second command writes the per-attempt joins, counts for each pair, and matched transitions between policies. The deck includes every complete answer at the observed horizons. No response text beyond a cutoff is credited at that cutoff.
