# What does Pythia remember from Geiger?

[Study material at the exact Syllabus revision](https://github.com/bl4ckb4ll/syllabus/tree/de5823544ca53a49a97e7240919295ad2f6a97d7/history-of-education/geiger) · [Results](RESULTS.md) · [Runner](../../../llm/models/history_sft.py) · [Perturbations](../../../llm/models/history_deform.py) · [Independent readback](../../../llm/models/history_readback.py)

How far does a new fact travel when a question changes? A correct comparison of two suggested answers can coexist with an unusable free reply. The same answer can fit a question in the training set and fail when only the year changes. This is a public development experiment on history, without retrieval, attitude labels or claims about the value of attending college.

## Follow-up on general knowledge

[The comparison across four small models](general/) adds matched exposures, reworded historical contrasts, sequential interference, direct preference optimization, full-weight and adapter training, and combinations of independently learned weight changes. Its separate samples cover American high schools and Samuel Downing’s account of independent study.

## Repeat the experiment

Use a checkout containing these scripts, a separate Syllabus checkout at `de5823544ca53a49a97e7240919295ad2f6a97d7` and the six files in the existing [model manifest](../../blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json) under `pythia-14m`. [Exact pretrained revision](https://huggingface.co/EleutherAI/pythia-14m-deduped/tree/0412c27fd5dcade8d1ff02273769acfb0c71421b), Apache 2.0. The loader checks sizes and SHA-256 before model construction. Keep weights outside Git. The one-run entry point can also acquire the pinned files when `--weights` is omitted.

The CPU runs used Python 3.12.16, torch 2.8.0+cpu, transformers 4.56.2, tokenizers 0.22.2, huggingface_hub 0.36.2, safetensors 0.8.0 and NumPy 2.3.5. Use absolute paths in place of the four example locations. The output directory must be new. Intermediate weights for the two inspected runs take about 1.2 GB together.

```
python3 /path/to/gym/llm/models/history_replay.py --syllabus /path/to/syllabus --weights /path/to/verified-snapshot --out /path/to/new-results
```

Add `--only small7` for the eight-record experiment. For a new setting invoke the runner directly. The baseline command for one fit is

```
python3 /path/to/gym/llm/models/history_sft.py --data /path/to/syllabus/history-of-education/geiger --weights /path/to/verified-snapshot --out /path/to/new-fit --seed 7 --threads 3 --save
```

For other models choose a key via `--model` and optionally another compatible `--manifest`. The same corpus and response-only loss work through the Hugging Face causal model interface. A base model receives a question and answer prefix. Chat mode renders a user turn and assistant prefix with the model's tokenizer, then appends the separately encoded answer and EOS. Inspect the exact template, reasoning prefix, end tokens, context window and greedy output before comparing architectures. The generic loader requires safetensors and the inherited manifest is for a single weight file. Full FP32 AdamW requires enough memory for weights, gradients, optimizer and activations. This pilot establishes no larger model's capacity or best training rate.

Run the offline test module with `python3 /path/to/gym/tests/test_history.py`. Small randomly initialized GPT-NeoX and Qwen3 fixtures check training, batch padding and greedy generation against single examples. Those tests use a toy tokenizer and do not measure historical knowledge.

## Training design

* Start each fit at the same pretrained Pythia-14M-deduped weights. All parameters train. Use deterministic PyTorch operations, mean categorical loss over response tokens including EOS, AdamW with learning rate 0.0003, zero weight decay, gradient norm cap 1, batch size eight and 256 updates. Each reshuffled pass visits every row once before the next pass. The trace records row indices, token counts, loss and gradient norm.
* Each of 83 records supplies two short questions and one explanation. Every complete pass includes 249 examples. Longer explanations contribute more tokens to the loss. Three real fits use order seeds 7, 19 and 31. The first two use three CPU threads, the third one thread. Thread counts may change floating-point reductions. These runs measure variability across fits and cannot isolate a seed effect.
* The shuffled arm uses the seed 7 question schedule but deranges target records. All short labels change and the associated explanation moves too. The answer multiset matches per complete pass. The last partial pass, padding and gradient histories can differ. The omission arm removes the twelve examples for 08b–08e and reshuffles the rest. Other mentions of Hopkins remain, e.g. in the Bryn Mawr material. Its schedule, thread count and exposure to remaining items differ. This is a diagnostic comparison, with no claim that it isolates one training example.
* The exploratory smaller fit repeats eight records from four contrasts using seed 7 and one thread. It keeps wording and optimizer settings. Exposure per example is much higher and diversity much lower. The smaller fit was added after early results. These are development probes, not a confirmatory test.

## Measurement

At steps 0, 8, 32, 64, 128 and 256 (0, 128 and 256 for omission), ask the first training wording and a third, untrained wording. The term `seen` denotes a question from the original training list even for the four omitted records. Ask the composition and control sets separately. Smaller runs use the three composition items with all premises present. All runs keep the controls. For short answers, decode greedily over the entire vocabulary for up to 16 tokens. Require EOS and an exact match after trimming and case folding. This is strict about variants and additional prose. The raw texts allow a different judgment.

The gap is the sum of token log probabilities for the full correct completion including EOS minus the same sum for the alternative. A positive gap is a ranking win. A joint hit requires both exact generation and a positive gap. Length-normalized gaps are supplementary. Report when a result first appears at a measured step, when it disappears and whether it holds at the last two steps. The checkpoints give intervals for changes, never an exact acquisition time.

Many alternatives never appear as correct short training targets. Group these separately. Nine question pairs exchange correct and incorrect answers. For each, average the two signed gaps. This cancels a question-independent preference for either complete answer. Also demand both ranks and both generations separately. The pairs share vocabulary and subjects, and repeated prompts across checkpoints do not constitute independent samples. A single comparison or a successful deduction with a single-clue shortcut cannot establish reasoning.

## Sensitivity

The [perturbation runner](../../../llm/models/history_deform.py) freezes each inspected checkpoint through step 128. It measures ten probes in two directions. One is the exact displacement to the next saved optimizer state in weight coordinates. The other independently randomizes each coordinate's sign, preserving all absolute displacements and the norm. For each question the signed slack is its gap above the zero ranking threshold. Keep all ten coordinates. A large positive value for one question cannot compensate for a negative value for another.

Differentiate each gap at the frozen state and contract the gradient with the displacement. Compare that prediction against measurements at both signs of ¼, ½, one and two update lengths. Record actual minus predicted change and the centered second difference divided by squared step size. The latter estimates bending along this line in this parameterization. It is neither intrinsic curvature nor a bound on all perturbations. At one positive optimizer step, check against direct loading of the next saved weights. Restore and hash the starting state after both sweeps. Block contributions sum to the derivative but interacting blocks prevent a causal interpretation of this sum. Log-probability crossings and changes to the free answer are separate observations.

The directional tests use a single sign draw per step, FP32 arithmetic and a fixed coordinate basis. Small differences may contain cancellation. The sign comparison is descriptive. It cannot locate the origin of knowledge in pretraining.

## Reading the files

The main run emits a manifest, exact training rows, optimizer trace, weight digests and all raw model replies with token IDs and scores. `--save` adds local measurement weights and the weights one update later, without optimizer buffers. Refit from the start to reproduce the trajectory. The deformation output contains paired predictions, block contributions, weight identifiers and before/after answers to ten unscored explanation prompts with an 80-token cap. Explanations for the smaller run also test material outside its training set.

The readback reconstructs the inventory, checks the data hashes, recomputes hits and summaries, verifies the derivative totals and checks the replayed endpoint. It reads recorded scores and decoded strings. It does not recompute neural inference from the raw tokens. Use the complete replay for that.

## Did the actor change when the ranking changed?

For a new crossing run, inspect bracket_tokens.tsv alongside brackets.tsv.
It records the first differing generated token at the refined endpoints of
each ranking reversal, counting from zero and including EOS. Both original
coarse-grid reversals had unchanged generated tokens. The older grid alone
cannot establish what happened at the refined endpoints.

The [role probe](../../../llm/models/history_roles.py) uses invented ledger
entries. Each name occurs equally often as buyer, recipient and witness.
Two formulations ask for the same role. It saves free output before scoring
the correct actor against either the opposite actor or the witness. Read
both_free independently of the two ranking columns. A successful ranking
can coexist with two failed answers.

Use history_sft.py with --save for both real and shuffled fits at the same
seed and schedule. Run history_roles.py with the same --data, --weights and
--seed plus --real and --shuffled pointing to those two run directories,
--step 256 and a new --out directory. The historical shuffled fit did not
retain its weights. The fixture and grid readback do not supply model
results for this new probe.
