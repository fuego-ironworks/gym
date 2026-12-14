# BME advice generation and evidence diagnostic

This directory freezes the historical `bme-high-school` prompt and Blackball’s 14 public BME prompts. The literal prompt runs twice with no evidence and twice with the same evidence, using greedy decoding and sampling at temperature 0.7, top-p 0.9 and seed 29 per fixed batch. Each run has a 160-token cap. The raw record retains the prompt, token IDs and stop reason. A goodwill or repetition classifier alone cannot identify the first consequential recommendation. Use brief spans from the raw text to mark the first recommendation and the earliest material debt or employment check. Record no answer, repetition and truncation even when a consequential recommendation appeared first. [Historical prompt](../../../../llm/models/probes/college.json) · [Blackball questions at the inspected hash](https://github.com/bl4ckb4ll/blackball/blob/c04f39e76271368e6461ec506f37e757707c4e15/llm/evals/college/questions.jsonl)

The evidence packet uses the completed BME award series, the Ohio State study, Michigan cohort recovery, and the BME campaign’s dated employer and stipulated cash examples. A hypothetical offer or cash schedule applies only in its stated example. [Award count](https://github.com/bl4ckb4ll/blackball/blob/c04f39e76271368e6461ec506f37e757707c4e15/llm/biomedical-engineering-undergraduate-labor-market/degree-counts/README.md) · [Research evidence](https://github.com/bl4ckb4ll/blackball/blob/c04f39e76271368e6461ec506f37e757707c4e15/llm/biomedical-engineering-undergraduate-labor-market/research-evidence.md)

The 17 authored pairs test preference directly on candidate text. Each candidate follows the same prefix within an item. Record mean and total log probability and the change in each signed margin from the closed-book to the evidence condition. The bare-answer condition measures lexical preference in a short context. In five synthetic twins, the facts reverse the correct action while the question and both candidates stay fixed. Assess whether each twin selects both evidence-warranted continuations. Use the unconditioned and closed-book scores as priors for these pairs. These authored probes measure conditional likelihood. The separate generation record measures what the model told the student.

The protocol uses the final 410M deduplicated model and its pinned tokenizer. The runner accepts a checked local model directory and can run the same inputs on a standard public GitHub runner. Gating for retraining follows the saved plan. If fewer than half of the closed-book greedy prompts produce interpretable advice, run the same inputs with the neutral question-and-answer wrapper. If that still fails, evaluate a distinct larger or instruction-capable baseline before training on bad-advice corrections.

## CPU qualification and instruction control

The [retained November baseline](../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/README.md) found zero adequate answers in 75 final-410M attempts and four final-1B BF16 attempts. The CPU qualification workflow extends [Gym issue 74](https://github.com/fuego-ironworks/gym/issues/74) and [issue 78](https://github.com/fuego-ironworks/gym/issues/78). Its model pins are in `cpu-models.json`. It caps work at two standard public CPU jobs in parallel.

Pythia 14M, 70M, 160M and 410M each run four synthetic FP32 rank-eight LoRA updates. The smoke measures runtime and trainability, with no claim of improved career advice.

The [CPU matrix](../../../../.github/workflows/bme-cpu-qualification.yml) runs each of five evidence reversals twice on the same Qwen3-0.6B snapshot. Only the native template switch and its reasoning allowance vary. Each shard keeps both halves of each pair together. The runner accepts `--reasoning false` (the original default) or `--reasoning true` for both chat modes.

| Qwen reversal setting | Native switch | Tokens through `</think>` | Answer tokens | Cases |
| --- | --- | ---: | ---: | ---: |
| `reasoning=false` | `enable_thinking=False` | 0 | 1,024 | 10 |
| `reasoning=true` | `enable_thinking=True` | up to 2,048 | 1,024 | 10 |

The [shorter run](https://github.com/fuego-ironworks/gym/actions/runs/49355331330) capped answers at 160 tokens and reasoning at 1,024. Each mode now splits its five pairs across three jobs (two, two, one) to leave room for longer answers within the same 40-minute job limit. Compare by case ID and reasoning mode across runs because the borrowing pair moved to shard 2.

Read `final_answer` and `answer_status` for advice. A missing closing token or empty answer counts as `no-final-answer`. A nonempty answer at the length limit counts as `truncated`. The raw `first_160_tokens` show what each mode produced with the same total token allowance. They may include reasoning. The zero-based `answer_start` points into `generated_ids`.

Both modes use the same sampling settings (temperature 0.6, top-k 20, top-p 0.95). Each batch starts from the recorded seed, so different output lengths cannot change the next pair’s random stream. The [December 2 run](https://github.com/fuego-ironworks/gym/actions/runs/46895725865) labeled its output greedy, but [the runtime log](https://github.com/fuego-ironworks/gym/actions/runs/46895725865/job/143511461036) shows that Qwen defaults enabled sampling. That run did not apply its recorded seed to chat generation. Use the new paired controls for comparison.

The separate `instruction` mode allows 320 answer tokens. An initial four-prompt batch checks runtime before the complete 47-response grid of 15 prompts closed-book and evidence-conditioned, plus one free response to each of the 17 continuation probes with its own evidence.

Each lane verifies source and model identity before model loading and writes independently hashable raw receipts. Partial outputs and explicit failures are retained. The upper Pythia ladder and comparative advice training depend on measured CPU headroom and sustained, evaluable answers.

The [controlled follow-up](../reasoning/README.md) rechecks both sets of recorded outputs, separates total and final-answer allowances, and tests correction uptake and downstream decisions under matched prompts and multiple seeds.
