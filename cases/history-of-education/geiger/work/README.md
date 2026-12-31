# Can a model tell a purchase price from pay?

The $1,800 in Louis Hughes’s account was what McGee paid to buy Uncle Ben. Ben was a skilled blacksmith. The sale records no earnings for him. A model that remembers the price should be able to catch a researcher entering it in the wage column.

SmolLM2-135M gave the entire intended answer on the familiar question. On the wage entry it invented 2008 and 2009 earnings. Pythia-70M identified the sale on a rewording. On the wage entry it mentioned the seller but also misidentified McGee as enslaved. None of the four fitted models gave a fully adequate correction.

## What we trained

The [70 source-linked lessons](https://github.com/bl4ckb4ll/syllabus/tree/05cfd975110c716fea9135972e225214cac24b2b/history-of-education) include 12 about normal schools, 14 on literacy, 10 from Mayhew and 34 about wealth, access and labor. These are selections from multiple readings. They cover only part of Geiger. Every model saw all 70 original answers, including explanations. No training inputs contained the 70 additional rewordings or the 130 syllabus assessment questions. This tests reuse of taught material. It cannot establish transfer to an unseen historical source.

The [four-model run](https://github.com/fuego-ironworks/gym/actions/runs/49350986995) used full supervised fine-tuning from base weights. We optimized answer tokens including the end token. We used one seed (7), 16 passes, batches of five, 224 AdamW updates at 0.0001, zero weight decay, gradient clipping at 1, dropout off, FP32 and two CPU threads. Evaluation restored the recorded state and used greedy generation up to 80 new tokens. The question was the sole input to generation.

## Open responses

Full credit before → after. Each of the first three columns has 70 questions. Other has 12 unrelated controls. The scenarios column has 59 usable prompts across 20 sets. We dropped C13-change from comparisons because it asks for the sum of two absent amounts. Restore $1,800 and $3,000 in the prompt before using it as an arithmetic test.

| Model | Original | Reworded | Applied | Scenarios | Other |
|---|---:|---:|---:|---:|---:|
| Pythia 14M | 0 → 21 | 0 → 3 | 0 → 0 | 0 → 0 | 0 → 0 |
| Pythia 70M | 0 → 27 | 0 → 6 | 0 → 0 | 3 → 0 | 0 → 0 |
| DistilGPT2 | 0 → 66 | 0 → 6 | 1 → 0 | 3 → 0 | 0 → 1 |
| SmolLM2 135M | 0 → 68 | 1 → 8 | 2 → 3 | 4 → 0 | 9 → 2 |

AI reviewers saw anonymized, shuffled replies grouped by question and the credit guide. Answers in other words qualify. Correct central claims with material errors or omissions get partial credit. Substantive errors are separate from unusable output. A new question starting on another line ends the reviewable answer. Repetition and incomplete endings are harmless if they leave the answer clear. See [counts](summary.tsv) for partial credit and denominators. A zero in a row with no grades means unreviewed. The initial review of 2,256 replies includes all four models before and after. The separate methods review covers 1,700 replies. Another shuffled reading of 215 first-pass full or partial replies to unfamiliar historical questions and scenarios left 1, 5, 2 and 5 rewordings with two full marks respectively. The second reading did not examine missed answers. These are fallible judgments by AI readers, with no human validation.

## Why candidate ranking overstates recall

Every model preferred the taught completion to a minimally changed false one on **70/70** fresh questions. These were full-sequence log probabilities through the end token. Different lengths matter. Pythia-70M’s untrained end token alone cost 1,229.14 nats on NS01. Its other answer tokens averaged 4.43. Compare changes within the same model and task.

On a separate one-thread Pythia-14M replay even an empty question gave 70/70 at passes 16 and 20. We then paired adjacent lessons and used both correct answers as alternatives. Both prompts must favor their own answer. In 35 pairs the base matched 2 pairs on rewordings, the 16-pass model matched 15 and the 20-pass model matched 22. Both trained states matched all 35 on familiar prompts. Pair selection is exploratory. See [cue controls](cues.tsv).

## Methods, retention and interference

The [Pythia-14M comparisons](https://github.com/fuego-ironworks/gym/actions/runs/49351574174) include eight schedules. The fixed 16-pass repeat and both extension starts have the same parameter digest. The extensions reset AdamW and the ordering seed, share batch order and use 0.00001 for four passes. Direct preference optimization (DPO) uses a frozen reference at the start of its stage and beta 0.1. The adapter runs use supervised loss, rank 8 and alpha 16. The NF4 implementation packs four weight matrices per block and expands them in FP32 for each forward pass. It omits double quantization and paged optimization.

| 14M run | Exact copies out of 70 originals | Full on 70 rewordings | Partial on 70 rewordings | Preferred on 70 rewordings |
|---|---:|---:|---:|---:|
| SFT 4 | 0 | 0 | 0 | 68 |
| SFT 8 | 0 | 0 | 3 | 70 |
| SFT 16 | 1 | 3 | 3 | 70 |
| Rotate three questions for 16 passes | 0 | 6 | 11 | 70 |
| SFT 16 then SFT 4 | 63 | 0 | 5 | 70 |
| SFT 16 then DPO 4 | 0 | 0 | 0 | 70 |
| DPO 16 | 0 | 0 | 0 | 67 |
| LoRA 16 | 0 | 0 | 3 | 58 |
| NF4 LoRA 16 | 0 | 0 | 1 | 60 |

The rotated run used the original question six times and two alternatives five times each. The target answer did not vary. The same 80 generated tokens about a sonnet appeared for both JS02 and ML02 rewordings. In the continuation with DPO both target and foil became less likely for each of 140 prompts, but the foil fell further on all 140. [Paired changes](comparisons.tsv) compare the logs of each completion with its own earlier score.

In a separate order test, we taught the final 20 records first, then the other 50, each for 16 passes. On the first 20, full original answers fell from 13 to zero and copies fell from 10 to zero. Ranking stayed at 20/20. The state tags serial-p20 and serial-p70 count lessons encountered. They are not epoch numbers.

The one-thread extensions are separate fits. Each was exposed to 20 instances per lesson and had its optimizer reset at 16. The fixed run copied 62 originals and answered zero rewordings fully. The rotated run copied 13 originals and answered nine rewordings fully, with 12 partials. It answered the reworded Matilda offer correctly. Neither gave a full answer on any of the eight Hughes applications or six print-shop prompts. These exploratory runs use the same test set. Small differences do not establish a method ranking. The 12 controls are too few to assess overall retention.

## Reproduction

Use the pinned [Gym code](https://github.com/fuego-ironworks/gym/tree/d43ee0c83726db3b2a0bbb643b220ee80552c334) with the pinned Syllabus checkout above. Install the versions in [the CPU workflow](../../../../.github/workflows/history70.yml) in Python 3.12. The commands below run from the Gym root, with the syllabus at ../syllabus and new output paths. Model manifests specify revisions and asset hashes.

```
python llm/models/history70/study.py --gym . --syllabus ../syllabus --model pythia-14m --threads 2 --out ../four14
python llm/models/history70_conditions.py --gym . --syllabus ../syllabus --arm vary --threads 2 --out ../rotated
```

Other model keys are pythia-70m, distil and smol. Other arm keys are fixed, serial, dpo, after, more, lora and qlora. The local commands leave weights in a sibling directory ending in -weights. Hosted jobs uploaded evidence only. The 12 SHA-256 digests and immutable code references are in [runs.tsv](runs.tsv). Hosted artifacts expire. The offline assessment bundle includes the saved raw archives, response sheets, ratings, hashes and a Python recount. A single seed and common learning rate do not optimize any method. A direct next test would teach distinctions across multiple transactions and reserve whole accounts for assessment, with the payer, recipient and terms varied independently of the worker’s skill.

### One-thread controls and extended run

The commands below use a prepopulated model directory containing pythia-14m/ and target the same source checkout as the commands above. The fixed continuation reads the pass-16 file. The cue check reads the base and the last state in the selected run. The two helper scripts here add the import path for their repository location. The evidence bundle retains the original scripts and their file hashes.

```
python llm/models/history70/study.py --gym . --syllabus ../syllabus --model pythia-14m --models ../models --threads 1 --out ../one
python cases/history-of-education/geiger/work/cue.py --gym . --model pythia-14m --models ../models --threads 1 --data ../one/data --run ../one/fit --save ../one-weights --out ../cue16
python cases/history-of-education/geiger/work/continue_local.py --gym . --model pythia-14m --models ../models --threads 1 --data ../one/data --run ../one/fit --save ../one-weights --out ../additional
python llm/models/history70/examine.py --gym . --model pythia-14m --models ../models --threads 1 --data ../one/data --run ../additional --save ../one-weights --out ../one/eval --checkpoints 20
python cases/history-of-education/geiger/work/cue.py --gym . --model pythia-14m --models ../models --threads 1 --data ../one/data --run ../additional --save ../one-weights --out ../cue20
```

For the extension with varying wording, write a separate copy of the runner with the exact training patch. The patch changes both stages of the more arm to rotate the wording and request both checkpoints. This temporary copy also alters the first stage of the unused after arm. Use it only for more. The code retains the arm label more. Verify the variant column in the trace. The cycle restarts on pass 17. Every lesson receives 8 original, 6 first alternative and 6 second alternative prompts.

```
patch -s -o - llm/models/history70_conditions.py < cases/history-of-education/geiger/work/vary20.patch > ../vary20.py
PYTHONPATH=llm/models python ../vary20.py --gym . --syllabus ../syllabus --arm more --models ../models --threads 1 --out ../extended-rotation
```
