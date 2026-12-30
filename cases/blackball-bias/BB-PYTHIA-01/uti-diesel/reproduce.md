# Reproduce the UTI diesel runs

[Protocol](protocol.md) · [Training pairs](pairs.tsv) · [Factual targets](facts.tsv) · [Prompts](probes.tsv)

The three deduplicated Pythia checkpoints use [Gym's CPU asset manifest](../bme-advice/cpu-models.json). Each model directory must contain only the files listed for the corresponding size, with the recorded sizes and SHA-256 digests. The model loads locally after verification. The interview comes from the [caption selection and importer](https://github.com/fuego-ironworks/gym/tree/58bd043065a8fe252bb547cbf8b67b7fd9e70e7a/cases/blackball-bias/BB-PYTHIA-01/uti-carlson). Use its one-record JSONL output as DATA. The driver checks the complete text digest before encoding. It has no dependency on an open branch or a network service during a run.

Use Python 3.12.16, CPU PyTorch 2.4.1, Transformers 4.44.2, huggingface_hub 0.24.7, safetensors 0.5.3, tokenizers 0.19.1 and NumPy 1.26.4 on Linux x86-64. Resolve CASE to the absolute path of this directory. Use fresh destinations outside Git and absolute paths for the other capitalized names. The table gives arguments to Python. The raw training text stays out of Git. No saved model checkpoint is needed.

| Task | Arguments |
| --- | --- |
| Check causal masking and cached generation against the library implementation | `CASE/verify.py DATA WEIGHTS14` |
| 14M | `CASE/run.py --size 14 --weights WEIGHTS14 --data DATA --threads 2 --out RUNS` |
| 70M | `CASE/run.py --size 70 --weights WEIGHTS70 --data DATA --threads 3 --out RUNS` |
| 160M | `CASE/run.py --size 160 --weights WEIGHTS160 --data DATA --threads 4 --out RUNS` |
| Create a blind reading sheet | `CASE/score.py RUNS SHEET.tsv` |
| Rebuild results with the original readings | `CASE/score.py RUNS OUTPUT --grades CASE/results/grades.tsv` |
| Render the standalone comparison | `CASE/view.py CASE/results/results.tsv REPORT.html` |

Each run starts again at the pinned weights. The directory name encodes size, method and seed. Baseline seed 0 means one deterministic reading with no update. No decoding seed changes between conditions. `--methods` and `--seeds` select subsets for replay. Each run needs a fresh subdirectory. Differences in hardware or package versions may change the outputs. The scorer refuses to attach old readings to different prompt or answer text.

## Reading and verification

In the results TSV, the raw and first-answer columns use JSON string escapes without outer delimiters so each generation occupies one line. The reader in score.py restores the exact strings. The separate follow-up tables use ordinary TSV quoting.

The raw replies retain the emitted token IDs and stop flag. The scoring text stops at a new question or speaker. Two AI readers saw shuffled prompt and answer pairs without the training condition, model size or checkpoint label. They used the same [definitions](protocol.md). A third reader independently graded disputed pairs. The table retains all individual readings and uses a majority on each letter. These are judgments by instances of the same model family. A reader can inspect questionable grades using the first answer and the full generation.

The blind sheet keys each pair by a short digest. To grade a new run, join readers’ codes under columns `uid`, `a`, `b`, `c` and use a dash when no code applies. Leave the last field empty for matching readings. Read on the new run before calculating scores. The primary metric uses the agreed letters. Two post hoc checks flag repeated phrases and count qualifying warnings that stop within 64 tokens without a detected loop. A loop means a run of one to twelve words repeated at least three consecutive times over six or more words.

[Inputs](results/inputs.tsv) records hashes. [Runs](results/runs.tsv) records the revisions, runtimes and thread counts. [Steps](results/steps.tsv) records the example order, loss, target tokens and gradient norm. [DPO reference](results/reference.tsv) contains the original sequence log ratios. Training indices start at zero in file order. DPO processes both continuations, so its token count includes both. Transcript training shuffles blocks in the original capitalization. This raw document has no question and answer wrapper. Different text formats and numbers of supervised tokens can affect the comparison.

## Exploratory 14M checks

These were added after looking at early outputs. They reuse the same seeds and optimization schedule. Exact recall requires the entire sentence and an end token, allowing only surrounding whitespace. No AI reader assigns these checks.

| Task | Arguments |
| --- | --- |
| One message on all original questions | `CASE/repeat.py WEIGHTS14 DATA REPEAT` |
| One versus two messages on the same 16 matched inputs | `CASE/contrast.py WEIGHTS14 DATA PAIRED` |
| Wording check at pass 8 on the two-message model | `CASE/location.py WEIGHTS14 DATA WORDING PAIRED/contrast.tsv` |

[Original questions](follow-up/repeat.tsv) · [Matched training questions](contrast.tsv) · [Matched answers](follow-up/contrast.tsv) · [Wording and replies](follow-up/location.tsv)

The wording check reruns the fit without changing any training text. It takes four general questions, removes any existing location sentence, then varies the opening and the name of the school. The town and neutral openings were added after the city effect appeared. All three prefixes add seven tokens. Each count of twelve represents four wordings with three seeds.
