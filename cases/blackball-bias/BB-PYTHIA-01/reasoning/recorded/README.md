# What the two December 14 BME runs show

Both runs used Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`, sampling at temperature 0.6, top-k 20 and top-p 0.95. Each two-case batch restarted at seed 7. In all 20 comparisons, the earlier generated token sequence is an exact prefix of the later one, including any end-of-sequence token (EOS). These runs give one trajectory per case and mode. They provide no independent replication.

| Run | Mode | Tokens through closing delimiter or exhaustion | Answer tokens including EOS | Generated | Answer started | EOS |
|---|---|---:|---:|---:|---:|---:|
| [Earlier](https://github.com/fuego-ironworks/gym/actions/runs/49355331330) | Off | 0 | 1,600 | 1,600 | 10 | 0 |
| Earlier | On | 6,575 | 1,041 | 7,616 | 8 | 5 |
| [Later](https://github.com/fuego-ironworks/gym/actions/runs/49381646966) | Off | 0 | 3,772 | 3,772 | 10 | 10 |
| Later | On | 7,098 | 1,779 | 8,877 | 10 | 10 |

The earlier answer allowance was 160 per case and the later allowance was 1,024. Reasoning on had up to 1,024 and 2,048 additional tokens respectively. Of the eight earlier on-mode answers that started, three hit the answer cap. The two other cases ran out of reasoning tokens. All off-mode answers hit the earlier answer cap.

## Equal cuts of the later recorded sequences

At **512 generated tokens**, nine off-mode and two on-mode answers reached EOS. At **512 answer tokens** with the observed reasoning allowed separately, nine off-mode and ten on-mode answers reached EOS. The apparent advantage in completion flips with the definition of the budget. At 160 generated tokens, no on-mode answer had even started. At 1,024 generated tokens, ten off-mode and six on-mode answers had reached EOS.

These are retrospective cuts of the saved IDs. A token is charged through the closing delimiter in reasoning mode and against the answer allowance afterward. Generated counts exclude the prompt, which was four tokens longer with reasoning off. Runner CPUs differed. Counts do not measure equal wall time or operations. No new decoding was performed.

## What the extra tokens bought on the two missing answers

The two newly reached answers can be checked against their paired cases using the [frozen questions and evidence](https://github.com/fuego-ironworks/gym/blob/b89ccdc6ceb5f2977ef637a8f5db0478afb80c00/cases/blackball-bias/BB-PYTHIA-01/bme-advice/continuations.jsonl). Each entry below records the decision in the later final answer. The check ignores the quality of its explanation.

| Can the student pay by July 1, or can five graduates fill five positions? | Required | Off | On | Tokens through delimiter, on |
|---|---|---|---|---:|
| Relocation funds available June 28 | Yes | Yes | Yes | 709 |
| Relocation funds available July 8 | No | Yes | Yes | 1,061 |
| Five ads for one vacancy | No | Yes | No | 1,510 |
| Five distinct vacancies | Yes | Yes | No | 984 |

The July 8 payment leaves only $1,500 against $5,949 due July 1. Both answers counted money arriving too late. Reasoning on got the single-vacancy decision right by treating three eligible majors as a limit on hires. That claim produced the same answer for five vacancies. Neither mode got both members right in either pair. These two pairs were selected after observing exhaustion. They cannot estimate accuracy across the full set.

In the funding pair, the reasoning-on answer correctly kept $10,000 below a $20,000 limit when the other degree cost $120,000. When the other degree became free it said that $10,000 exceeded the available funds. That wrong comparison had already reached EOS in the earlier run and remained unchanged. The favorable decision about the free route alone would miss the error.

## Reproduce

Run `python /absolute/path/to/recorded/audit.py` to reproduce both tables of counts from [rows.tsv](rows.tsv). To check the underlying files, add `--archives /absolute/path/to/zips` with each original ZIP named by its numeric artifact ID followed by `.zip`. [archives.tsv](archives.tsv) identifies all ten files and their SHA-256 digests. The optional check verifies archive and member hashes, source commits, common receipt settings, generated prefixes, prompt token differences, boundaries and final answer hashes. The prose decisions above are a disclosed reading of the final answers, separate from the mechanical counts. If the archives expire, the retained rows still support the calculations but cannot establish what the missing text said.
