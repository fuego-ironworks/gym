# Darrin Carlson on hiring UTI graduates

[BundysGarage, May 20, 2018](https://youtu.be/albtllR5BBM) published a 5:59
edit about hiring mechanics. [The training set](train.tsv) selects its complete
English captions once. The [March interview](https://www.youtube.com/watch?v=4NHKXE0VqXc&t=60s)
and [October edit](https://www.youtube.com/watch?v=uNj2dagZWpo) cover the same
hires. They belong to the same account for training and evaluation.

[Blackball’s employer record](https://github.com/bl4ckb4ll/blackball/blob/d71dd74e324f314173e5f6d4f2d4169e73bd0ba0/economics/automotive-technician-pay/uti-carlson-2018.md)
uses the same source ID, `bundysgarage-carlson-uti-2018`. The training document
contains only the dialogue in the selected captions. The model sees the
interviewer’s questions and Carlson’s own qualifications. The source ID,
description, interpretation and any proposed answers stay outside the text.

## Prepare one document

[prepare.py](prepare.py) exposes `training_texts()` and writes one JSONL
record with a single `text` field when run with a new output path. By default
it requests the English track with `youtube-transcript-api==1.2.3`. It skips
automatic captions. For offline use, pass a saved UTF-8 caption file to
`training_texts(path)` or use `--captions`. Keep the capture and output
outside Git.

On December 20, 2026, the direct YouTube caption request was blocked from
the test host. The working source was the [short video URL](https://youtu.be/albtllR5BBM)
read with Exa. Save the returned Markdown with its `## Transcript` section,
or just the cues without timestamps. Both inputs produced identical bytes.
The loader joins whitespace with single spaces, preserves spelling and
capitalization, and checks the UTF-8 digest before writing anything.

## Verify the training input

Run [check_training.py](check_training.py) with the prepared JSONL path
and the local model directory as its two arguments. It verifies the six
[Pythia-14M assets](../bme-advice/cpu-models.json), checks lossless tokenization
and runs one AdamW update in memory. It never saves the changed weights.

| December 20, 2026 CPU check | Result |
| --- | --- |
| Training JSONL SHA-256 | `e3c53311f378955424f54c4414ea51de2a20452fec0a0071d4d50be13de3deba` |
| Caption text | 6,223 UTF-8 bytes, 1,980 tokens |
| With a boundary on each end | 1,982 of 2,048 positions, no truncation |
| Mean next-token loss on this document | 4.032549 before, 3.960255 after |

Python 3.12.16, CPU PyTorch 2.4.1, Transformers 4.44.2, Tokenizers 0.19.1,
one thread, seed 7, learning rate 0.00001. The check establishes that the
entire transcript can drive an update. Recall and transfer remain untested.
