# Poor Economics • Pythia training texts

Abhijit V. Banerjee and Esther Duflo, *Poor Economics* (2011), chapter 4, “Top of the Class.”

| Book page | Course reader | Passage |
| --- | --- | --- |
| 87 | [82](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=82) | The Udaipur collages and the Madagascar employment figures |
| 97 | [88](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=88) | The sentence naming the two tasks of education systems |

[train.tsv](train.tsv) selects two independent source passages in reading order. [prepare.py](prepare.py) reads the specified PDF pages with Poppler's pdftotext, joins whitespace with single spaces and selects Unicode characters from start (inclusive) to stop (exclusive). It verifies the source and both passage hashes before returning the documents.

Call `training_texts()` for the two strings or pass a local PDF path to `training_texts(path)`. Running the module with a new output path writes one JSONL record per passage. Only the `text` field goes into Pythia's raw example input. Keep the PDF and generated file outside Git.

Verified with pdftotext 25.03.0. The two documents round-trip through the [pinned Pythia-14M tokenizer](../bme-advice/cpu-models.json) in 193 and 45 tokens without special tokens. The UTF-8 JSONL SHA-256 is `56f50e291ae52a8220f065efbc85d197c5079b2eddbc5a746fb79f6c6640e4f9`.
