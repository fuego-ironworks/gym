# Who knew when the banks were hiring?

Gary Stevenson earned a high first in his first year at the London School of Economics. By the time his friend Matic asked how many applications he'd sent, his classmates were comparing interview questions. Stevenson had sent none.

Suppose somebody across town could watch every LSE lecture for free. Which part of the opportunity would they still lack? The banks choose where to recruit. Students can pass on the names, dates, questions and rules that make it possible to compete. Rich families can know what banks will want on a CV years before a student has to produce one. A student can master the syllabus and miss the selection round.

The case also follows what happened when Stevenson *did* get advance information. Luke approached him because of his reputation for maths and explained the Citibank competition. Stevenson had three days to prepare before others heard the rules. He later devoted about three weeks to the final and barely attended class. The same person had mathematical ability before and after the tip. What changed was his chance to use it.

## Evidence

* [The Trading Game, UK paperback, pp. 11–17](https://cdn.penguin.co.uk/dam-assets/books/9781802062731/9781802062731-sample.pdf#page=23). The air force commander, oligarch and Politburo member are part of a joke about prior family power. The supposed trip from simultaneous equations to government office is satire. Pages 12–17 cover the first-year result, applications, Matic and the CV. His decision against the conventional applications is different from a bank rejecting him.
* [Pages 18–20](https://cdn.penguin.co.uk/dam-assets/books/9781802062731/9781802062731-sample.pdf#page=30) and [p. 27](https://cdn.penguin.co.uk/dam-assets/books/9781802062731/9781802062731-sample.pdf#page=39) cover Sagar's account of classmates' surprise, Luke's intervention, the two intervals and the Post Office.
* [Stevenson interview, 06:23–07:20, transcript mirror](https://zencastr.com/z/upECuAby). He explains that he did not yet have the final results he meant to compete on and that affluent families had prepared for the CV comparison. This is the same witness.
* [Social Mobility Commission, 2016, chapter 3](https://assets.publishing.service.gov.uk/media/5a81aff0ed915d74e62339c0/Socio-economic_diversity_in_life_sciences_and_investment_banking.pdf#page=72). The later study drew on 52 voluntary interviews across roles. See pp. 68–70 on target campuses and degree subject, pp. 71–72 on Spring Week and summer interviews, and [pp. 79–80](https://assets.publishing.service.gov.uk/media/5a81aff0ed915d74e62339c0/Socio-economic_diversity_in_life_sciences_and_investment_banking.pdf#page=91) on advance notice and paid work. These are independent accounts of a mechanism. They supply no estimate of the return to LSE teaching and no current recruiting calendar.

## Training and Super RAG

The [index](index.tsv) joins the [shared preference data](../../../../llm/models/college-prior-seed-preference-pairs.jsonl) by exact prompt. Each of 12 contrasts has two sides. Each side has two short questions and a request for explanation. In the other half of each contrast the preferred and rejected answers switch places. A rejected explanation may be true of the other situation. The deadline and interview-rule contrasts are invented examples. The records in [evidence.jsonl](../../../../llm/models/rag/pythia/evidence.jsonl) provide background for them. Their hypothetical rules come from the questions.

* SFT fits the 72 preferred responses, including end tokens.
* DPO uses the same 72 prompts with both responses. Each comparison uses its own frozen starting log odds. Both fits start from the same base.
* Super RAG retrieves via [whole-word cues](../../../../llm/models/rag/pythia/routes.jsonl) from the question alone. The inference comparison adds the returned claims and their limits to the **same fitted weights**. Both candidates see identical evidence. The indexed control bypasses retrieval and supplies just the records selected for the contrast, in the same order for both sides. The model never sees the reference IDs, routing instructions, scoring criteria or an answer key. The evidence can state the answer.

The 24 `test` questions have new wording. The [12 discussion questions](discussion.tsv) require synthesis, for example separating a blind test from who learned about the vacancy. The two date questions change the month while holding the result date fixed. A response that always credits grades or always dismisses them must fail one side. This entire public family is for development. Keep it together and outside independent evaluation.

## Replay

Use the [existing Gym runner at 591da04](https://github.com/fuego-ironworks/gym/blob/591da041e2d3990eeea3577bd305fd53a63d0266/llm/models/history_matrix.py) in a separate checkout. Its [manifest](https://github.com/fuego-ironworks/gym/blob/591da041e2d3990eeea3577bd305fd53a63d0266/cases/history-of-education/geiger/general/models.json) verifies the six files of [Pythia-14M-deduped](https://huggingface.co/EleutherAI/pythia-14m-deduped/tree/0412c27fd5dcade8d1ff02273769acfb0c71421b) by size and SHA-256. Use Python 3.12, torch 2.8.0+cpu, transformers 4.56.2, tokenizers 0.22.2, huggingface_hub 0.36.2 and safetensors 0.8.0.

Substitute absolute paths for CASE (this folder), RUNNER (the pinned checkout's `llm/models`), WEIGHTS (base snapshot directory) and WORK (scratch). Each output directory must be new. Keep weights outside Git.

```text
python3 CASE/prepare.py WORK/data
python3 RUNNER/history_matrix.py --threads 1 --seed 7 --passes 2,8,16 --save --objective sft --data WORK/data --weights WEIGHTS --out WORK/sft
python3 RUNNER/history_matrix.py --threads 1 --seed 7 --passes 2,8,16 --save --objective dpo --data WORK/data --weights WEIGHTS --out WORK/dpo
python3 CASE/rag_eval.py --runner RUNNER --weights WEIGHTS --out WORK/context-base
python3 CASE/rag_eval.py --runner RUNNER --weights WEIGHTS --fit WORK/sft --out WORK/context-sft
python3 CASE/rag_eval.py --runner RUNNER --weights WEIGHTS --fit WORK/dpo --out WORK/context-dpo
python3 CASE/rag_eval.py --indexed --runner RUNNER --weights WEIGHTS --out WORK/indexed-base
python3 CASE/rag_eval.py --indexed --runner RUNNER --weights WEIGHTS --fit WORK/sft --out WORK/indexed-sft
python3 CASE/rag_eval.py --indexed --runner RUNNER --weights WEIGHTS --fit WORK/dpo --out WORK/indexed-dpo
python3 CASE/report.py WORK WORK/results
```

[Results and scoring](RESULTS.md)
