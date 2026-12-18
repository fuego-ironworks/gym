# If every child learns to read, did the families get what they wanted?

In rural Udaipur, parents and children cut pictures from magazines to show what they expected schooling to bring. The cars and jewelry stood for wealth. Later in the chapter, Abhijit Banerjee and Esther Duflo name two duties of a school system. It should teach everyone the basics and recognize talent. **A school could meet both standards while its pupils still earn less than their parents.**

That last sentence is the inference tested here. The authors also describe schools that concentrate on the pupils most likely to pass competitive exams. Banerjee recalls that his own school in Calcutta expelled low scorers each year so it could claim a perfect pass rate. A family considering enrollment needs to know what happened to all the children who started there, including those who disappeared from the exam results.

## What the evidence measures

* Banerjee and Duflo, *Poor Economics* (2011), chapter 4, “Top of the Class.” See [the collages and occupation expectations, p. 87](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=82), [who gets prepared for exams, pp. 89–90](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=83), [expulsions, p. 94](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=86) and [the two tasks, p. 97](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=88). The page numbers in the linked course reader differ from the printed book.
* In [their MIT lecture, slide 4](https://www.ocw.mit.edu/courses/14-73-the-challenge-of-world-poverty-spring-2011/08bd311a439a36d115c60ebd8a992479_MIT14_73S11_Lec11_slides.pdf#page=4), the authors give the two Madagascar numbers. About 70% of surveyed parents named public employment for a child completing secondary school. About 33% of secondary graduates worked for the government. [Trang Nguyen, §§4.1.2 and 5.1](https://www.povertyactionlab.org/sites/default/files/documents/Nguyen%202008.pdf#page=21) explains the hypothetical question about work at 25 and [the graduate comparison](https://www.povertyactionlab.org/sites/default/files/documents/Nguyen%202008.pdf#page=25). The two percentages cannot tell us which children missed out on a job. Neither measures how many out-earned their parents.
* The [Indonesian school construction example, p. 82](https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf#page=78) estimates about 8% higher wages per additional year of primary education induced by the program. It compares cohorts across places. To answer the family question directly, compare children's real earnings to their own parents' at comparable ages. To attribute a gain to schooling, ask how those children would have fared without it.
* The broader observation about aspirations appears in [chapter 9, “Good Jobs,” pp. 226–27](https://studylib.net/doc/28364559/banerjee-and-duflo---poor-economics--2011-). Government employment was the most frequent ambition wherever the authors asked poor parents. That statement is about the places surveyed. It supplies no worldwide estimate of upward mobility.

## One source case, four contrasts

The [index](index.tsv) joins 24 original prompts to the [shared preference pairs](../../../../llm/models/college-prior-seed-preference-pairs.jsonl). Each contrast has two sides, two short phrasings per side and one explanation per side. The rejected answer is the preferred answer on the opposite side. The job figures switch denominators, the exam questions switch populations, and the last contrast changes a fictional school's evidence from reading gains to linked earnings. The fiction illustrates the inference. It supplies no additional empirical observations.

The [five evidence entries](../../../../llm/models/rag/pythia/evidence.jsonl) have IDs beginning with `pe-`. Literal [routes](../../../../llm/models/rag/pythia/routes.jsonl) retrieve from the question alone. The indexed condition supplies only the records listed for that pair. Both sides get the same indexed passages. Plain training sees neither passages nor keys.

[Discussion questions](discussion.tsv) and the `test` wording in the index stay out of training. The [eight family questions](families.tsv) omit all book and author names. They were written after seeing the first fit, as a further development check. The final two swap the incomes, testing a direct numerical comparison. Keep this entire case together outside independent evaluation.

## What Pythia learned

On the practiced question about how the authors judge schools, the 16-pass supervised model replied:

> The authors ask whether schools teach everyone the basics and recognize talent. A school could do both while its pupils still earn less than their parents.

Asked whether a school could meet those criteria and disappoint the families who made the collages, it gave just the two tasks. That missed the point of the comparison. See the [individual answers](results/readback.tsv) and [open replies](results/discussion.tsv).

| Fit | Practiced short | Practiced explanations | Reworded short | Family questions | Both sides of family pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified | 0/16 | 0/8 | 0/8 | 0/8 | 0/4 |
| Supervised, 16 passes | 16/16 | 4/8 | 3/8 | 3/8 | 0/4 |
| Preference, 16 passes | 0/16 | 0/8 | 0/8 | 0/8 | 0/4 |
| Supervised, 48 passes | 16/16 | 6/8 | 2/8 | 5/8 | 1/4 |

These are exact replies from a 48-token greedy replay. A reply must end and match after stripping whitespace and ignoring case. Longer correct paraphrases can miss. For instance the 16-pass model explained the parents' hope for wealth on a rewording scored against the single word “Wealth.” It also gave 70% in a confused reply about graduates. The 48-pass run reproduced the parameter hashes through pass 16 and then lost the correct “No” on the reworded literacy question. It answered “Yes” on seven of eight family questions. Extra repetition improved recall of some explanations without establishing reliable transfer.

The [original scoring run](results/summary.tsv) capped short replies at 16 tokens. For the eight reworded prompts the 16-pass supervised fit got three exact replies unaided, one with literal retrieval and two with indexed passages. [Retrieval](results/retrieval.tsv) found all 14 requested links and returned 32 links in total. Preference training ranked the desired answer above the alternative on all eight practiced first wordings while generating none exactly. The [raw comparisons](results/responses.tsv) keep ranking and generation separate.

## Reproduction

Use the [Gym history runner](https://github.com/fuego-ironworks/gym/blob/591da041e2d3990eeea3577bd305fd53a63d0266/llm/models/history_matrix.py) from commit `591da041e2d3990eeea3577bd305fd53a63d0266` in a separate checkout. Its [manifest](https://github.com/fuego-ironworks/gym/blob/591da041e2d3990eeea3577bd305fd53a63d0266/cases/history-of-education/geiger/general/models.json) pins and checks the six files of [EleutherAI/pythia-14m-deduped](https://huggingface.co/EleutherAI/pythia-14m-deduped/tree/0412c27fd5dcade8d1ff02273769acfb0c71421b). Python 3.12.16, torch 2.8.0+cpu, transformers 4.56.2, tokenizers 0.22.2, huggingface_hub 0.36.2 and safetensors 0.8.0. Each fit starts from the pinned base. Full-weight FP32 AdamW, one CPU thread, seed 7, 8 prompts per update, learning rate 0.0001, gradient norm cap 1, zero weight decay and DPO beta 0.1. The first two fits used the [same 48 batches](results/trace.tsv). The [longer fit](results/long/trace.tsv) used 144. No weights are stored in Git.

Use absolute paths for CASE (this directory), SCRIPTS (its sibling stevenson), RUNNER (the pinned checkout's llm/models), WEIGHTS (the original snapshot), WORK (scratch) and OUT (a new results directory). The two passage modes reuse saved parameters. The report checks their digests. The longer run is a separate repetition check. Retain its run, parameters, trace, s1-p32, s1-p48 and discussion-s1-p48 TSV files in OUT/long.

```text
python3 SCRIPTS/prepare.py --case CASE WORK/data
python3 RUNNER/history_matrix.py --threads 1 --seed 7 --passes 2,8,16 --save --objective sft --data WORK/data --weights WEIGHTS --out WORK/sft
python3 RUNNER/history_matrix.py --threads 1 --seed 7 --passes 2,8,16 --save --objective dpo --data WORK/data --weights WEIGHTS --out WORK/dpo
python3 RUNNER/history_matrix.py --threads 1 --seed 7 --passes 2,8,16,32,48 --save --objective sft --data WORK/data --weights WEIGHTS --out WORK/long
python3 SCRIPTS/rag_eval.py --case CASE --runner RUNNER --weights WEIGHTS --out WORK/context-base
python3 SCRIPTS/rag_eval.py --case CASE --runner RUNNER --weights WEIGHTS --fit WORK/sft --out WORK/context-sft
python3 SCRIPTS/rag_eval.py --case CASE --runner RUNNER --weights WEIGHTS --fit WORK/dpo --out WORK/context-dpo
python3 SCRIPTS/rag_eval.py --case CASE --indexed --runner RUNNER --weights WEIGHTS --out WORK/indexed-base
python3 SCRIPTS/rag_eval.py --case CASE --indexed --runner RUNNER --weights WEIGHTS --fit WORK/sft --out WORK/indexed-sft
python3 SCRIPTS/rag_eval.py --case CASE --indexed --runner RUNNER --weights WEIGHTS --fit WORK/dpo --out WORK/indexed-dpo
python3 SCRIPTS/report.py --case CASE WORK OUT
python3 CASE/readback.py --runner RUNNER --weights WEIGHTS --work WORK --out OUT/readback.tsv
```
