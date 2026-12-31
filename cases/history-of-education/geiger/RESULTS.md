# The model learned the answer vocabulary faster than the associations

[Protocol and replay](README.md) · [Syllabus records](https://github.com/bl4ckb4ll/syllabus/tree/de5823544ca53a49a97e7240919295ad2f6a97d7/history-of-education/geiger)

Pythia-14M-deduped, supervised full-weight updates on CPU, no retrieval. Each result below is a count at update 256. A joint hit requires a terminated exact free answer and a strict likelihood win. The familiar column uses the original first wording, including those omitted from the omission fit.

| Training set and seed | Familiar joint | Reworded joint | Reworded rank only¹ | Combination joint |
|---|---:|---:|---:|---:|
| 83 records, 7 | 4/83 | 0/83 | 68/83 | 0/24 |
| 83 records, 19 | 12/83 | 4/83 | 67/83 | 0/24 |
| 83 records, 31 | 9/83 | 0/83 | 68/83 | 0/24 |
| Shuffled, 7 | 0/83 | 0/83 | 69/83 | 0/24 |
| Omit Hopkins opening, 7 | 6/83 | 1/83 | 68/83 | 0/24 |
| Eight records, 7 | 8/8 | 5/8 | 7/8 | 0/3 |

¹ Counts every ranking win even when generation fails. The three larger unshuffled fits answer the same 83 records with different training orders. The four successful new wordings all occurred in one fit. The correctly generated answers were one half, Edinburgh, 18 and $2,000. None of the three fits gave correct replies on the six changed-evidence probes at the end. Reading the [ten longer answers](results/explanations.tsv) from the full seed 7 fit, I found no adequate explanation against the stated criteria. That is a qualitative reading. No external judge was used.

## Where the apparent 82% comes from

The shuffled fit preferred 69 correct completions out of 83, slightly more than any correctly paired fit. The competing text often had never served as a short target. Pooling the three full fits, the model preferred the correct answer on 167/180 such items, up from 93/180 at step zero. When the competitor was also a correct short training answer, the count was 36/69, down from 39/69. These are different question sets, so the difference cannot be attributed to lexical familiarity alone.

The nine pairs that actually exchange the two candidates are more revealing. Of 27 reworded pairs across three fits, one passed both rankings and none passed both free responses. The model could often identify the kind of text that appeared in training while missing which answer went where. The same checkpoints and questions recur across comparisons.

| Update | Familiar joint /249 | Reworded joint /249 | Reworded ranking /249 | Combination joint /72 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 132 | 0 |
| 8 | 1 | 1 | 153 | 0 |
| 32 | 1 | 1 | 198 | 0 |
| 64 | 3 | 2 | 203 | 0 |
| 128 | 7 | 4 | 202 | 1 |
| 256 | 25 | 4 | 203 | 0 |

The step 128 combination hit was Mary Garrett. The donor clue could suffice without linking both premises. No final fit recovered this answer on the synthesis question.

## Why keep the small fit?

On eight facts with 24 training examples, reworded joint hits progressed through 0, 1, 1, 3, 1, 5. At the end, Western Reserve tuition and expenses, and the two interwar business arrangements, survived rewording in both directions. The model gave 5.5% for both attendance years. It favored 54 and 12 in the respective Hopkins comparisons but gave “Harvard and Stanford” for both free answers. It also gave the same pair of schools on both reversed business prompts, earning one isolated hit. The untrained wordings, inversions and explanations remain essential even after perfect familiar recall. The small fit mixes reduced diversity with roughly ten times the exposure per row.

## An update that crosses a boundary twice

Ten probes at five starts in each of the full and small seed 7 fits give 100 observations per direction. With the actual next update, 12 of 100 ranking signs changed at the forward endpoint. The first derivative predicted the wrong endpoint sign 13 times. Randomizing coordinate signs while preserving every absolute displacement gave zero forward sign changes at one update length. This single sign draw per checkpoint is a scale comparison. All 100 measured forward gaps agreed with direct next-checkpoint evaluation within the specified tolerance.

The smaller fit at step 128 is instructive. Probe 10b asks about attendance in 1915. Measure log probability of 5.5% minus log probability of 15.5% along the straight segment to step 129. These interpolations are hypothetical weights, not snapshots of the optimizer in mid-step.

| Fraction | Measured gap (nats) | Local linear prediction |
|---:|---:|---:|
| 0 | +2.443 | +2.443 |
| ¼ | −0.457 | −1.342 |
| ½ | −0.465 | −5.127 |
| 1 | +0.184 | −12.697 |

After seeing the reversal, we sampled 33 points and bisected the two observed changes of sign. They fall near 18.2% and 85.8% of the segment in this FP32 run. A centered difference at 1/64 gave −15.115 against the analytic slope −15.140. A useful local slope extrapolated poorly over one update. At all 33 points the identical 16-token uncompleted reply discussed Western Reserve's fees. The two ranking reversals produced no change at all in the observed greedy prefix.

[Grid and generated tokens](results/grid.tsv) · [Crossing brackets](results/brackets.tsv) · [Derivative check](results/derivative.tsv) · [Full groups](results/summary.tsv) · [Pairs](results/pairs.tsv) · [Alternative answers](results/foils.tsv) · [Small groups](results/small-summary.tsv) · [Small pairs](results/small-pairs.tsv) · [Raw file hashes](results/receipts.tsv)

## Checks and limits

A fresh seed 31 run through eight steps reproduced the update trace, parameter hashes and step 8 evaluation bytes. Four focused tests passed. In the local CPU environment the broader suite passed 89 of 90 tests. An unrelated LoRA finite difference test also failed on the unmodified base 443a0bf769893e621bc07cea02d52ca9d031117b with the identical error of 6.080249226597715e-6 against 1e-7. This result is specific to the runtime in the protocol.

The first deformation check caught a byte mismatch after the restore path added a scaled zero to signed zero weights. Restoring by direct copy retained the signs and passed the hash check on every repeated sweep. The tests include signed zeros.

The results establish limited transfer on particular examples. There is no evidence here for reliable historical QA, acquisition from the full original text, a general law of model size or the origin of a representation during pretraining. For the next model, keep the paired swaps and full-vocabulary generation. Compare question sets at matched target exposure, including a short-answer-only condition to separate the contribution of longer explanations.
