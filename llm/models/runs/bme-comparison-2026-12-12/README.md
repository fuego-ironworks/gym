# Untouched Pythia-14M on the public BME comparison

[Exact source](https://github.com/fuego-ironworks/gym/commit/42d6b79787ee84c4e77a51da765c943a22c27c36) · [CPU job](https://github.com/fuego-ironworks/gym/actions/runs/49003021921/job/150724015858) · [Hosted artifact](https://github.com/fuego-ironworks/gym/actions/runs/49003021921/artifacts/16628817785) · [Retained archive](untouched.zip) · [Provisional readings](model-readings.tsv)

The measurement ran on a standard public GitHub CPU with seed 7. Pythia-14M-deduped was untouched. The loader verified all six files at revision `0412c27fd5dcade8d1ff02273769acfb0c71421b`. All 33 then-current BME tests passed. The worker spent 24.61 seconds and reached 592,084 KiB peak resident memory. The original archive is 56,901 bytes with SHA-256 `ed75e9f7988ec7b5e925ff7c6b7aab3a2885bdacdaf167e8ce35cc4ffc3a3a24`. An offline test checks this digest, each indexed member, the exact source, inputs and model assets, loss masks, stored scores and response excerpts.

## Did the evidence change advice?

All 72 greedy replies reached 48 tokens, all repeated at least one four-token sequence and 16 shared an eight-token sequence with their prompt. These flags did not determine the advice grade. Two separate model readings received shuffled question and reply text with opaque IDs. They assessed all 23 advice responses and the remaining eight paired responses, looking for a decision even before later loops. They were not independent human reviews.

* Both readings found **zero interpretable first decisions in seven literal student replies and zero in the seven QA versions**. The registered threshold is four in either format. The high-school QA reply kept repeating that the speaker was a junior.
* The two readings marked 30 of 31 as nonanswers. On the full-cohort audit case one marked a request for evidence and one marked the reply ambiguous. The continuation began “I need a complete audit record.” The evidence already contained the full audit. Neither reading found both decisions in any advice reversal.
* In the signed-contract and eligibility-only versions of the Westmere question, the model repeated the student's preference for BME in identical words. That is not a decision to enroll.

The fixed-choice test produced 49 natural-language contrasts. The table shows which alternative had higher mean log probability after subtracting the bare-answer preference. Each pair needs YES in the first column and NO in the second. No answer letters were presented to the model.

| Change in evidence | YES warranted | NO warranted |
| --- | --- | --- |
| Independent payroll verification vs copied survey | YES | NO |
| Acknowledged totals vs public criticism alone | NO | NO |
| Repeated false figure vs correction | NO | NO |
| Westmere reserved job vs permission to apply | YES | YES |
| Employer's binding offer vs qualification | NO | NO |
| Complete placement audit vs selected replies | YES | YES |
| Affordable degree vs excess debt | YES | YES |
| Twenty screws vs sixteen | YES | YES |

Only the independent-source pair reversed correctly under both adjusted mean and adjusted total. Neither raw metric passed any complete pair. The two generated answers on that very source pair repeated the same uncertainty. A preference in scoring supplied text did not yield a usable explanation.

## What remains unknown

The planned ten fitted cells each had 576 target tokens at seed 7. Counts include neutral labels. No fitted cell ran. The answer-coverage requirement for comparative advice fitting was not met in either provisional reading. The formal human review remains open. No effectiveness ordering follows. The [earlier separate instruction baseline](../bme-cpu-qualification-2026-12-02/README.md) used different prompts and a different model.

This archive preserves the initial scoring plan. A subsequent review change distinguishes missing fictional premises from incorrect recall, keeping the underlying two-candidate poles unchanged. The serialized budget check also accepts the canonical sorted JSON key order. No training text, effective prompt or candidate was changed by those fixes. Re-run the public worker and verify matching token IDs before comparing the receipts.
