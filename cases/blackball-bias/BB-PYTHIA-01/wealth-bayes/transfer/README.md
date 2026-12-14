# Which group supplies the denominator?

An employer reports 25 graduates among 30 employees. A school reports 25 employees among 50 graduates. Answering 50% both ways gets one item right and zero pairs right. A pair passes only if the model answers both questions correctly.

This extends the [wealth and education experiment](../README.md) with component training, a test of numerical copying, and a separate test of group selection. All populations are fictional. All scores below come from local CPU model runs.

## The strongest result depends on the training seed

Ask the model to name the denominator group. There are two possible names, graduates and employees. Keep the number of training questions at 384 and start every fit from the same saved Pythia 14M parameters. Train with one, two or four question forms. Test on eight new combinations of counts. Show the facts in both orders. Each cell counts complete pairs out of 16 for each seed, in order 29 / 71.

| Example of one direction | 1 form | 2 forms | 4 forms |
| --- | ---: | ---: | ---: |
| What percent of graduates are employees? | 16 / 16 | 16 / 16 | 16 / 0 |
| Employees make up what percent of graduates? | 16 / 0 | 16 / 16 | 16 / 0 |
| Among graduates, how common are employees? | 16 / 8 | 0 / 10 | 16 / 0 |
| How common are employees among graduates? | 0 / 0 | 0 / 0 | 16 / 0 |
| In the population of graduates, what share are employees? | — | 16 / 16 | 16 / 0 |
| What share are employees in the population of graduates? | — | 16 / 16 | 16 / 0 |
| Out of every hundred graduates, how many are employees? | — | 0 / 16 | 16 / 0 |
| How many are employees out of every hundred graduates? | — | 16 / 16 | 16 / 0 |

Each fit trained on the first one, two or four forms in the table. The first test used the top four rows. After seeing the difficulty with “among”, we added those two forms to training and introduced four fresh test forms, the bottom four rows. The two-form fits were reproduced with identical final parameters and outputs on all original questions before comparing the new ones. With either training schedule the count combinations and fact order at each step match. Every update has four examples of each correct group. The seed varies the numbers assigned to the training examples. No example uses the held-out count triples for training.

* Two forms gave 64/64 pairs on familiar syntax, 10/64 on the two “among” forms, and 112/128 on the four new forms.
* Four forms gave 128/128 pairs across all eight forms at seed 29 and 0/128 at seed 71. The latter said “graduates” 256 times. Its last training loss was still 0.515. With the four completely new forms alone, performance changed from 48 to 64 pairs at seed 29 and from 64 to 0 at seed 71, each out of 64.
* At seed 29 the four-form run could feed the correct denominator choice to a calculator on all these cases. The calculator has the exact counts and overlap supplied separately. No points for arithmetic or interpreting new group names follow from this result.

See [first follow-ups](followups.tsv), [word order](order.tsv) and [paired changes](order-change.tsv). The average change on the four new forms was −37.5 percentage points. The scenario bootstrap repeats that same number because all eight count triples had the same average difference. The opposing seed effects show how misleading that interval alone would be. No training schedule has qualified for general use.

## First test with numerical answers

[All results](summary.tsv) cover 328 prompts, 164 pairs per run. The 96 new component prompts use familiar answer values with other inputs and phrasings. [216 earlier diagnostic prompts](operations.tsv) cover copying, denominator choice, division, conditional probability, Bayesian updating, wealth adjustment and bootstrap draws. [16 new job prompts](causal.tsv) change who receives a credential or the employment rates within family groups. No prompt offers alternative answers. These tests are held out from the extra fitting. Some topics and numbers are familiar from the [parent experiment](../README.md). They were chosen for diagnosis, so the results are exploratory.

| Extra training on Pythia | Copy pairs | Denominator pairs | Division pairs | Probability, bootstrap and causal pairs |
| --- | ---: | ---: | ---: | ---: |
| None, starting fit, one run | 0/16 | 0/16 | 0/16 | 0/68 |
| Copy | 25/32 | 0/32 | 0/32 | 0/136 |
| Denominator count | 2/32 | 0/32 | 0/32 | 0/136 |
| Division | 0/32 | 0/32 | 0/32 | 0/136 |
| All three interleaved | 5/32 | 0/32 | 0/32 | 0/136 |
| Same mixed examples with partner targets exchanged | 0/32 | 1/32 | 0/32 | 0/136 |
| Denominator preference training | 0/32 | 0/32 | 0/32 | 0/136 |

Columns one to three count the 96 new prompts only. The final column counts 16 conditional, 16 Bayesian, 16 effect, 12 bootstrap and 8 job pairs per run. The remaining 48 older component pairs are separate in the full table. The extra fits have two seeds each. The supervised denominator runs got 25/64 individual items but only changed their reply on 2/32 reversals. Preference training used exactly the same inputs and the partner's answer as a rejected response. One seed repeated “bes” until the token limit and the other returned an empty reply on all 32 denominator prompts.

The three untouched base models, Pythia 14M, DistilGPT2 and SmolLM2 135M, exhausted the six-token cap on all 328 prompts each. All 16 runs got zero of the 68 full reasoning pairs even when a correct, terminated first line was accepted. The cap and prompt strongly affect this test. The two larger base models received no extra training.

The job cases make the distinction between family resources and a credential observable. In the hotel case half the candidates are owners' children. A lottery gives diplomas to 75% of them and 25% of others. Both worlds show 65% versus 35% hiring by diploma status. In one, owners' children get hired at 80% either way, other applicants at 20% either way. In the other the corresponding within-family rates are 70% versus 50% and 50% versus 30%. The average effect is zero in the first world and 20 points in the second. The separate effect questions allow 0, +40, +32 and −8 points with identical 74% versus 26% observed rates. These are identification checks under explicit assignment assumptions, with no empirical claim about real diplomas.

## What did copying teach?

The eight supervised number targets are 10, 20, …, 80. Each is a single token with a leading space. Each occurs once per update under all five supervised schedules, including the reversed targets. On the new copy prompts the two fits got 30 and 25 of 32 individual answers correct, up from zero. The [scenario bootstrap](change.tsv) for complete copy pairs gives +78.125 points, with percentile limits +65.625 and +90.625. On the older numbers each fit got 4/32 individual items and zero pairs.

The [copy follow-up](cross) crossed four wordings with the eight practiced numbers and the eight one-token numbers obtained by adding one. Both refits reproduced the original copy parameter hashes. They got 47/64 familiar and 0/64 adjacent answers correct. All 64 adjacent replies were among the practiced multiples of ten, even though 47/64 correct targets ranked above their specific foil. Six questions recur from the earlier copy set. Scores stay separate. SmolLM2 supplied a correct first line on 24/32 of each set. DistilGPT2 supplied zero. Neither base model ended a reply within the cap.

## Scoring and reproduction

The runner uses the short wrapper `Question: {prompt}\nAnswer:` throughout. It omits the rounding and output instructions used in the parent run. Whole numbers use nearest integer with ties away from zero. Failure on a fractional case can include output convention errors. The all-integer component and group tests avoid this ambiguity. Greedy exact match requires the answer, ignoring surrounding whitespace, then the end token within six tokens total. The secondary line score uses the parent parser for numbers and a complete, stripped line for names. A positive log ratio means the model ranked the full correct answer including the end token above the partner answer. Ties fail. TSV cells can contain embedded tabs, spaces and newlines. Use a TSV reader.

The [main script](../../../../../llm/models/wealth_transfer.py) generates component cases and fits. AdamW uses a 0.0005 learning rate, zero weight decay, gradient norm clipping at 1, dropout off, and frozen input and output embedding matrices. Each fit runs for 48 updates with eight questions per batch. The [preference run](../../../../../llm/models/wealth_preference.py) uses the change in correct-minus-partner log probability from the starting fit, with beta 0.1. The first seed-29 division attempt stopped after logging step 36 (loss 1.527, rounded), before any answer or completed trace was written. Its rerun started from the same checkpoint and reproduced the displayed losses at steps 12, 24 and 36. All completed fits are retained.

Changes are computed on complete-pair indicators averaged within a scenario over wordings and available seeds. Draw whole matched scenarios with replacement 5,000 times, seed 42. Report inclusive percentile endpoints at 2.5% and 97.5%. There are six bootstrap scenarios and eight per other family. These are sensitivity checks for constructed examples. They exclude variability from other training seeds, wordings or populations.

From the repository root, use Python 3.12.16, CPU torch 2.8.0, transformers 4.56.2 and the exact [pinned model directories](../models.json). Replace the example paths. Use fresh output directories. The copy, group order and preference follow-ups check against committed receipts. Parameter hashes can depend on the numerical runtime and thread count.

```text
python3 -B llm/models/run_wealth.py --model pythia-14m --arm varied --weights /models/pythia --out /tmp/initial --save /tmp/fitted
python3 -B llm/models/wealth_transfer.py --assets /models/pythia --saved /tmp/fitted --out /tmp/runs
python3 -B llm/models/wealth_transfer.py --assets /models/pythia --saved /tmp/fitted --out /tmp/runs --seed 71 --arms copy denominator divide mixed swapped
python3 -B llm/models/wealth_preference.py --assets /models/pythia --saved /tmp/fitted --out /tmp/runs
python3 -B llm/models/wealth_transfer_base.py --model smol --assets /models/smol --out /tmp/runs/smol
python3 -B llm/models/wealth_transfer_base.py --model distil --assets /models/distil --out /tmp/runs/distil
python3 -B llm/models/wealth_copy_transfer.py --assets /models/pythia --saved /tmp/fitted --out /tmp/cross
python3 -B llm/models/wealth_group.py --assets /models/pythia --saved /tmp/fitted --out /tmp/groups
python3 -B llm/models/wealth_group_order.py --assets /models/pythia --saved /tmp/fitted --out /tmp/order
python3 -B llm/models/wealth_transfer_report.py
python3 -B -m unittest discover -s tests -p 'test_wealth*.py'
python3 -B -m unittest discover -s tests -p 'test_transfer_causal.py'
```

The last three commands require only the standard library. They regrade committed responses, check the repeated fits and reconstruct the answer keys, including enumeration of all ordered bootstrap samples. To regrade a replication, place its runs, cross, groups and order directories into a separate checkout in place of the committed ones. The main score table, follow-ups and two change tables are generated from these files.
