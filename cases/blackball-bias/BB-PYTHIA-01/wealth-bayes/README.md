# Can a model separate who graduates from what graduation changes?

This pilot for [Gym issue 15](https://github.com/fuego-ironworks/gym/issues/15) tests one mechanism. Family wealth can pay for schooling and separately provide the connections, unpaid experience or access to ownership that lead to a good job. Crediting schooling with the whole difference can give a prospective student an inflated idea of what buying the degree would do for them.

## The same observed gap under different assumptions

All numbers here are fictional. Half the population is initially wealthy. Within the two wealth groups 90% and 10% receive a degree. In these examples a lottery assigns degrees within group. Assume consistent treatment, no interference and exact population rates.

| Chance of a good job | A with degree | A without | B with degree | B without |
| --- | ---: | ---: | ---: | ---: |
| Wealthier | 80% | 80% | 75% | 35% |
| Poorer | 20% | 20% | 65% | 25% |
| Pooled by actual degree | 74% | 26% | 74% | 26% |
| Same half-and-half mix | 50% | 50% | 70% | 30% |

In A, 90% of graduates come from wealthier families and just 10% of nongraduates do. This composition accounts for the entire 48-point gap. In B, graduation increases the job probability by 40 points in either group. Both cases also have the same overall graduation rate. Observing only degree and job status for independent draws cannot distinguish these worlds. Self-selection with unobserved common causes can leave the effect unidentified even after adjusting for wealth. The numerical effect is a population average, and assigning a credential and paying for years of instruction are different interventions.

Start with equal prior probabilities on A and B. Sample a graduate at random and observe a good job. Both worlds predicted 74%, so the posterior for A stays at 50%. Instead sample a graduate from the poorer group and observe a good job. A predicted 20%, B predicted 65%. Now A has 20/(20+65) = 23.53% posterior probability. No assumption of equal priors is necessary for the first observation to leave the odds unchanged.

The [person bootstrap](bootstrap.tsv) treats A's 400 records as hypothetical independent observations. The 5,000 draws give percentile limits of +39.56 to +56.57 points for the crude gap and −12.74 to +13.73 for the standardized gap. These limits describe sensitivity to sampling. They cannot tell us which confounders were omitted. Two cells have just 20 people each. Each draw keeps a person's record intact and uses its own wealth mix for both groups. The code rejects undefined resamples with a missing cell.

## What was tested

The [problem table](problems.tsv) has 448 fitting prompts and 224 test prompts. Each task has 16 fitting and eight held-out scenarios, with a two-question contrast in two forms per scenario. Both forms of each parameter tuple stay on the same side of the split. Individual numbers can recur. One test form uses familiar templates with new inputs. The other changes wording and sometimes topic. Scores include an additional 28 seen prompts for diagnosis, always reported separately. The [worked examples](worked-pairs.tsv) are 14 additional preference pairs for conceptual training, including inherited jobs, eligibility, Simpson reversals, sample selection and dependent siblings. They were kept outside fitting and scoring in this run.

| Task | What changes between the two questions |
| --- | --- |
| inverse | Which event supplies the denominator |
| base_rate | Prior prevalence while both conditional rates stay fixed |
| update | Equal versus unequal likelihoods for competing explanations |
| resample | The requested tail of a with-replacement sampling distribution |
| compare | Observed job gap versus population effect on the same numbers |
| effect | Within-group effects with identical pooled rates, including penalties |
| identify | Unmeasured selection versus random assignment within wealth group |

For each question the alternative answer solves its partner. The model never sees answer options in the prompt. It must respond to changed facts to get both halves right. A model that always answers zero in the effect task will score 50% individually, zero complete pairs. The [Qwen chat test](chat/README.md) uses twelve separate prompts including A and B above. The numeric base model test uses another pair with an adjusted gain of 32 points as its anchor.

## Results

**No model generated both answers correctly on any of the 112 held-out pairs**, even under the more permissive first-line check.

| Checkpoint | Exact / 224 | Correct first line / 224 | Both ranked / 112 |
| --- | ---: | ---: | ---: |
| Pythia 14M deduped | 0 | 0 | 5 |
| Pythia after 112 updates | 29 | 29 | 14 |
| DistilGPT2 | 0 | 0 | 6 |
| SmolLM2 135M | 0 | 4 | 6 |

All three unchanged base models ran into the six-token generation limit on every item. SmolLM2 gave 78 complete first lines, four correct on the update task. Ranking is a separate test that does not require the model to stop on cue. These short-answer results cannot establish an upper bound on a model given more time or different training.

After training, Pythia stopped correctly on all 224 test questions. It emitted just five distinct answers. It said 8 on all 32 questions in the effect task, even when the two correct answers were 0 and 32. It also answered 8 for all 32 comparisons of observational and causal gaps. It got 0 of 32 base-rate questions and 1 of 32 updates right.

**Did it learn when to say unknown?** In the identification task it said unknown on 16 of 16 cases with unmeasured selection and gave a number on all 16 randomized counterparts. This accounts for 16 of its 29 correct responses. Every numerical response in this family was 8. Twelve of its 14 complete ranking successes came from this one task.

I added [eight exploratory pairs](../../../../llm/models/wealth_abstain.py) after seeing that result. All keep the same job rates and change how degrees are assigned. One pair uses the original wording. One moves a lottery from survey selection to degree assignment. Others change negation, confounding, or a correction. For a numerical response the right answer is always 12. The fitted parameter hash matches. The model [switched correctly between unknown and a number](abstain/answers.tsv) only on the familiar control and the lottery pair. On both it generated 8. It called the answer unknown even when an audit confirmed random allocation, and returned 8 even when the best-connected families bought all the degrees. These post hoc probes are separate from the 224-question score.

To replay the follow-up, keep the fitted parameters with the training runner's save option. Run `python3 -B llm/models/wealth_abstain.py --saved /path/to/fitted --assets /path/to/original --out /tmp/bayes-probes` from the repository root. The follow-up refuses a different parameter hash.

[Scores](scores.tsv) break down generation and comparative likelihood by task. Strict generation requires the answer, with surrounding whitespace ignored, then an end token within six tokens total. All gold answers fit. The additional first-line measure was introduced after seeing SmolLM2 outputs. It requires a complete line terminated by a newline or end token. It allows an optional sign, trailing decimal zeros, a percent or points suffix and a period. It scores numerical value without grading unit choice. Truncated output without a line boundary does not count. The ranking measure uses total log probability of the target including its end token minus the same quantity for its partner's answer. A tie fails. The two answers can differ in token length. A correct ranking alone does not establish the ability to supply an answer.

The [paired bootstrap](change.tsv) averages both sides and both wordings of a case first. Within each task it draws eight cases with replacement, always matching the same case before and after training. These are descriptive sensitivity ranges for eight constructed cases per task at a single training seed. They do not cover model initialization, student populations or all possible wordings. Every result has a raw output file inside [runs](runs). Quoted TSV cells can contain line breaks. Use a TSV reader.

## Reproduce

Python 3.12.16, CPU torch 2.8.0, transformers 4.56.2 and the [pinned manifest](models.json) were used. The three base model pins match the [history comparison](https://github.com/fuego-ironworks/gym/blob/d43ee0c83726db3b2a0bbb643b220ee80552c334/cases/history-of-education/geiger/general/models.json). The loader verifies every asset. For offline runs pass the exact isolated model directory via `--weights`. Otherwise it requests the pinned files. Keep model weights outside Git. Use a new output directory for each run.

```text
python3 -B -m unittest discover -s tests -p 'test_wealth*.py'
python3 -B llm/models/wealth_bootstrap.py --draws 5000 --seed 42
python3 -B llm/models/run_wealth.py --model pythia-14m --arm base --out /tmp/bayes-before
python3 -B llm/models/run_wealth.py --model pythia-14m --arm varied --out /tmp/bayes-after
python3 -B llm/models/run_wealth.py --model smol --threads 2 --arm base --out /tmp/bayes-smol
python3 -B llm/models/run_wealth.py --model distil --threads 2 --arm base --out /tmp/bayes-distil
python3 -B llm/models/wealth_report.py
```

The last command checks and summarizes the committed runs, independently of the new outputs under /tmp. To summarize a replication use a separate checkout with the replication directories in place of the original runs. The fitting arm updates all parameters with AdamW at 0.0003, zero weight decay, gradient clipping at 1 and dropout disabled. Each update contains 8 intact pairs. Each row contributes the summed loss on answer and stop tokens only. Four passes give 112 updates at seed 29. To retain the fitted weights use `--save` with a fresh path outside the repository. Additional options for fixed wording, swapping answers and direct preference optimization are available as controls. No comparative result for those options is claimed.
