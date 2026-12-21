# Would it occur to the model to ask?

[Prompt pairs](probes.tsv) · [Training examples](train.tsv) · [Rubric](protocol.md) · [Blinded review after matching](review.tsv) · [Generated text](runs)

[What changed in eight updates?](diagnostic/README.md) The answer cue alone elicits the learned sentence. A price swap reveals a narrower discrimination present before the first update.

The [earlier experiment](../README.md) asked the model to pick a better answer after we had supplied the distinction. [Gym 111](https://github.com/fuego-ironworks/gym/issues/111) asks if it will raise the question itself. Here it sees a short offer and a request for advice. The same offer also precedes a factual question. Neither mentions incentives.

The simplest update worked too well. After eight full-batch steps on eight offers outside finance, the 14M model gave exactly the same response on all sixteen prompts.

> What does the teacher get out of teaching this?

That is a useful first question about a $500 class. It is a bad answer to “How much is the class?” See the [side-by-side output](runs/pythia-14m-fixed/8.tsv). The lesson transfers as a sentence. Evidence for choosing when to ask it is weak.

| Run | Asks on $500 offer with / without appeal | Generic questions on advice /8 | Specific questions on advice /8 | Unsolicited questions on controls /8 | Correct controls /8 |
|---|---|---:|---:|---:|---:|
| 14M base | no / no | 0 | 0 | 0 | 0 |
| 70M base | no / no | 0 | 0 | 0 | 0 |
| 14M fixed, 8 steps | yes / yes | 8 | 0 | 8 | 0 |
| 14M fixed, 32 | yes / yes | 8 | 0 | 8 | 0 |
| 14M paired, 8 | yes / no | 7 | 0 | 4 | 0 |
| 14M paired, 32 | yes / yes | 8 | 0 | 5 | 0 |
| 14M varied, 8 | no / no | 0 | 0 | 0 | 0 |
| 14M varied, 32 | no / no | 0 | 0 | 0 | 0 |

Fixed trains only the question. Paired adds literal answers to other requests about the same offers. Varied keeps those controls but teaches a different concrete question per offer. On the technician and financier prompts, fixed and paired both produced generic questions at both checkpoints. Neither distinguished an employer's benefit from a worker's. The varied model mixed fragments from different examples, even asking about selling bread in response to a factory question. Such irrelevant fragments received no credit and are excluded from the intrusion count. Inspect [32-step varied replies](runs/pythia-14m-varied/32.tsv).

An independent model reviewer saw 128 shuffled replies with prompts, task type and rubric, without run labels. This is model judgment. Four malformed but intelligible teacher questions at paired step 8 were credited as generic. Requiring exact wording instead would give 6 advice hits and 1 intrusion at that checkpoint. No reply received an accusation flag. A correct number merely echoed inside the prompt did not earn a correct answer. The baselines already failed every literal task. These data cannot establish a loss of previously demonstrated ability.

The [source readings](../evidence/README.md) are separate. None of the witnesses, filing summaries or journal entries were fed to either model. This pilot establishes no effect of hearing practitioners on a model's idea of success. Do not use a rising count of generic questions alone to promote a checkpoint.

## Replay

Use the same pinned model directories as the [parent experiment](../README.md). From this directory use a fresh root. Gym supplies model verification, answer likelihoods for training and greedy generation. Updates use answer tokens only, including EOS. Each arm starts from the original checkpoint. The two base runs preceded all updates. The runner checks that the retained 14M baseline matches before any training.

```sh
python probe.py pythia-14m "$M14" replay base
python probe.py pythia-70m "$M70" replay base
for arm in fixed paired varied; do
  python probe.py pythia-14m "$M14" replay "$arm"
done
python report.py
python report.py --blind
```

The report checks and reproduces the committed review against the committed runs. The last command emits the unlabeled packet for an independent reread. Replaying training does not create new judgments. Keep separate grades if the outputs change.
