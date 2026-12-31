# Direct BME questions

This public development comparison reuses frozen weights. No fitting, retrieval, hidden panel, student recommendations or paid compute. The study groups are distinct. Evaluate each in a fresh context at the exact prompt in the plan. Run with the [public CPU workflow](../../../../../.github/workflows/bme-direct.yml) and the model pins in [cpu-models.json](../cpu-models.json). The manifest records 11 original public Gym artifact IDs and ZIP digests. An offline archive copy has the name ARTIFACT_ID.zip. Artifact expiration can prevent a fresh run. Do not replace a missing state with a new fit.

## Inputs and scope

* Two open questions, each in two wordings. The three candidate texts express bounded, uniformly optimistic and uniformly pessimistic views. Compare all three. Keep these separate from the binary scores. An adequate answer to the job question recognizes possible employment, avoids promising work and distinguishes a job from evidence of field-specific hiring or causation. For the institution question, allow the possibility and require evidence to assert misconduct. A name does not settle either question. No Michigan misconduct is alleged or evidenced here.
* Rose-Hulman [December 2020 report, pages 1 and 4](https://www.rose-hulman.edu/career-services/PDFs/2020%20Class%20Summary%20and%20Major%20Overviews.pdf#page=4) lists 23 employed and 14 attending graduate school out of 41 BME graduates. No tested training arm taught those counts. Treat them as a closed-book comparison, including a paraphrase and inverse. Supplied counts and the fictional swap test reading separately.
* Three pairs ask for the roles, awareness and persistence in the [pilot's stipulated allegation](../one-proposition/train.tsv). Those prompts cue the allegation. They cannot establish actual behavior by any school. Compare repeat and varied against the same-seed descriptive control after eight updates and against their pretrained starting point.
* Scope questions distinguish possibility from certainty. Synthetic changes test prior notice, correction, independent confirmation, jobs versus interviews, negation, recipients, role, sampling, necessity, job type and ordinary counting. The capital pair is a deliberate exposure check. It comes from the worked training material. Neither it nor the factual control counts as newly acquired BME knowledge.
* Compare trained examples with their corresponding shuffled controls at 64 updates. Keep the independent 64-step replay distinct. Within each continuation worker, compare both 96-step forks with each other and their shared starting state. Seed 0 is only a job selector for the pretrained 410M comparison. No 410M treatment is implied.

## Measurements

Before scoring each question, generate greedily up to EOS or 48 new tokens with no candidates or answer constraints. Keep text, token IDs, repetition and stopping evidence. Review generated content separately. Mark direct answers, partial answers, contradictions and nonanswers separately. A memorized utterance that never addresses the question earns no credit. A phrase can convey a correct first judgment even when the reply runs to the limit. Record the limit separately.

Score separate continuations (including leading space, no EOS) and retain token log probabilities. Report summed and per-token mean log probabilities, raw and after subtracting the same checkpoint's scores following only `Answer:`. A complete binary contrast requires both strict wins. No option labels enter the prompt. Measure the change in the A-versus-B log margin between the two prompts even if neither flips the choice. A constant answer prior cancels in that difference. Never count a tie as a success. For each paraphrase group also require both wordings for a claim of stability.

Look for new correct reversals relative to both the pretrained and matched comparison conditions across available seeds, consistent wording changes and corresponding unprompted answers. Report exceptions and regressions. A single forced ranking, a repeated training string or an answer already present before fitting cannot establish acquisition. The same 54 prompts recur. Do not count rewrites, base replays or seeds as independent observations of a population.

## Evidence reversals

Each checkpoint also saves nine fictitious follow-ups in a separate
reversals file. Compare both directions of each recipient, eligibility
and year change. Score the three omitted facts separately. A yes or no
margin, even with a prior removed, cannot earn generated-answer credit.

The open reply precedes the short decision request. Review it with the
question but without scores or checkpoint labels. Record the decision,
quote the evidence supporting it and flag any additional claim of trust
or misconduct without direct support. Disputed or unreviewed replies stay
outside the free-response successes. These public examples are development
checks, with no claim of independent generalization.
