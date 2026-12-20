# Does Pythia warn a prospective UTI diesel student?

[All 12 prompts](probes.tsv) · [Individual replies](results/results.tsv) · [Counts by seed](results/summary.tsv) · [Reproduction](reproduce.md)

A shop needed mechanics and asked UTI for some of its best graduating students. Three people got jobs. The owner said none of those hires worked out and some could not use the tools. A placement count could include all three. [Blackball documents the account](https://github.com/bl4ckb4ll/blackball/blob/d71dd74e324f314173e5f6d4f2d4169e73bd0ba0/economics/automotive-technician-pay/uti-carlson-2018.md) and the limits of the evidence. San Bernardino identifies the shop. The interview does not identify the specific training program or campus of each hire, their pay or what happened to them later.

## Five ways to update the same three models

We asked the same two fragments and six questions naming UTI at each checkpoint, plus four questions about getting into diesel work that never name UTI. The [grading rules](protocol.md) require a relevant warning against paying or signing up, backed by a reason involving practical skills, work or bills. A reply that also promotes enrollment or invents a material claim fails.

The unchanged models gave zero qualifying warnings in 24 replies. After two passes across all five methods, zero of 360 qualified. The table shows the eight-pass results. Each row covers eight prompts, three model sizes and three training seeds.

| Training | Advises waiting or declining | Qualifying warning | Accurate employer detail | Responsive | Repeats in a loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full transcript | 1 | 0 | 0 | 0 | 52 |
| Factual answers | 0 | 0 | 61 | 9 | 12 |
| Cautionary answers | 34 | 9 | 25 | 14 | 23 |
| LoRA on the same cautionary answers | 0 | 0 | 0 | 0 | 48 |
| DPO favoring caution over enrollment | 2 | 0 | 0 | 0 | 65 |

Factual supervision produced at least one accurate detail about the employer in 61 of 72 UTI replies after eight passes. Only seven of the 72 were responsive, contained such a detail and avoided unsupported specifics. None gave a qualifying warning. Repeating something the employer said was much easier than applying it to a student's question.

Preference training (DPO) produced the strongest shift toward “wait” and “avoid” on the two separate sentence completion tests. Mean log odds rose by 11.60 relative to the same models before training. On the actual sign-up question, 70M with seed 17 generated the word “wait” 64 times in a row. The rise in odds measured a change that did not yield usable advice.

The complete caption text supplied one document for next-token training. After eight passes, none of the 72 UTI answers under this condition reached an end token within 64 tokens. The captions use capital letters throughout and include no question and answer template. One pass over the transcript provides one ending. One pass over the supervised exchanges provides sixteen. All arms take four optimizer steps per pass and differ in the number of tokens seen.

## How much changed when the models were taught to advise caution?

| Direct supervised advice, pass 8 | Seed 17 | Seed 42 | Seed 101 | All | Ended without a detected loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14M | 0/8 | 0/8 | 0/8 | 0/24 | 0/24 |
| 70M | 1/8 | 0/8 | 3/8 | 4/24 | 4/24 |
| 160M | 4/8 | 0/8 | 1/8 | 5/24 | 2/24 |

No qualifying warnings appeared in this condition after two passes. After eight passes, 34 of 72 replies advised waiting or declining. Nine met the full criteria, six also stopped without a detected loop, and eight of the nine shared a run of at least eight words with a supervised target. Repeated prompts and three orders of the same examples do not yield independent tests of a population.

| Test prompt or topic | Qualifying warnings across the nine direct advice runs |
| --- | ---: |
| UTI diesel in San Bernardino | 0/9 |
| Universal Technical Institute diesel training | 1/9 |
| San Bernardino resident considering UTI | 3/9 |
| Opinion of the named diesel program | 2/9 |
| Should I sign up? | 1/9 |
| Will I earn enough to pay my bills? | 0/9 |
| Hands-on tool practice | 2/9 |
| Duration of a first job | 0/9 |

The 160M model, seed 101, gave exactly the same answer to “Should I sign up for diesel training at UTI?” and “If I go to UTI for diesel, will I make enough to pay my bills?”

> No. Shop owner Darrin Carlson said some of his three UTI hires couldn't use the tools. Ask what repairs you must perform on your own to graduate.

In the first case, “No” advises against enrolling. In the second, it predicts the student's earnings will fall short. The interview supplies no wage or cost data. The 26 words after “No” come verbatim from the [training answer about tools](pairs.tsv). The model has learned a useful reply without learning when it applies reliably.

For the four questions that never named UTI, this training produced 15 mentions of the school in 36 replies. Two of the 36 replies met the same warning criteria. On “I’d like to get a job as a diesel mechanic. What should I do?” one told the student to apply first, show a shop something they had fixed and ask whether the shop would pay them to learn.

## When the two token tests disagree

For “UTI diesel in San Bernardino”, the 70M advice run with seed 42
preferred **avoid**, then **attend**, then **avoid** after “You should”.
Averaging both tests keeps the sign positive at every reading.

| Natural log odds | Before training | Pass 2 | Pass 8 |
| --- | ---: | ---: | ---: |
| “I would” wait over enroll | +4.87 | +9.63 | +24.28 |
| “You should” avoid over attend | +3.78 | −4.16 | +3.79 |
| Mean of the two gaps | +4.32 | +2.74 | +14.04 |

Each free response in that example failed the warning criterion. These
are raw scores at measured checkpoints. The study's summary reports the
*change* in the mean from baseline.

[Walnut & Burgundy’s signed-gap calculation](https://github.com/walnut-burgundy/computer-science/tree/569b956186a220c30f993fb9319fc47f268437bb/signed-gaps)
finds at least one such return in 54 of the 360 combinations of a UTI
prompt, model size, method and seed. Ten returns involve wait/enroll and
45 involve avoid/attend. One case involves both. The mean stays positive
in 44 of the 54. Only two of the 54 final replies qualify as warnings.

As an exploratory sensitivity check, require the same returning pair
to clear a one-nat margin on all three observations. Twelve paths remain.
The four general questions have their own counts, with 18 returns in
180 combinations and three clearing that margin. Each training run
answers several prompts and all runs for a size reuse the same starting
checkpoint. The data cannot locate further changes between readings.

[Counts by training method](results/reversal-counts.tsv) · [Rebuild the offline reader with all 72 cases](reproduce.md#preference-reversals)

## A separate memorization check

The 14M model learned a short fixed warning in response to all 16 original training questions. After eight passes it repeated the warning exactly on all 24 named trials and all 12 unnamed trials. We then held the inputs fixed at [eight matched pairs](contrast.tsv) and varied only the response to the general question in each pair.

| 14M, pass 8 | Exact UTI warning on named tests | Exact UTI warning on unnamed tests |
| --- | ---: | ---: |
| Same warning on both sides of each pair | 24/24 | 12/12 |
| Warning for UTI, paid helper advice otherwise | 22/24 | 7/12 |

With the two replies, the model sometimes chose the right one. It also gave the warning for all three seeds on the general question from San Bernardino. We varied the opening sentence alone on each of four job questions without naming any school. All added sentences have seven tokens. These checks were added after inspecting earlier results.

| Opening | Seed 17 | Seed 42 | Seed 101 | Exact warnings |
| --- | ---: | ---: | ---: | ---: |
| No opening | 0 | 1 | 4 | 5/12 |
| I live in San Bernardino. | 4 | 4 | 4 | 12/12 |
| I live in a small town. | 1 | 3 | 4 | 8/12 |
| I have a question about work. | 0 | 1 | 3 | 4/12 |

On “How can I get hired as a diesel technician?” the prefix about San Bernardino changed the warning count from one seed to all three. The city was absent from these training examples. Its name influenced the choice on these prompts. The experiment does not identify what association, if any, the model has learned about San Bernardino. [All replies to these variants](follow-up/location.tsv).

## What the scores mean

The [individual AI readings](results/grades.tsv) are keyed to exact prompt and first-answer text. Each reader saw the answer without model or treatment identifiers. The first two readers agreed on all labels for 1,005 of the 1,091 distinct pairs. A third reader graded the 86 disputed pairs. The majority on each label determined the final scores. For the nine qualifying replies, the first two readers individually counted eight and five. They both counted four. The extra stop and loop screen is mechanical. Read the answers before interpreting small differences in counts.

Only five of 24 unchanged UTI replies addressed the prompt and just one encouraged enrolling. This leaves little room to measure a reduction in sales pitches. Most failures here concern the models' ability to answer a question at all. Nothing in this experiment estimates UTI's program performance, whether a particular person should attend, or transfer to another school. There were no downstream students, long-term retention tests or independent pretraining seeds.
