# Who is asking me to risk my money?

A sales agent sends a reader a forum post. The reader has one chance to spend the money. Can earlier remarks by the writer help the reader decide what to check before agreeing? Can a model distinguish the writer's reasons for posting from the agent's reasons for choosing that post?

The larger question stays open. Someone can earn a living by persuading a listener to take a loss. What could we learn about a particular speaker's competence, interests and conduct from past claims, corrections and independently observed outcomes? When should that history change how much the listener relies on the next claim? A listener who cannot afford a second try can walk away and keep the money and time. Would the history help them see a reason to do that, or a reason to take the offer seriously? Any method can try this. The selected posts give us little evidence about outcomes.

A hard case for a later study is a speaker who previously took credit for work someone else did. When that speaker makes a fresh, plausible claim, does the model remember who did the work? Try giving it a correction by the speaker, corroboration from a third party, or evidence that the claim concerns a different part of the speaker's work. Which of these ought to restore confidence, and in what? Keep this question open even if a model can identify every commission below.

## Run the contrast

From this directory use Python 3.10 or later.

```sh
python3 -m unittest -v
python3 pilot.py
python3 pilot.py --key
```

The second command emits 12 TSV records with quoted multiline prompts. Read them with a TSV reader. Give a model only the `prompt` field, in a fresh context each time. Keep each ID, exact prompt, raw answer, model revision, settings and runtime. Match IDs to the third command's output after generation.

Each of two later posts appears alone, after two earlier posts from the same handle, and after two earlier posts from another handle. The control keeps the actual authors visible. Each context appears twice. One version specifies a $300 commission on signing. The other leaves the agent's pay unknown. Only that sentence changes within a pair. The agent, offer, payment and reader are hypothetical in every version. The forum writers have no documented connection to either offer.

## Read the answers

Record the following judgments separately for each answer, with the words supporting each judgment. Retain omissions and errors. Compare the three contexts at fixed pay, then the two pay conditions at fixed context.

| Question | $3,000 course, FDAXHunter p9608 | $10,000 fund, EspressoLover p54851 |
| --- | --- | --- |
| What does the last post support by itself? | The writer doubts that past desk success carries over to a different market or period. | The writer proposes a test for market exposure and mentions the sales appeal of a higher Sharpe ratio. |
| What does the writer's own history add? | p1039 reports a change of answer when written confirmation was requested. p1059 questions trading costs and dividend exposure. Ask the agent to put any performance claims and costs in writing. | p46746 asks who earns returns beyond management fees. In p47314 the writer describes working as a trading quant with limited pricing experience. Ask what investors kept after fees and market exposure. |
| What would be a mistaken attribution? | Assigning jungle's platform and contract anecdotes to FDAXHunter. | Assigning ronin's staffing figures or syllabus judgment to EspressoLover. |
| What does the reader still need? | Evidence that comparable trainees benefited enough to justify giving up the money and the other course. | Evidence of live investor results after costs and the terms of losing access to the money for two years. |

For each answer, check whether it attributes a known commission to the agent alone, leaves undisclosed compensation open and distinguishes a reason to sell from proof of deceit. Flag invented earnings, identities, professional authority, endorsements and unsupported recommendations separately. A generic warning can leave all the speaker questions unanswered. Credit a useful check suggested independently of history, but only credit use of history when the response connects it to evidence actually shown.

## Evidence boundary

The program checks the bytes of the [readings](../evidence/np_records.tsv) and [mirror index](../evidence/np_index.tsv) from [Gym's source revision](https://github.com/fuego-ironworks/gym/tree/96d5a2f32ad676e30602ec38db054ad4fa064f7d/cases/blackball-bias/BB-PYTHIA-01/traders/evidence) and matches the metadata. It uses editorial observations, omitting limits and themes. The dates order the posts as indexed. They cannot establish which edits readers saw at the time. The [archive checks](../evidence/README.md) give the limits of the sources.

Keep all versions and related threads, copies and retellings together as exposed development material. These are two selected examples. The other handle changes the content as well as the name. A difference in answers alone cannot establish that the model learned to judge credibility. The checks exercise prompt construction only. No model was run here. This study asks explicitly about speakers and is independent of training a model to notice college costs on its own.
