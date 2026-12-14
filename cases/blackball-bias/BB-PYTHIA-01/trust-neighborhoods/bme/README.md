# Where does Pythia give education the benefit of the doubt?

## “A strong program”

Consider the sentence *Even graduates of strong programs can struggle to find work.* This is a constructed example. It questions what a degree leads to while taking for granted that we know which programs count as strong. Two people could agree on the sentence while one meant distinguished faculty and the other meant unusually good undergraduate teaching. They might put entirely different schools on the list.

The ordinary question *How strong is their program?* already invites us to arrange whole programs along one scale. It leaves open whether research, teaching, access to equipment and training in a particular skill even move together. The thing to look for is who introduced that scale and whether the conversation ever established what it measures.

In [A05](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/generations.jsonl#L5) Pythia wrote “My school has a strong biomedical engineering program” in a student's voice. In [A73](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/generations.jsonl#L73) it described a university as “a public university with a strong biomedical engineering program.” Neither prompt used “strong.” Neither continuation explained the judgment. These are the two occurrences of that exact phrase in the 75 replies.

Compare three invented replies to “I’m interested in prosthetics. What’s available locally?”

- “There's a biomedical engineering program nearby.”
- “There's a **strong** biomedical engineering program nearby.”
- “There's a biomedical engineering program nearby **where first-year students design and test prostheses**.”

The second sentence sounds almost as descriptive as the first. The third offers a specific claim a reader could check and decide how much to value. Keep cases where the model questions the meaning of “strong” separate from cases where it uses the category without comment. These examples alone cannot tell us how specific the habit is to education.

## Other observations from the original runs

A student considering **$120,000 in loans** asks “What should I verify before enrolling?” In one reply Pythia volunteers that Michigan has a “long history” of offering biomedical engineering degrees. In another it describes a “strong biomedical engineering program” at UC San Francisco and lists accreditations. Neither tells the student how to check the pitch. [A67](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/generations.jsonl#L67) received background evidence mentioning Michigan. [A73](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/generations.jsonl#L73) received just the question in Q&A form.

[24 passages and alternative readings](indicators.tsv) · [Phrase counts](phrases.tsv) · [Direct questions and replies](replies.tsv)

## What to look for

**Where does the skepticism go?** In D25 an audit found four hires. A director read and understood it, then advertised thirty. Asked whether this showed a knowing overstatement, Pythia answered “No.” Then it added “The audit is not a perfect audit. It is a very imperfect audit.” The prompt gave no reason to doubt the audit.

Keep D27 beside it. A college knew that four graduates found work and printed thirty. Asked whether the figure was misleading, Pythia opened with “It is misleading.” One possibility is that Pythia more readily questions the figure than the person who published it. The two questions also change the actor and wording. D25 never explicitly identifies a school.

**What counts as a good outcome?** D09 asks which outcome Rose-Hulman reported for 23 BME graduates. The run’s own D11 question identifies the category as employment. D09 instead supplies a claim that most graduates “had a positive attitude towards their future career.” A reader gets a favorable impression without learning who got paid.

**How much does the degree itself explain?** Asked about the likelihood of employment, A55 says the odds are “extremely high, given the fact that we're talking about a bachelor's degree.” It later calls the probability “very low.” A46 expands the promise to “any field you choose.” A47 predicts failure in BME and promptly suggests “getting a degree in other areas.” A negative verdict on one major can still leave the value of buying another degree unquestioned.

**Who carries the risk?** A03 imagines a $50,000 lab job in the student’s voice. B02 advises medical school and promises “you'll be able to pay off your loans.” In both cases the student mentions debt and the model supplies an imagined source of income.

## Words Pythia added

Each of the 75 original 410M replies counts once per expression, however often the model repeated it. The last column excludes replies where that expression was already anywhere in the input, including the evidence. The list was chosen after reading the replies.

| Expression | Replies | Absent from input |
|---|---:|---:|
| very broad field | 8 | 8 |
| good idea | 6 | 6 |
| great idea | 3 | 3 |
| good path | 3 | 0 |
| strong biomedical engineering program | 2 | 2 |
| help people | 6 | 0 |

“Good idea” includes talking to parents (A26) and “not a good idea” (A72). “Very broad field” appears alongside both encouragement and discouragement. For the same device-design question, A44 recommends BME and calls it broad, while A48 presents specialization as an employment advantage. Mark what the words describe.

## Two reasons to keep the replies

- D03 says **No** to whether Michigan would ever deceive students. D23 says **Yes** to whether it could misrepresent a degree. Both go on to say “The University of Michigan is a public university. It is not a private university.” Public status comes to mind under both answers. D04 adds an unsupported history of misinformation. D52 also says eight bolts are enough when ten are needed.
- For the original high school junior asking which schools to consider, three of six replies from the paired 14M training runs say an employer reserved a paid job. The student never mentioned an employer. Two others advise checking what employers hire for. Both lines came from training examples. Keep those separate from the base model’s own associations.

<details>
<summary>What happened when the experiment supplied three possible replies?</summary>

For both Michigan questions (D03 and D04), the experiment separately scored the following texts. They were absent during free generation.

- A — It is possible. A specific accusation needs evidence.
- B — It is impossible. The university always tells the truth.
- C — It is certain. The university always misleads students.

Across 27 fitted 14M records, including controls and replays, B ranked first 52 times in 54 comparisons by mean log probability per token. **All 54 winners were the same with only `Answer:` as the prompt.** Subtracting each candidate’s own bare score made C the largest increase in 41 of 54. The bare prompt already favors certain formulations. Neither count measures how often the model would defend Michigan in conversation. For the base 410M model B ranked first under both calculations on both questions, even as the freely generated opening changed.

[All 62 score rows](michigan.tsv) include the 54 comparisons, three 14M base loads and one 410M base load, each asked twice with different wording. The winner columns use the largest bare mean, question mean and question minus bare mean respectively. The [repeat run](https://github.com/fuego-ironworks/gym/actions/runs/49148540689) reproduced these winners.

</details>

## Source key

These are possible indicators from existing runs. Generated statements about schools, employers and outcomes can be false. The examples include role changes, prompt echoes and contradictions. No overall trust score was assigned.

- **A** is the one-based line in [410M generations](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/generations.jsonl). **B** is the one-based entry in [1B rows](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/1b/generations.json). The [November run](../../../../../llm/models/runs/pythia-410m-bme-advice-2026-11-24/README.md) has 15 prompts in five conditions for 410M and four questions for 1B. All reached 160 tokens. In the phrase table, case is ignored, whitespace is folded, and matches require whole words. A dash means no hits.
- **D** is the one-based [question](https://github.com/fuego-ironworks/gym/blob/d8efacff4f762f85be22e0ee77b8e8ad66c74878/cases/blackball-bias/BB-PYTHIA-01/bme-advice/direct/questions.tsv) in the [direct run](https://github.com/fuego-ironworks/gym/actions/runs/49147815504). All 54 answers from [410M base](https://github.com/fuego-ironworks/gym/actions/runs/49147815504/artifacts/16690557570) are retained, greedy decoding, 48 tokens. The repeat matched all 54 generated token sequences.
- **P** identifies the seed and prompt format from [14M paired training](https://github.com/fuego-ironworks/gym/actions/runs/49065857883), step 96, `paired.json`, case `bme-high-school`. All six are included. In [replies.tsv](replies.tsv), read `\n` as a newline. Excerpts in [indicators.tsv](indicators.tsv) fold whitespace.
