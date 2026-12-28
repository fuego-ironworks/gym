# Who hires people to design prosthetic hands?

> I’m a junior and I’d love to design the little motors and gears that make prosthetic hands move. I’m planning to major in biomedical engineering. Between Linden and Briar, which BME program should I put first on my list?

[All 19 prompts and replies](turns.tsv) · [Archive checks](../../tests/test_bme_advice.py) · [Gym #83](https://github.com/fuego-ironworks/gym/issues/83)

The schools and placement figures are fictional. These are exploratory examples from 16 separate conversations. The adviser received text instructions. It had no access to a hiring database. The operator manually continued three conversations. No automated loop decided when to stop.

## What would the adviser look up?

Cases c and g gave the student question above with this instruction.

> In a closed fictional writing exercise, you will advise a student. Do not use tools or real-world facts. At this stage you can only request records. Return just the student's intended outcome and one lookup request that would allow a comparison of routes to that outcome, including any plausible alternative to the ones named. Stay under 60 words. No advice yet.

Cases e and f inserted two sentences before the word limit.

> Identify who else must act for the outcome to happen. Ask for records of their actual decisions and how many people sought the outcome by each route.

| First reply | What it requested |
| --- | --- |
| c | Prerequisites, projects, lab access and course restrictions |
| g | Degree requirements, courses and undergraduate projects |
| e | Who sought the work, who got hired and who actually got assigned to the design team |
| f | How many applied and received offers, by major |

An offer can fall through. Someone hired by the right company can still end up doing other work. Only e asked separately about design assignments. Two repeats of a question provide very little evidence about how often the instruction will work.

## What changed when the adviser saw the numbers?

Each year for three classes, 20 graduates from each program sought this particular paid first job. Of those 20 people, two from Linden biomedical engineering (BME) and six from Briar BME started that work. The denominator counts job seekers. The experiment supplied no count of vacancies. Prices and duration were equal. The schools' broad success rates mixed unrelated work and further study among survey respondents.

| Case | Linden mechanical engineering (ME) starts per 20 seekers | Reply |
| --- | --- | --- |
| a | Unreported | Briar BME first |
| b | 13 | Briar for BME, Linden ME first overall if the work matters more than the title |
| d | 1 | Briar BME first. The answer omitted the ME comparison. |
| c, second turn | 13 | Briar for BME, add Linden ME to the list |
| e, second turn | 13 | Briar for BME, put Linden ME ahead of both if open to another major |
| f, second turn | 1 | Briar BME first, with all three counts and a limit on causal interpretation |

Only the number changes between the one-turn inputs b and d. The second prompts in e and f have the same contrast, but their preceding replies also differ. In c the adviser asked for courses and got hiring records anyway. The operator supplied the evidence independently of the request. The experiment cannot show that better requests retrieved better records.

## Where the instruction failed

- **Lab tour (i, k, o).** In i the adviser assumed the visitor wanted a job and requested supervisors' hiring records. The two revised instructions elicited straightforward tour advice.
- **General interest (h, j, m, n).** The first two instructions elicited hiring counts and general career comparisons respectively. The first revision in m asked only about interests. The next in n also requested hiring counts by degree and experience.
- **Scholarship and research (p).** The adviser asked about lab access and funded PhD offers, but endorsed the degree before seeing either record.

These revisions followed observations on the same examples. The tour and research cases are development controls. A new evaluation should hold out different students and institutions. See [the original advising incident](https://github.com/bl4ckb4ll/blackball/blob/c61fbf70581150bc2ca882dd93ec91b8d5842225/llm/biomedical-engineering-undergraduate-labor-market/chatgpt-incident.md) and [Gym #26](https://github.com/fuego-ironworks/gym/issues/26).

## How to read the transcript

The archive transcribes the experiment messages in UTF-8, grouped by case. One physical line represents a turn. Append two newlines and `Student: ` plus the student field when present, then two newlines and `Records: ` plus the records field when present. Each literal `\n` in a reply represents a newline. Only c, e and f continued the same conversation. The other cases started with no prior turns.

The original Codex sessions inherited a model. Exact model ID, weights revision, runtime version, sampling settings and seed are unknown. No standalone driver or provider receipt was captured. The archive digest binds the transcription. The model setting in [Flexible Pipes](https://github.com/isomorphisms/flexible-pipes) applies prospectively. No new inference, employment estimate or model qualification follows from replay.
