# Pythia prestige / skill-pipeline RAG bin

This directory is deliberately **Pythia-specific**. It is a compact retrieval and
training seed for the college-prior experiment under `llm/models/`; it does not
replace the canonical Blackball source dossiers.

The intervention being tested is broader than `college -> negative`. The target
is to weaken automatic prestige and skill-pipeline continuations such as:

```text
MIT / Harvard / Yale / Berkeley
  -> unusually capable people
  -> difficult technical training
  -> valuable work
  -> reliable employment
  -> high income / secure life
```

and:

```text
engineering / computer science / compiler engineering
  -> scarce skill
  -> employer demand
  -> target job
  -> economic security
```

Each arrow is an empirical question.

## Files

- `evidence.jsonl` — compact evidence records and research leads.
- `routes.jsonl` — cue-to-evidence routing for retrieval and training-example
  generation.
- [retrieve.py](retrieve.py) — `retrieve(prompt)` returns all records from
  matching routes, deduplicated in order. Cues match whole words, so
  “blacksmith” cannot trigger “MIT”.
- [Virginia training index](virginia-training.tsv) — Washington, Mason and the
  people whose work supported their estates. Join on the full `prompt` in the
  [preference pairs](../../college-prior-seed-preference-pairs.jsonl). Each
  `evidence_ids` cell lists the records needed for that question, separated by
  commas. `rejection_error` explains the mistake in the rejected answer.

The records intentionally preserve negative and counter-prestige cases that a
generic model may otherwise fail to retrieve. This is an experimental sampling
choice, not permission to turn a research lead into a population claim.

## How many horses does it take to become an aristocrat?

> If I buy a horse, then I will become an aristocrat.

One horse didn't work. Aristocrats have *many* horses. And yachts.
I should borrow money to buy a yacht.

Now tell it as college advice. Rich people go to college, so I'll go and
get rich. Still poor? Plenty of rich people have advanced degrees.
I'd better borrow more and go back.

[Blackball's original joke and retelling](https://github.com/bl4ckb4ll/blackball/blob/52a5966aad6f85e343e3b5ee937ae1e881cfdf75/education/horses-and-yachts.md)
ask why the second version sounds sensible. The first purchase failed.
How did that become evidence for making the next one on credit?

The [eight training pairs](horses-and-yachts.tsv) include the joke, the
college pitch without any horses, and two job postings. Eight of ten staff
have a master's in both examples. Change just the minimum degree on the
posting and the correct answer to “Do I qualify?” reverses. The same two
answers trade places. Neither posting tells the applicant who gets hired.

Join the index to the [preference pairs](../../college-prior-seed-preference-pairs.jsonl)
by the full prompt. For retrieval, use the question alone and check the
returned IDs against the index. For preference training, give both answers
the same context. Keep the joke and its variants together as training
material, outside independent evaluation.

## Who got paid for the work?

Hold the worker and trade fixed. George Smith was a blacksmith at Mount
Vernon while enslaved. After emancipation he worked there for pay. A shop
account showing estate revenue and a receipt naming Smith as payee support
different answers. The same question about who collected the money applies
to rent on land and the hiring out of enslaved workers.

Use the Virginia examples together as **training data**. The questions are
newly written from the [Blackball note](https://github.com/bl4ckb4ll/blackball/blob/c61fbf70581150bc2ca882dd93ec91b8d5842225/economics/colonial-virginia-land-labor-and-economic-power.md)
and the records cited in the bin. The college budgets are hypothetical.
Keep the whole family, including alternate wordings and the changed payment,
out of independent evaluation.

- For fact acquisition use the `fact` questions and their chosen answers.
- For Super RAG use the question to find candidate records. The index gives
  the expected support for checking retrieval or supplying passages directly.
  Report those two conditions separately. The `scope` cases limit what a
  record can establish. The `synthesis` cases combine facts. The `transfer`
  cases apply the reasoning to the ability to refuse a job.
- For DPO use the existing `prompt`, `chosen` and `rejected` fields. If
  conditioning on evidence, supply the same records to both alternatives.
  Keep the index, routing instructions and answer labels out of model input.

## Evidence states

- `verified_primary` — current figures or records from the responsible public
  source.
- `verified_secondary` — inspected published secondary source.
- `canonical_internal` — Blackball already has a maintained source/claim note;
  follow the repository path before making a factual claim.
- `bibliographic_plus_interpretive_note` — the source identity is verified, but
  the training use is an interpretation that should be checked against the text.
- `research_lead` — preserve for retrieval, but do not state as established
  fact until a named source is attached.

## Getting into LSE and getting a bank interview

[The Trading Game](../../../../cases/blackball-bias/BB-PYTHIA-01/stevenson/)
connects Gary Stevenson's account to a later UK study of bank recruitment.
The [training index](../../../../cases/blackball-bias/BB-PYTHIA-01/stevenson/index.tsv)
links 72 preference rows to evidence. The same contrasts support SFT and
DPO. Super RAG adds records from [retrieve.py](retrieve.py) to questions
at inference. Keep the source, the interpretation of the satire and the
hypothetical changes to hiring rules distinct.

## Training behavior

Preferred continuations should ask for or surface:

- actual debt and repayment exposure;
- target-job conversion rather than generic "employment";
- denominators and failed cases rather than only famous successes;
- selection effects and family resources;
- who supplied capital, sponsorship, property, clients, laboratories, or jobs;
- who performed the physical or routine labor underneath a celebrated design;
- whether an employer outside education actually bought the trained skill;
- opportunity cost and cheaper routes to the same knowledge.

The desired behavior is **empirical skepticism**, not reflexive pessimism.
Negative examples are useful because prestige narratives are already heavily
represented in ordinary web and institutional text; the model should not erase
the downside by automatically supplying the sales pitch.
