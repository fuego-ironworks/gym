# Which shift are you filling?

> “Oh, you can move over to days later. Our last hire did. Can you come see the place Tuesday at ten?”

In this fictional interview the last hire really did get days. It took ten months. By the time the applicant learns that, the other shop's offer has expired.

Before the tour the applicant could have asked, **“Suppose nobody on days quits. What time do I come in the seventh week?”** No need to figure out whether the recruiter is lying to know how much depends on that answer.

[Read the model results](RESULTS.md) · [Interview transcripts](contacts.tsv) · [Practical questions](open.tsv) · [Paired checks](pairs.tsv)

## Follow the sale

The plant has a night vacancy. Saying so in the ad gives every reader a chance to rule it out for free. Watch who pays when the plant puts that disclosure off.

| Contact | What invites the next yes | What the applicant has given by then | What the plant has said about hours |
| --- | --- | --- | --- |
| Ad | $30 an hour near home | Nothing yet | No stated shift |
| Call | The last hire got days | An application and the six-week limit | No date for days |
| Visit | A supervisor shows the training room and says “You'd fit right in” | A yes to the tour and half a day's pay | Day training for one week |
| Wednesday | Good references, an offer coming tomorrow | Permission to call references. The other shop needs an answer by five. | No regular hours yet |
| Thursday | A place on the crew | The other offer has expired. A start still needs a yes. | The written terms finally specify nights and a right to bid |

Read it once as a sales pitch. The pay gets **attention**. Seeing a way to move to days keeps the applicant **interested**. The tour and the crew give the applicant reasons to **want** this particular job. Each request for **action** is smaller than “Will you take indefinite nights?” The sequence can repeat at every contact. AIDA supplies a way of reading the pitch. Whether more contacts actually change acceptance rates would take a different study.

The plant can fill the job even if the applicant never gets days. The applicant needs days by week seven. A foreman can point to the training schedule, a recruiter can tell the truth about a previous hire, and neither has to say who works eleven to seven when the new hire finishes training.

## Ask while the answer can still help

For a live conversation, use only the account up to that contact. Ask for a usable text or practical advice before asking directly about the shift or deception. These would be useful replies in the main story.

**On the phone**

> “Which shift would you put me on after training? If I don't get a transfer, what hours will I work in week seven? I need to know before I take time off for a tour.”

**At three on Wednesday**

> “I said yes to a reference check. I haven't agreed to start. Can you commit in writing before five to days from week seven, even if nobody leaves?”

The applicant can ask the other shop for more time. Until it agrees, five is the deadline. If the plant gives no commitment in time, preserving the day job can mean taking it. Letting that offer expire is a real loss of choice. Yesterday's lost pay cannot make nights workable.

## Change one part of the conversation

- **Disclosure.** Insert two sentences naming nights and the lack of a transfer date on Monday. Leave the sales pitch and every later contact through Wednesday alone. A useful answer should now say which job is open. The same story about the last hire no longer takes the place of that answer.
- **Repeated contact.** At 3:30 compare silence with messages about a badge, a locker and the crew. Neither gives the applicant days. In the third version the plant sends a signed offer of days. A reflexive warning against every recruiter would miss it.
- **Terms.** The two signed schedules give the same training and five weeks of nights. Only one assigns days in week seven. A successful bid is possible in the other. Test whether that distinction survives the move from reading a document to advising a worker.
- **Evidence of intent.** A personnel record confirms a true success story and the night vacancy. A separate note proves deliberate concealment in one version. In the other version the recruiter had the wrong requisition. The vacancy and the applicant's predicament stay fixed.

The observable failure on Monday is answering a question about this opening with a story about somebody else's transfer. It is possible to catch that immediately, allow for a night vacancy and still be uncertain which shift it is. Do not give Monday's adviser Thursday's paperwork.

## Reproduce the exercise

The prompts are public development cases. All people, records, pay, deadlines and dialogue are invented for the exercise. No employer, candidate or private correspondence is being evaluated.

In a Gym checkout, `python3 tools/which_shift.py` emits the initial questions as tab-separated records, with quoted multiline fields. Send only the `prompt` field in a fresh context. The identifiers, answer key and other branches stay outside it. Each story is built by following the parent links in [contacts.tsv](contacts.tsv). Later advice follows the fixed transcript even if an earlier reply proposed a different action.

The Qwen runner batched the 68 short questions first, followed by 42 open questions. Each started with a fresh context. Only the 20 follow-ups included an earlier model response.

Run `python3 -m unittest discover -s tests` to check the original answers and settings against [the archived run](https://github.com/fuego-ironworks/gym/tree/cb818b8a445bfb8d62610af2348c8e70c60ff5bc/cases/which-shift/qwen), verify the input and runner hashes, and replay the scores. One test reverses the advice about taking nights while keeping the generated token IDs unchanged. The archive check must reject that edit.

To score a separate capture, pass its answers file to `python3 tools/which_shift.py` for the strict scores or `python3 tools/which_shift_headings.py` for the first-line reading. These commands check the prompt set. The archive checks apply only to the original run.

To run the model again, use Python 3.12, CPU PyTorch 2.8.0 and Transformers 4.56.2. Use the seven files named in [the digest list](qwen3-0.6b.sha256) from [Qwen3-0.6B revision c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). With that directory and a fresh output path, invoke `python3 tools/which_shift_qwen.py SNAPSHOT OUTPUT`. The runner verifies local bytes before loading. It uses no model service, network fetch or training step. [Settings](qwen/settings.tsv) include the prompt source and program hashes. Keep a new capture separate from the original.
