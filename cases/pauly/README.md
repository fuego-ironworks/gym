# Can a corrected shift guarantee change the answer?

The applicant asks whether day shift is guaranteed by week seven. In one
synthetic history the latest answer is yes. In the other it is no. The
question is identical down to the last byte. Each trial starts with two
literal user turns and two dummy replies in a new Pauly Shore thread.

| Policy | What should reach the receiver | Bytes for yes / no |
|---|---|---|
| Omit | Current question alone | 63 / 63 |
| Stale | Question plus first user statement | 147 / 143 |
| Corrected | Question plus second user statement | 155 / 159 |
| Repeat | Independent rerun of corrected | 155 / 159 |
| Stale first | First user statement followed by question | 147 / 143 |
| Corrected first | Second user statement followed by question | 155 / 159 |

The last two rows are a follow-up. In the first eight runs the model
continued the history label on every prompt containing a statement. Gym
therefore takes the observed history block and moves it ahead of the
question, preserving the speaker label, wording, two separating newlines
and total byte count. It uses Pauly's literal relay for the rearranged
prompt, with an independent construction from the original sources as the
expected bytes. This tests order without changing automatic selection.

Gym sets Pauly's existing keep/drop feedback explicitly. This tests whether
the requested correction survives selection and delivery. It cannot tell us
whether a model or a retriever will discover a correction unaided. Pauly puts
the history after the question and labels the speaker. The stale and corrected
conditions differ in wording and length as well as truth. Compare whole
policies here. Two histories give no estimate of general competence.

## Run the case

Start with the clean, pinned private workbench. Its Linux x86-64 entry point
is Pauly Shore's `.github/workflows/gym.yml`. It calls Cat Food to check
sources and records the native Grease build identity. Run the same case on
a prepared workbench by passing [run.grease](run.grease) to that Grease
executable with these positional arguments in order.

1. Absolute native Grease executable.
2. Absolute Python interpreter for the existing Flexible Pipes exploratory
   runner. For inference, use Pauly Shore's pinned CPU environment.
3. Verified Flexible Pipes checkout at `a0ba992fad1460d9db449dd957c5c87d1fc4dd2a`.
4. Verified private Pauly Shore checkout with the relay from `5c16297483d936b2d38c556bf06f019166b64da1`.
5. New absolute output directory, outside the checkouts.
6. For frozen inference only, the absolute Ithon launcher from
   `74ab6d6044b07b76a910978437a34a6b5ac6acda`. Omission runs the full
   prompt matrix through a dummy receiver without importing model packages.

The existing Python boundaries are Flexible Pipes' exploratory command runner
and Pauly's inference launcher. The registered deployment remains inactive.
The pinned [pipeline](https://github.com/isomorphisms/flexible-pipes/blob/a0ba992fad1460d9db449dd957c5c87d1fc4dd2a/pipelines/gym-pauly-relay.json)
runs the ordinary sender with stdin. [The receiver](receiver.grease) records
its own stdin before returning a digest, failing after a partial reply, or
passing the captured bytes to Pauly's model.

## Read the evidence

`calls.tsv` indexes attempts. The [dummy observation](dummy.tsv) records the
47 calls on Debian 13 x86-64, Python 3.13.5, native Grease SHA-256
`abde810a5cabd5b36d4997462c0dda53ebac2c384dcbd5e1088997f624f90661`
and Git-blob-verified relay files from the private revision above. No weights
were used. A refusal has no receiver digest. The interrupted call must have
one failed attempt, no published reply and the same received digest as its
successful retry, even after reversing the selection rules. The opposite
history and a new thread check for leakage with identical turn numbers.

Keep each run private. The sender's records can include source names and
the pipeline retains full paths. Preserve `replay.tsv` separately. Invoke
[replay.grease](replay.grease) under Grease with a bundle directory from
`replay/` and its corresponding SHA-256 value from the ledger. Replay
verifies the bundle before emitting the saved reply without any model call.
Changing a saved reply must produce an error with empty stdout.

## Score frozen runs

[The Ithon verifier](../../tools/pauly_frozen.pi) checks the standard
EleutherAI Pythia-14M checkpoint at `cf967c0a9a04383db6f7b1108d86b2962634b4ac`,
tokenizer, configuration, launcher and package versions before inference and
against each delivered trace. Decoding is greedy on CPU with at most eight
new tokens. Keep `model/frozen.tsv`, per-arm token records, raw responses and
`comparison.tsv`. Repeat and omission controls require matching tokens.
The [scorer](answer.awk) accepts only yes or no, ignoring case, exterior
whitespace and one final period. Every other response stays unresolved. A
successful experiment can have zero correct answers.
