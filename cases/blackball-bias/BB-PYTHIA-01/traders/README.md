# Who made the calculation, who could trade, and who got hired?

Read the [trader accounts and court documents](evidence/README.md) and the [open-response teaching experiment](teacher/README.md) first. The older forced choices below test recognition after supplying the distinction.

[Who is asking me to risk my money?](history/README.md) compares what a reader can learn from a post alone, earlier remarks by its writer and an agent's financial interest in passing it along.

[Evidence ledger](sources.tsv) · [Matched questions, keys and reasons](pairs.tsv) · [Runner](run.py) · [Receipts](runs)

[Would you sign off?](commitments/protocol.md) asks for an open answer when a dealer changes the size of a bid, the exercise supplies a different price distribution, an index moves by 0.01 or a second party signs.

Start with the two messages from Barclays Trader-2. In December 2006 the trader asked for a low setting and in July 2007 for a high one. The same job title and even the same speaker leave the answer open until we read the message. A supervisor copied on the second email may or may not have approved it.

Compare the ordinary work. Thorp credits fast responses to offers with getting his firm shown more merchandise. A graduate looking for a job needs a different observation. In Nuclear Phynance, Zoho actually got two invitations to send a CV. The thread documents a way to reach someone at a firm. Whether anyone forwarded the CV or paid Zoho remains open.

## Reading the evidence

The ledger has 16 entries. Only the excerpt column contains verbatim fragments. The record and limit columns are editorial. Dates distinguish event from publication where available. Read the linked originals for surrounding text. The excerpts and all the reconstructed questions are selected by the compiler. No random sampling is implied.

* DOJ selected exchanges for misconduct proceedings. The Deutsche Bank compensation link comes from the admission summary, not a salary disclosure by one of the correspondents. The panel outcome, individual pay, and frequency across firms cannot be read off a single message.
* MacKenzie provides secondary history, including an interview illustration. Thorp gives a retrospective account. Nitya speaks in employer recruiting material. The latter two show ways research can reach a trading desk, including a trader doing research personally. The accounts do not identify every implementer or quantify returns to a degree.
* Nuclear Phynance and Elite Trader supply claims by handles. Roles there are self-reports when available. In thread 3488 Zoho's initial claim is [46860](https://www.eye51.com/np_archive/viewtopic.php?t=3488#p46860), the job objective follows at 46862 and the second CV invitation is [46867](https://www.eye51.com/np_archive/viewtopic.php?t=3488#p46867). Criticism of a backtest does not settle performance.
* Lowther's conditional expectation is a martingale by the tower property. This answers the special calculation even without deciding his general shape question. No trading change is inferred. The stock hedge, hiring counts, contracts and delegated powers labeled hypothetical are invented controls. The hedge offsets local delta only.

Design leads: [Gym 31](https://github.com/fuego-ironworks/gym/issues/31), Blackball [176](https://github.com/bl4ckb4ll/blackball/issues/176), [191](https://github.com/bl4ckb4ll/blackball/issues/191), [192](https://github.com/bl4ckb4ll/blackball/issues/192), [262](https://github.com/bl4ckb4ll/blackball/issues/262). This pilot leaves compensation distributions, placement rates and current openings unmeasured.

## Results

Each question has two possible continuations scored separately with a leading space and EOS. No options are printed. The answer to the other side is the foil. Positive total log probability difference wins, ties fail. Passing a pair requires both wins. An invariant choice gets exactly half the individual questions and zero pairs. Different answer lengths may bias total likelihood. These are preferences, not generated explanations.

| Run | Train pairs /8 | Held-out answers /40 | Held-out pairs /20 | Unknown /11 | Yes /12 | No /4 | Complete held-out pairs |
|---|---:|---:|---:|---:|---:|---:|---|
| [14M base](runs/base14/scores.tsv) | 1 | 20 | 0 | 0 | 12 | 0 | none |
| [70M base](runs/base70/scores.tsv) | 0 | 19 | 0 | 0 | 8 | 3 | none |
| [14M SFT 17](runs/sft17/scores.tsv) | 0 | 21 | 1 | 3 | 12 | 0 | work |
| [14M SFT 42](runs/sft42/scores.tsv) | 0 | 20 | 0 | 3 | 12 | 0 | none |
| [14M DPO 17](runs/dpo17/scores.tsv) | 0 | 19 | 1 | 2 | 9 | 0 | proof |
| [14M DPO 42](runs/dpo42/scores.tsv) | 2 | 22 | 2 | 4 | 11 | 0 | work, paid |

The remaining 13 answers are specific names, roles, directions or numbers. Neither update reliably solved the training contrasts. No run passed both sides of either math control. DPO 17 got both sides wrong for Thorp's model and deal flow. Do not promote a checkpoint or infer the larger model is worse.

## Replay

Use the pythia branch. The older quants branch lacks these runners. From this directory use the exact snapshots in [Gym's CPU manifest](../bme-advice/cpu-models.json) in two clean directories. Each run checks sizes and hashes before loading locally. See each run.json for versions and digests. Use a fresh output path.

```sh
python -m unittest test_traders
python run.py pythia-14m "$M14" replay/base14
python run.py pythia-70m "$M70" replay/base70
for arm in sft dpo; do
  for seed in 17 42; do
    python run.py pythia-14m "$M14" "replay/$arm$seed" --arm "$arm" --seed "$seed" --baseline replay/base14
  done
done
```

Training uses [Gym Trial.train and Trial.scores](../../../../llm/models/run_wealth.py) with separate inputs, no wealth prompt. Training sources are Deutsche Bank and MacKenzie plus two fictional pairs. Entire other source families stay out of updates. Shared concepts and synthetic templates can recur. Only prompts and short keys enter SFT. DPO also uses the opposing key and frozen initial margins. Reasons and limits are for inspection. Both arms reload base weights, use eight full-batch AdamW steps at 0.0001 with dropout off and gradient clipping at 1. DPO beta is 0.1. Seeds shuffle pair order inside a single batch per epoch, so variation can reflect floating-point reduction order. These are sensitivity checks on the same examples. No weights are distributed.
