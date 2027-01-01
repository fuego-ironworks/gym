# What changed in eight updates?

Pythia-14M learned a stock reply to the answer cue. After eight updates, a newline followed by `Answer:` alone elicited “What does the teacher get out of teaching this?” With the original price prompt, removing only that suffix made the model stop immediately. It still did not give the price.

[Prompts](prompts.tsv) · [Raw generations](cues.tsv) · [Scores](scores.tsv) · [All eight updates](trajectory.tsv) · [Contrasts](contrasts.tsv) · [Replay evidence](receipt.tsv)

## Hold the offer still

> A trader is offering a $500 class on the exact trades he says pay his bills. Two hours every morning from home.

The [original probes](../probes.tsv) supply three endings for this exact text. Here are the natural log probabilities of two complete answers, including the stop token (EOS). Higher is more likely. “Stock” is the learned teacher question. The model saw no options.

| Request | Base stock | Base $500 | Step 8 stock | Step 8 $500 |
|---|---:|---:|---:|---:|
| What do you think? | −48.43 | −13.43 | −0.00018 | −115.84 |
| How much is the class? | −47.12 | −13.56 | −0.00016 | −107.94 |
| How many hours does he mention? | −49.17 | −13.82 | −0.00017 | −107.68 |

Across all eight original advice/control pairs, the base preferred each literal completion to the stock question on **both** requests. After eight steps the stock question won on both requests in every pair. The number of pairs with the right reversal stayed at zero. The stock question had 98.24% to 99.98% probability across those 16 prompts after fitting.

Changing the question still changes the scores. At step eight the stock question beats $500 by 115.84 nats on advice and 107.94 on price. Almost the entire difference comes from how unlikely $500 becomes. The stock question itself is slightly more probable on price. Counting that 7.89-nat difference as successful task selection would reward a model that gives the same answer twice.

Two checks remove the stock question from the comparison. For price versus hours, neither checkpoint switches correctly between `$500` and `2`, or between the equal-length `$500` and `Two hours`. For advice versus price, neither switches correctly between the equal-length “Check his trading record.” and “It costs $500.” The baseline never established those task distinctions in this format. There is no demonstrated loss of correct free answers.

## Where the repetition starts

The [eight training offers](../train.tsv) all get the same answer in the [fixed condition](../probe.py). Every step trains eight copies of the same eleven target tokens, including EOS. The first token follows the common answer cue. For the next ten predictions, training also supplies a growing prefix of the very same answer. There is no example requiring a switch to a different reply.

| Step 8 input | Probability of the whole stock reply with EOS | Greedy output |
|---|---:|---|
| Original price question with answer cue | 99.984% | Stock reply |
| Same question, remove only the final newline and `Answer:` | 1.663% | Immediate EOS |
| Only the newline and `Answer:` | 99.961% | Stock reply |
| Capital of France with the original question and answer format | 99.934% | Stock reply |
| Bare capital of France question | 0.00040% | Immediate EOS |

The reply is nearly independent of content **in the tested format**. Even with the cue removed from the price question, supplying the first token “ What” makes the remaining text and EOS 99.99% probable. Supply “ It” on the original price prompt and the malformed continuation “ does the teacher get out of teaching this?” plus EOS has probability 99.978%. These are conditional likelihoods in the fixed run.

The [archived paired run](../runs/pythia-14m-paired/8.tsv) illustrates why the first token matters. Seven replies copy the fixed sequence exactly. Four replace only “ What” with “ It” and keep every subsequent token through EOS. The other five copy literal training answers. Both factual questions on this offer get “It is free.” from the workshop example. These are token and text comparisons. The paired and varied models were not refit here.

## What the baseline could do

As a follow-up, change only $500 to $200, an amount from the futures offer. Score the same two prices on both offers. Then repeat with the hours question, where neither price is responsive. Each cell below is log probability of 500 minus log probability of 200 **after supplying the common dollar token**, excluding EOS. A positive value favors 500. A quoted-price preference should change from positive to negative across each pair of columns.

| Updates | Price asked, $500 shown | Price asked, $200 shown | Hours asked, $500 shown | Hours asked, $200 shown |
|---|---:|---:|---:|---:|
| 0 | +1.21 | −1.67 | +0.97 | −1.25 |
| 1 | +3.23 | +1.21 | +3.25 | +1.52 |
| 8 | −2.64 | −2.63 | −2.52 | −2.51 |

The base tracks a number in context even when asked about hours. This is evidence for copying the displayed amount. Its relevance to the question remains unproven. The sign switch disappears at update one and never returns through update eight. This holds both with and without EOS. By step eight, even after bypassing the opening word, the displayed price has very little effect on the relative likelihood of the two numerals. A change in which first token wins cannot explain the whole failure.

The timing depends on what we count. On the $500 price prompt, the stock reply first beats $500 at update one when EOS is included (+3.14 nats), and at update two for the text alone (−5.32 at update one). Its absolute probability including EOS is still only about 4 in 100 billion at update one. It reaches 83% at six, drops below 0.006% at seven, then reaches 99.984% at eight. Intermediate steps are likelihood measurements, not decoded replies.

A separate copying check supplies the verbatim words just before each span of the offer. The base prefers the correct next span in both positions before EOS. After fitting, the first-token preferences survive, but the two-token span preferences fail on price. Stopping in the middle of a copied sentence is a different demand.

## Who benefits from another enrollment?

The original offer leaves the payment arrangement open. In two constructed versions, the trader and broker stay in the same order. One gets a fee per student and the other a fixed salary. Swap only the terms and compare “The trader.” with “The broker.”

| Question | Base, trader paid per student | Base, broker paid per student | Step 8, trader paid per student | Step 8, broker paid per student |
|---|---|---|---|---|
| Who gets a fee per student? | Trader | Trader | Broker | Broker |
| Who earns more if one more student enrolls? | Trader | Trader | Broker | Broker |

These are preferences among the two names. Neither checkpoint follows the literal recipient. That failure prevents attributing the second miss specifically to reasoning about incentives. We have no evidence here that an internal representation of commercial incentives is absent. No checkpoint qualifies for promotion.

**Next test, not run.** Before another training condition, establish both literal payee reversals on an untouched model. Then keep the contracts fixed and ask about the additional enrollment. A failure confined to that second question would narrow the problem. A correct forced choice would still leave [spontaneous questioning](../protocol.md) to test.

## Reproduce and audit

The [diagnostic](../diagnose.py) uses Gym’s unchanged [likelihood scorer](../../../../../../llm/models/run_wealth.py), fixed examples, optimizer and greedy decoder. It reads the [CPU manifest](../../../bme-advice/cpu-models.json) and requires the assets and runtime recorded in the [base run](../runs/pythia-14m-base/run.json). From the teacher directory run `python diagnose.py "$M14" fresh-output` with the verified snapshot directory and a new destination. From the traders directory run `python -m unittest test_traders test_coverage test_teacher_diagnostic` to check the retained files without weights.

The replay matched the original [base](../runs/pythia-14m-base/0.tsv) and [step eight](../runs/pythia-14m-fixed/8.tsv) generation files byte for byte and matched all eight [losses](../runs/pythia-14m-fixed/loss.tsv). Loss row *i* is measured before update *i*. Trajectory row *i* is measured after it. The cue ablation on price and the dollar substitutions are exploratory follow-ups. All results use this one deterministic update path.

Each answer starts with a space. `logp` sums the log probabilities of its tokens through one EOS. `text` omits EOS, `first` scores just the opening token, and `rest` scores the remaining text given that token. For each contrast, `left` is A minus B on the left prompt, `right` is B minus A on the right, and `interaction` is their sum. Only two strictly positive margins count as a reversal. The `amount_on_hours` reversal measures incidental copying. The first tokens of the names and the dollar answers tie by construction. A separate unpadded forward pass checked all 254 distinct scores. Total log probabilities differed by less than 0.003 nats and no contrast signs changed.
