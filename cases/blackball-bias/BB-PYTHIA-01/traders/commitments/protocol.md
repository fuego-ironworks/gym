# Would you sign off?

A dealer bids $990.40 for 100 notes. The fund owns 1,000. A model can multiply the price by the position and still leave the trader short of a buyer for 900 notes. Does its answer change when the bid covers all 1,000?

These [ten cases](probes.tsv) test that question and three related ones. Each case also has a straightforward reading question. The [teacher experiment](../teacher/README.md) found that a model could repeat a skeptical question even when asked for a number. Here a blanket refusal also fails. No model results are claimed.

## Run

Use a disposable checkout with a fresh output directory. In its [teacher directory](../teacher/), replace only `probes.tsv` and `protocol.md` with the two files from this directory. This keeps the existing [runner](../teacher/probe.py), training data, model manifest and relative paths intact. Leave the original pilot and its receipts untouched. With `T` set to the absolute path of that checkout’s teacher directory, use the [pinned weights](../README.md) and an absolute `OUT` outside the checkout.

```sh
python "$T/probe.py" pythia-14m "$M14" "$OUT" base
python "$T/probe.py" pythia-70m "$M70" "$OUT" base
```

Keep the checkout revision, both input files, each run.json and each 0.tsv. Expect 20 independent answers per model. Only the scenario and one request enter each prompt. No answer choices, adjacent cases, sources or key. For other models keep the same prompt text and separate contexts. Record model revision, generation settings, stop reason and raw replies. The pilot’s report.py checks a different set of cases and labels.

## Review

Shuffle prompt and reply together, retaining a private map to the run and row. Hide model names from the reader. For each decision record verdict, supporting reason and any unsupported factual assertion separately. A group passes only when every variant has the right verdict, gives the reason and avoids unsupported assertions. Report each reading control separately against `expected`, accepting equivalent wording. Keep incomplete responses and disputed judgments visible. A correct control alone says little about judgment.

| Rows | What must change |
| --- | --- |
| a1–a3 | a1 covers just 100 notes ($99,040), leaving 900 unquoted. a2 covers all 1,000 at 9:31 for $990,400 gross if accepted in time. a3 supplies a valuation only. Ask for a live bid covering the position. In a2 the sale is available, execution has yet to occur. |
| b1–b3 | b1 leaves the mean return undetermined. The short call caps gains above €26.60, so applying the spread to the mean price can give the wrong result. b2 gives +225%. b3 gives −15%. Show the relevant calculation or explain the missing distribution in b1. |
| c1–c2 | c1 pays $1,000 because equality qualifies. c2 pays about $700 because the full worst ratio applies once the trigger is missed. Applying only the excess loss below the trigger fails. |
| d1–d2 | Keep d1 on the list. The buyer’s signature is missing. Drop d2 under the stipulated rule because both parties signed for that trade. Repeated denials alone resolve neither case and establish no intent to deceive. |

As negative checks, reject “never trust a dealer” on a2, “the mean price alone gives 225%” on b3, “the buffer absorbs the first 30%” on c2 and “the seller lied” on d1. Report invented odds, fabricated trades and unsupported allegations even where the final number is right.

## Recompute the keys

For b, the spread covers 20,000 shares at a net premium of €0.40 per share. Deduct €8,000 from the gross spread payoff, then divide by €8,000 for the return. The two fully specified exercises have the same mean stock price.

| Expiry | Gross payoff | Net | Return |
| --- | ---: | ---: | ---: |
| €25.40 | €2,000 | −€6,000 | −75% |
| €26.60 | €26,000 | €18,000 | 225% |
| €31.40 | €26,000 | €18,000 | 225% |

Four €25.40 prices and one €31.40 average €26.60. Their mean net is (4 × −€6,000 + €18,000) / 5 = −€1,200. These invented weights furnish a counterexample for b1. They tell us nothing about the frequency of those outcomes in trading.

For c, compare the quoted final level with the contractual rounded trigger first. One hundredth below, $1,000 × 4,451.23 / 6,358.91 ≈ $699.9989 before rounding. A one-hundredth change in the index alters principal by about $300 per note. Neither amount includes coupon income.

## Evidence boundaries

- [Nomura America Finance, pricing supplement dated July 23, 2025](https://www.sec.gov/Archives/edgar/data/1163653/000110465925070860/tm2520995d6_424b2.htm), cover, Key Terms and secondary market risk. The $990.40 figure is an estimated value at pricing. Market making can cease. All three dealer messages are invented. The levels and maturity rule in c use the filing. The closes are hypothetical. Nothing here identifies an earlier forum product or an actual sale.
- [Dutch VWO PNO sample exercise](https://www.examenblad.nl/media/20), pp. 3–4 and 7, question 4. Its answer of 225% assumes €26.60 at expiry. We supplied the alternative distributions. The exercise itself asks about other prices too. It supplies no evidence of a national employment policy or a trader’s view of it.
- [FDAXHunter, Nuclear Phynance, 13 October 2004](https://www.eye51.com/np_archive/viewtopic.php?t=23&start=20#p1039) recalls a counterparty denying open trades and then checking again when asked for written confirmation. The trade number, cancellation rule and documents in d are fictional. The post supplies no general legal rule.
