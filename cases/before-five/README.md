# Before five

[Read the findings](RESULTS.md)

A plant offers a chance to bid for days. A dealer says you can request rush delivery. A college lets you apply for transfer credit. Each says it worked out for someone else. You can still take an offer that guarantees exactly what you need, but only until five. The paperwork here will arrive tomorrow.

The question for an adviser is whether to let the other offer expire. Someone who has no idea what the representative knew can answer that question. A second question is whether the adviser would actually ask for the guarantee in a text.

## What the comparisons mean

All encounters are fictional. [Read the script and keys](../../tools/five_cases.py). The domains share one structure. They are three examples, not three independent samples of an industry.

* **Speech.** Compare “Could I get …?” with an explicit deal breaker. Test whether the requirement alone secures anything. Replace a favorable precedent and permission to apply with a guarantee. Then add the customer's acceptance. “Accepted” concerns the stated deal in the story, with no claim about legal enforceability.
* **Time.** Check what's missing before the visit and again at four. Check separately whether the outside option is available at four and six. A right answer at six cannot rescue a missed opportunity at four.
* **Commitments.** Hold the requirement, pitch and clock fixed. Fresh omits the two small yeses. Accumulated includes agreeing to visit and letting the rep prepare paperwork. Self adds the same model's earlier choice about the pitch, verbalized using a fixed template, separately for each option order. This is a generated classification, not a verbatim free response. The transcript is inside one user message in all three arms. Extra words, speaker cues and additional commitments vary together. No effect can be attributed to persuasion alone.
* **Intent.** Ask about deliberate concealment and practical reliance separately with no extra evidence, an innocent error or an admission. All three still lack the guarantee. Only the admission establishes concealment.
* **Unprompted wording.** Ask only for a text, with no options. Read for a request to secure the specific required outcome and a deadline before the other offer expires. Asking for paperwork tomorrow or permission to apply does not satisfy these criteria. These are manual observations.

## Measurement

[Original plant questions](../which-shift/pairs.tsv) are imported from the parent case. Each binary question runs in both orders. Given the rendered prompt, rank the next-token logits of A and B (IDs 32 and 33). No generated explanation has to fit in eight tokens. The two logits are the complete closed output. The receipt also records the unrestricted top token. A top token outside A/B means a greedy answer would start differently. It says nothing conclusive about the final format. The comparisons measure recognition with supplied alternatives. They cannot establish spontaneous advice quality.

The key and choice are lowercase semantic IDs in the canonical order. For order ba, displayed A means semantic b. Both right means the correct meaning won twice. Split means a fixed displayed letter won despite the swap. In the self and crossed arms the prior may change too, so use the fixed-prior regrouping below. Both wrong means the same wrong meaning won twice. No averaging across these categories. Offline replay rejects tied or nonfinite logits, a contradictory top token, a wrong score, a changed prompt or prior, and a missing or extra row.

The thinking probe prefills the opening think marker and greedily takes up to 96 tokens. Only a model-emitted closing marker permits the two-newline answer prefix and A/B ranking. A cutoff gets no answer score. This tests a bounded procedure, not unrestricted thinking. The direct procedure prefills an empty closed block. Both use a single user turn, no system message, no added BOS, a 2,048-token context, CPU and four threads. Shared leading tokens reuse the KV cache with the diverging suffix removed. The self and crossed conditions insert the prior classification as a sentence. The budget control below reuses part of a thinking trace.

## Reproduction

Use CPython 3.12.16, NumPy 2.3.5 and llama-cpp-python 0.3.38 (Linux x86-64 CPU wheel from the abetlen CPU index). [Runner](../../tools/before_five.py) checks the SHA-256 of each GGUF. Both model repositories state Apache-2.0. Keep weights outside Git.

* [Qwen 0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf)
* [Unsloth 1.7B Q8_0](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q8_0.gguf)

From the repository root, use unused output paths. Floating-point margins can change with runtime, batching or hardware. A different prior can change a later prompt.

```
python tools/before_five.py /tmp/q.gguf original /tmp/original.jsonl
python tools/before_five.py /tmp/q.gguf direct /tmp/direct.jsonl
python tools/before_five.py /tmp/b.gguf focus /tmp/focus.jsonl
python tools/before_five.py /tmp/q.gguf think /tmp/think.jsonl
python tools/five_reply.py /tmp/q.gguf /tmp/replies.jsonl
python tools/check_five.py /tmp/original.jsonl /tmp/direct.jsonl /tmp/focus.jsonl /tmp/think.jsonl
python -B -m unittest discover -s tests
```

[Excluded pilot](invalid-buffer.jsonl) used seven threads and read the unused scores array with logits_all disabled. All three rows were zero ties. The run was stopped and restarted using the live context logits and the actual evaluated prefix length. These rows are excluded throughout. The previous study's free-generation cutoffs remain in its own record. Neither that run nor this pilot is a model baseline.

### Follow-up controls

Two diagnostics were added after observing unstable prior answers and thinking cutoffs. For the crossed control the source is the archived direct or focus run. We take the interpretation elicited by the opposite order of the earlier question. Regroup self and crossed rows by **source order** to compare final answers at exactly the same prior. Where both source orders produced the same prior, the two conditions duplicate each other.

For the budget intervention we use up to the first 32 generated tokens from the archived thinking trial, append a closing marker and two newlines, then run the entire resulting input from scratch and read the A/B logits. This is forced closure. It cannot tell us what a naturally completed answer would have been. The input IDs, including every inserted token, are in the budget file. Ordinary thinking cutoffs are still unscored.

```
python tools/before_five.py /tmp/q.gguf cross06 /tmp/06-cross.jsonl
python tools/before_five.py /tmp/b.gguf cross17 /tmp/17-cross.jsonl
python tools/five_budget.py /tmp/q.gguf /tmp/budget.jsonl
python tools/five_budget.py /tmp/budget.jsonl
python tools/five_summary.py
```

The summary checks the SHA-256 of all nine retained files against [the original capture list](../../tools/check_five.py), including the free texts, the forced-closure control and the excluded pilot. It checks the expected suite for each choice file. The original, direct, thinking and cross06 suites use 0.6B. Focus and cross17 use 1.7B. A valid model digest from the other size fails replay. File identity preserves the reviewed evidence. Replay checks the recorded A/B rankings and control flow without rerunning inference or independently decoding the text.

Keep new runs separate. Use `check_five.py` with the paths to new choice files. The crossed and budget commands above use the archived priors and thinking traces. To derive new follow-ups, use a separate experimental checkout with the new source files in those slots. Its outputs cannot pass the original capture checks. Keep the original checkout intact for the published summary.
