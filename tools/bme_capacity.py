"""Exploratory, single-token Qwen reads on a deliberately small count domain."""
import argparse
import csv
import platform
import re
import resource
import time
from pathlib import Path

if __package__:
    from . import bme_implications as case
else:
    import bme_implications as case

WORDS = "zero one two three four five six seven eight nine".split()
COUNTS = list("0123456789") + ["unknown"]
DECISIONS = ["yes", "no", "unknown"]


def probes():
    stories = [(key, w["prose"]) for key, w in case.worlds().items() if w["kind"] == "seats"]
    stories.extend((r["id"], r["prose"]) for r in case.rows(case.CASE / "transfer.tsv"))
    for name, story in stories:
        normalized = re.sub(r"\b(" + "|".join(WORDS) + r")\b",
                            lambda m: str(WORDS.index(m[0].lower())), story, flags=re.I)
        for style, evidence in [("words", story), ("digits", normalized)]:
            base = evidence + "\n\n"
            yield name, style, "decision", base + (
                "Can these openings accommodate five eligible graduates at once? "
                "Reply only yes, no or unknown."), ""
            question = base + ("How many distinct openings does hiring now report? "
                               "Reply with one digit or unknown.")
            yield name, style, "ask", question, ""
            yield name, style, "prefix", question, "The current number of distinct openings is"


def format_probes():
    # Compare matched whitespace and Markdown boundaries, with identical evidence.
    for name, style, probe, prompt, prefix in probes():
        if style == "words" and probe in ("decision", "prefix"):
            stem = "The answer is" if probe == "decision" else prefix
            yield name, "space", probe, prompt, stem + " "
            yield name, "bold", probe, prompt, stem + " **"


def focus(text):
    """Retrieve entire sentences by unit or correction cue. Never inspect numbers."""
    pattern = r"\b(openings?|vacanc(?:y|ies)|jobs?|positions?|slots?|roles?|correct(?:s|ed|ion)?|revision)\b"
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if re.search(pattern, s, re.I))


def hiring_spans(text):
    """Retain sentence offsets and exact wording, including linked register totals."""
    unit = re.compile(r"\b(?:openings?|vacanc(?:y|ies)|jobs?|positions?|slots?|roles?|"
                      r"(?:hiring|engineering|unfilled|paid|staffing|technical) posts?|"
                      r"posts? (?:are |is )?(?:now )?(?:open|vacant|available)|"
                      r"correct(?:s|ed|ion)?|revision|revised requisition|staffing registers?)\b", re.I)
    linked = re.compile(r"\b(?:cop(?:y|ies)|register|supersedes?|in total|replaces?)\b", re.I)
    register = False
    for span in re.finditer(r"\S.*?(?:(?<=[.!?])(?=\s)|$)", text, re.S):
        sentence = span[0]
        if re.search(r"\b(?:forum|blog|social media) posts?\b", sentence, re.I) and not re.search(
                r"\b(?:vacanc(?:y|ies)|openings?|hiring posts?)\b", sentence, re.I):
            continue
        if unit.search(sentence) or (register and linked.search(sentence)):
            register = register or bool(re.search(r"\b(?:registers?|vacanc(?:y|ies))\b", sentence, re.I))
            yield dict(start=span.start(), end=span.end(), text=sentence)


def focused_probes(revised=False):
    stories = [(k, w["prose"]) for k, w in case.worlds().items() if w["kind"] == "seats"]
    for name in ["transfer", "fresh"]:
        stories.extend((r["id"], r["prose"]) for r in case.rows(case.CASE / (name + ".tsv")))
    for name, story in stories:
        selected = " ".join(row["text"] for row in hiring_spans(story)) if revised else focus(story)
        for style, passage in (("full", story), ("selected" if revised else "focus", selected)):
            base = passage + "\n\n"
            yield name, style, "decision", base + (
                "Can these openings accommodate five eligible graduates at once? "
                "Reply only yes, no or unknown."), "The answer is **"
            yield name, style, "prefix", base + (
                "How many distinct openings does hiring now report? Reply with one digit or unknown."
            ), "The current number of distinct openings is "


def tasks_for(suite):
    if suite == "evidence":
        return focused_probes(revised=True)
    return {"capacity": probes, "formats": format_probes, "focus": focused_probes}[suite]()


def write(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def capture(snapshot, out, suite):
    import torch
    import transformers
    import which_shift_qwen as adapter
    adapter.verify_snapshot(snapshot)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    tok = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="left")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True).eval()
    token = {}
    for word in set(COUNTS + DECISIONS):
        token[word], = tok.encode(word, add_special_tokens=False)
    meta = dict(model="Qwen/Qwen3-0.6B", revision=adapter.REVISION, torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                platform=platform.platform(), threads=1, interop=1, dtype="bfloat16", attention="sdpa",
                device="cpu", padding="left", batch=8, thinking="off", load_seconds=time.monotonic()-start)
    for p in (Path(__file__), Path(case.__file__), Path(adapter.__file__), adapter.CASE/"qwen3-0.6b.sha256",
              case.CASE/"records.tsv", case.CASE/"transfer.tsv"):
        meta[p.name] = adapter.digest(p)
    if suite in ("focus", "evidence"):
        meta["fresh.tsv"] = adapter.digest(case.CASE/"fresh.tsv")
    if suite == "evidence":
        stories = [(name, prompt.split("\n\n", 1)[0]) for name, style, probe, prompt, _ in focused_probes()
                   if style == "full" and probe == "decision"]
        write(out / "spans.tsv", [dict(world=name, **span)
                                  for name, story in stories for span in hiring_spans(story)])
    write(out / "settings.tsv", [meta])
    results, costs = [], []
    tasks = list(tasks_for(suite))
    for i in range(0, len(tasks), 8):
        batch = tasks[i:i+8]
        rendered = [tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False) + prefix
                    for _, _, _, prompt, prefix in batch]
        inputs = tok(rendered, padding=True, add_special_tokens=False, return_tensors="pt")
        wall, cpu = time.monotonic(), time.process_time()
        with torch.inference_mode():
            scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        costs.append(dict(batch=i//8, seconds=time.monotonic()-wall, cpu_seconds=time.process_time()-cpu,
                          inputs=inputs.attention_mask.sum().item(), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        for (name, style, probe, _, _), text, logits in zip(batch, rendered, scores, strict=True):
            allowed = DECISIONS if probe == "decision" else COUNTS
            top = logits.argmax().item()
            results.append(dict(world=name, style=style, probe=probe, rendered=text, top_id=top,
                                top_text=tok.decode([top]), labels=" ".join(allowed),
                                logits=" ".join(str(logits[token[x]].item()) for x in allowed)))
        print("capacity batch", i//8, costs[-1], flush=True)
    write(out/"scores.tsv", results)
    write(out/"costs.tsv", costs)


def choice(r):
    labels = r["labels"].split()
    if labels != (DECISIONS if r["probe"] == "decision" else COUNTS):
        raise ValueError("menu mismatch")
    scores = dict(zip(labels, map(float, r["logits"].split()), strict=True))
    best = [label for label in scores if scores[label] == max(scores.values())]
    return best[0] if len(best) == 1 else "tie"


def evaluate(run, suite="capacity"):
    data = case.worlds()
    targets = {r["id"]: (str(data[r["id"]]["facts"]["openings"]), r["expected"])
               for r in case.rows(case.CASE/"key.tsv") if data[r["id"]]["kind"] == "seats"}
    targets.update({r["id"]: (r["openings"], r["decision"])
                    for r in case.rows(case.CASE/"transfer-key.tsv")})
    if suite in ("focus", "evidence"):
        targets.update({r["id"]: (r["openings"], r["decision"])
                        for r in case.rows(case.CASE/"fresh-key.tsv")})
    tasks = tasks_for(suite)
    for task, row in zip(tasks, case.rows(run/"scores.tsv"), strict=True):
        key, style, probe, prompt, prefix = task
        rendered = ("<|im_start|>user\n" + prompt +
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + prefix)
        if [row[k] for k in ("world", "style", "probe", "rendered")] != [key, style, probe, rendered]:
            raise ValueError("trial mismatch")
        count, target = targets[key]
        value = choice(row)
        if probe == "decision" or value == "tie":
            decision = value
        else:
            # Five eligible graduates are specified in the user's question.
            decision = case.decide("seats", dict(graduates=5, openings=None if value=="unknown" else int(value)))
        row_scores = dict(world=key, style=style, probe=probe, response=value, target_count=count,
                   count_correct="-" if probe=="decision" else int(value == count),
                   decision=decision, target=target, decision_correct=int(decision==target),
                   unconstrained_same=int(row["top_text"] == value))
        if suite == "evidence":
            row_scores["external_on_count_correct"] = int(decision == target) if probe == "prefix" else "-"
            row_scores["direct_recommendation_correct"] = int(decision == target) if probe == "decision" else "-"
            row_scores["observed_top_token"] = row["top_text"]
        yield row_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("capacity", "formats", "focus", "evidence"), default="capacity")
    args = parser.parse_args()
    capture(args.snapshot, args.output, args.suite)
    write(args.output/"items.tsv", list(evaluate(args.output, args.suite)))
