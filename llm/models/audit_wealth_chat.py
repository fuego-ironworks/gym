"""Re-score the seed-42 Qwen replay from retained TSVs, without loading a model.

The archive contains token counts and ID digests, not the IDs. Check count/stop
consistency, but do not infer raw EOS or delimiter positions from those digests.
"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from bme_cpu_assets import load_cpu_model, read_digest
from wealth_cases import ROOT
from wealth_chat import ANSWER_LIMIT, FORMAT, MANIFEST, THINK_LIMIT, correct, one_line, questions
from wealth_report import read

REPLAY = ROOT / "chat/seed-42"


def verified(directory=REPLAY):
    meta = {r["field"]: r["value"] for r in read(directory / "run.tsv")}
    replies = directory / "replies.tsv"
    for name, path in (("source", Path(__file__).with_name("wealth_chat.py")),
                       ("manifest", MANIFEST), ("replies", replies)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[name + "_sha256"]:
            raise ValueError(f"unmatched {path}")
    model = load_cpu_model(MANIFEST, "qwen3-0.6b")
    weights = next(a.sha256 for a in model.assets if a.name == "model.safetensors")
    expected = dict(repo=model.repo_id, revision=model.revision, weights_sha256=weights,
                    seed="42", decoding="sampling", top_p="0.95", top_k="20", temperature="0.6",
                    batch=str(len(questions())), answer_limit=str(ANSWER_LIMIT),
                    thinking_limit=str(THINK_LIMIT))
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError("unexpected replay settings")
    return read(replies)


def summarize(rows, thinking):
    counts = Counter()
    pairs = defaultdict(list)
    for row, (group, case, question, target) in zip(rows, questions(), strict=True):
        prompt = f"<|im_start|>user\n{question}{FORMAT}<|im_end|>\n<|im_start|>assistant\n"
        if not thinking:
            prompt += "<think>\n\n</think>\n\n"
        if (row["group"], row["case"], row["thinking"], row["target"], row["prompt"]) != (
                group, case, str(thinking), target, one_line(prompt)):
            raise ValueError("replay case mismatch")
        read_digest(row["ids_sha256"], "token ID digest", 64)
        status, answer = row["status"], row["final"]
        prompt_n, generated, final = (int(row[k]) for k in
                                      ("prompt_tokens", "generated_tokens", "final_tokens"))
        if status == "no-final-answer":
            valid = thinking and not answer and final == 0 and generated == THINK_LIMIT
        else:
            used = final + int(status == "eos")
            valid = (answer.strip() and 0 < final <= used <= ANSWER_LIMIT
                     and (status == "eos" or (status == "truncated" and used == ANSWER_LIMIT))
                     and (1 <= generated - used <= THINK_LIMIT if thinking else generated == used))
        if not valid or prompt_n <= 0:
            raise ValueError("inconsistent replay status or counts")
        passed = correct(status, answer, target)
        if row["correct"] != str(int(passed)):
            raise ValueError("incorrect replay label")
        pairs[group].append(passed)
        counts.update([status])
        counts.update(items=1, correct=int(passed), prompt=prompt_n, generated=generated,
                      final=final, completed_wrong=int(status == "eos" and not passed))
    if any(len(values) != 2 for values in pairs.values()):
        raise ValueError("incomplete pair")
    counts.update(pairs=len(pairs), both_correct=sum(map(all, pairs.values())))
    return counts


def audit():
    rows = verified()
    size = len(questions())
    return summarize(rows[:size], False), summarize(rows[size:], True)


if __name__ == "__main__":
    fields = ("items correct pairs both_correct eos completed_wrong truncated no-final-answer "
              "prompt generated final").split()
    print("thinking", *fields, sep="\t")
    for thinking, counts in zip(("off", "on"), audit(), strict=True):
        print(thinking, *(counts[field] for field in fields), sep="\t")
