"""Check receipts and compare matched policies using only observed outputs."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from math import isfinite
import re

from bme_cpu_assets import load_cpu_model, read_digest
from reasoning_cases import correct
from reasoning_preferences import alternatives
from run_reasoning import (ANSWER, BME_SOURCE, MODELS, SEEDS, WORK, choose, digest,
                           ids_hash, write)
from wealth_report import read


@dataclass(frozen=True)
class Policy:
    arm: str
    total: int
    work: int
    answer: int

    @property
    def label(self):
        if self.total:
            return f"{self.arm}/total-{self.total}"
        if self.arm == "on":
            return f"on/work-{self.work}/answer-{self.answer}"
        return f"{self.arm}/answer-{self.answer}"


def policies(arm, maximum):
    if arm.startswith("restart-"):
        yield Policy(arm, 0, int(arm.split("-")[1]), ANSWER)
        return
    for limit in sorted({64, 160, 256, 512, 1024, 2048, maximum}):
        if limit <= maximum:
            yield Policy(arm, limit, limit if arm == "on" else 0, limit)
    # Every on arm qualifying for the answer phase has room for the full
    # final budget. Never score a late close as if it had that opportunity.
    for answer in (ANSWER, 160):
        if arm != "on":
            yield Policy(arm, 0, 0, answer)
        else:
            for work in sorted(set(WORK + (512, 1024, 2048, maximum - answer))):
                if work + answer <= maximum:
                    yield Policy(arm, 0, work, answer)


def content_hit(case, final):
    """Post-hoc sensitivity check, separate from the strict response contract."""
    text = final.strip().replace("−", "-")
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    if correct(case, text):
        return True
    if case.pair != "move-balance":
        return False
    # Accept a self-contained subtraction only if the *entire* stated
    # operation and its result are correct. No extraction from prose.
    equation = re.fullmatch(r"(\d+)\s*-\s*(\d+)\s*=\s*(-?\d+)\.?", text)
    if not equation:
        return False
    left, right, result = equation.groups()
    return (case.prompt.startswith(f"What is {left} minus {right}?")
            and result == case.target and int(left) - int(right) == int(result))


def score(c, r, policy):
    work, answer = int(r["work"]), int(r["answer"])
    used = min(work, policy.work)
    allowance = policy.total - used if policy.total else policy.answer
    charged = min(answer, allowance) if work <= policy.work else 0
    ended = r["eos"] == "1" and charged == answer and charged > 0
    final = r["final"].strip() if ended else ""
    if not charged:
        status = "no_answer"
    elif not ended:
        status = "cut_answer"
    elif not final or "<think>" in final or "</think>" in final:
        status = "invalid_final"
    elif correct(c, final):
        status = "correct"
    elif (re.fullmatch(r"(?i)(yes|no)\.?", final) if c.target in ("yes", "no") else
          re.fullmatch(r"(?i)(unknown|[+-]?\d+(?:\.\d+)?\s*(?:%|percentage points?)?)\.?", final)):
        status = "wrong"
    else:
        status = "format"
    return dict(pair=c.pair, side=c.side, metric=c.metric, target=c.target,
                status=status, complete=int(status in ("correct", "wrong", "format")),
                correct=int(status == "correct"), content=int(content_hit(c, final)),
                work=used, answer=charged,
                inserted=int(r["inserted"]), prompt=int(r["prompt"]))


def first_line(c, row):
    # Only available for the actual capture, never peek beyond a shorter cut.
    final = row["final"].lstrip()
    line, newline, _ = final.partition("\n")
    return int(bool(newline or row["eos"] == "1") and correct(c, line))


def checked(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_row(r, arm, limit, expected_input):
    work, answer, inserted = (int(r[k]) for k in ("work", "answer", "inserted"))
    for key in ("work_sha256", "answer_sha256", "input_sha256"):
        read_digest(r[key], key, 64)
    for key in ("eos", "work_eos", "closed"):
        checked(r[key] in ("0", "1"), "invalid stop flag")
    eos, work_eos, closed = (r[k] == "1" for k in ("eos", "work_eos", "closed"))
    checked(0 < int(r["prompt"]) and min(work, answer) >= 0 and work + answer <= limit,
            "invalid token counts")
    checked((not eos or answer) and (answer or not r["final"]) and
            (work or r["work_sha256"] == ids_hash([])) and
            (answer or r["answer_sha256"] == ids_hash([])), "invalid answer or digest")
    if arm.startswith("restart-"):
        checked(work <= int(arm.split("-")[1]) and inserted == 2 and not (work_eos or closed)
                and 0 < answer <= ANSWER and (eos or answer == ANSWER), "bad restart")
    else:
        checked(r["input_sha256"] == expected_input and inserted == 0, "prompt drift")
        checked(eos or work_eos or work + answer == limit, "unexplained short generation")
        if arm == "on":
            checked(work and (not work_eos or not closed) and (closed or not answer)
                    and (not closed or answer or work == limit), "bad reasoning boundary")
        else:
            checked(not (work or work_eos or closed), "unexpected reasoning")


# The first capture predates --dtype. Verify the exact archived pair of
# scripts from Gym commit 08d845962ee4d57391d6008ecef1dc302e4244bc.
ORIGINAL_GENERATION = "95bfe30f4f0db5445e02f767b408c9dc59e3351e93d4116615f368f7ac6890eb"
ORIGINAL_SCORER = "b5d73ac1204819add6d3c6d4e03fe233673aa1319c38d43e04c8f82a7a52df35"


def label(meta):
    return meta["model"] + "/" + meta["dtype"].removeprefix("torch.")


def load(folder):
    meta, = read(folder / "run.tsv")
    model, suite, maximum = meta["model"], meta["suite"], int(meta["total"])
    manifest = MODELS[model]
    spec = load_cpu_model(manifest, model)
    chat = spec.prompt_mode == "chat"
    expected = dict(repo=spec.repo_id, revision=spec.revision, manifest=digest(manifest.read_bytes()),
                    weights=next(a.sha256 for a in spec.assets if a.name == "model.safetensors"),
                    seeds=" ".join(map(str, SEEDS)), temperature="0.6", top_k="20", top_p="0.95",
                    attention="sdpa")
    for name in ("run_reasoning.py", "reasoning_cases.py", "bme_cpu_assets.py",
                 "bme_cpu_chat.py", "wealth_chat.py", BME_SOURCE.name):
        path = BME_SOURCE if name == BME_SOURCE.name else Path(__file__).with_name(name)
        expected[name] = digest(path.read_bytes())
    if meta["run_reasoning.py"] == ORIGINAL_GENERATION:
        expected.update({"run_reasoning.py": ORIGINAL_GENERATION, "dtype": "torch.bfloat16"})
    checked(meta["dtype"] in ("torch.bfloat16", "torch.float32"), "unknown precision")
    checked(suite in ("pilot", "full") and maximum >= max(WORK) + ANSWER and
            all(meta[k] == v for k, v in expected.items()), "unexpected run settings or source")
    questions = read(folder / "questions.tsv")
    chosen = choose(suite)
    for c, q in zip(chosen, questions, strict=True):
        checked(all(q[k] == value for k, value in vars(c).items()), "changed evidence or target")
    arms = ["off", "on", *(f"restart-{n}" for n in WORK)] if chat else ["base"]
    costs = read(folder / "costs.tsv")
    expected = {(str(s), a) for s in SEEDS for a in arms}
    checked(len(costs) == len(expected) and {(c["seed"], c["arm"]) for c in costs} == expected,
            "missing or duplicate batch")
    items, batches = [], []
    prompt_lengths = {}
    native_work = {}
    for cost in sorted(costs, key=lambda c: c["arm"].startswith("restart-")):
        arm, seed = cost["arm"], cost["seed"]
        path = folder / f"{seed}-{arm}.tsv"
        checked(digest(path.read_bytes()) == cost["sha256"], "changed replies")
        rows = read(path)
        checked(int(cost["batch"]) == len(chosen), "wrong batch size")
        restart = arm.startswith("restart-")
        widths, lengths = [], []
        for c, r, q in zip(chosen, rows, questions, strict=True):
            checked((c.pair, c.side) == (r["pair"], r["side"]), "unexpected case")
            validate_row(r, arm, maximum, q.get(arm))
            key = (seed, c.pair, c.side)
            length_key = ("on" if restart else arm, c.pair, c.side)
            checked(prompt_lengths.setdefault(length_key, int(r["prompt"])) == int(r["prompt"]),
                    "changed prompt length")
            if arm == "on":
                native_work[key] = int(r["work"]) - int(r["closed"]) - int(r["work_eos"])
            if restart:
                checked(int(r["work"]) == min(int(arm.split("-")[1]), native_work[key]),
                        "unexpected restart prefix")
            extra = int(r["work"]) + int(r["inserted"]) if restart else 0
            widths.append(int(r["prompt"]) + extra)
            lengths.append(int(r["answer"]) + (0 if restart else int(r["work"])))
            for policy in policies(arm, maximum):
                items.append(dict(model=label(meta), policy=policy.label, seed=seed, **score(c, r, policy)))
        checked(int(cost["width"]) == max(widths) and int(cost["steps"]) == max(lengths),
                "batch size or length mismatch")
        batches.append(dict(model=label(meta), **cost, input_tokens=sum(widths), sampled=sum(lengths),
                            padded_slots=len(rows) * max(lengths),
                            first_line=sum(first_line(c, r) for c, r in zip(chosen, rows, strict=True))))
    if chat:
        for c in chosen:
            checked(prompt_lengths["on", c.pair, c.side] + 4 == prompt_lengths["off", c.pair, c.side],
                    "unexpected template length difference")
    return meta, items, batches


def grouped(rows, *fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return groups


def summarize(rows):
    pairs, summaries, links = [], [], []
    for (model, policy, seed, pair), sides in grouped(rows, "model", "policy", "seed", "pair").items():
        a, b = sorted(sides, key=lambda r: r["side"])
        checked((a["side"], b["side"]) == ("a", "b") and a["metric"] == b["metric"],
                "duplicate side or metric mismatch")
        pairs.append(dict(model=model, policy=policy, seed=seed, pair=pair, metric=a["metric"],
                          expected="stay" if a["target"] == b["target"] else "change",
                          a=a["status"], b=b["status"], complete=a["complete"] * b["complete"],
                          both=a["correct"] * b["correct"], content_both=a["content"] * b["content"]))
    by_key = grouped(pairs, "model", "policy")
    for (model, policy), group in grouped(rows, "model", "policy").items():
        paired = by_key[model, policy]
        for (seed,), block in grouped(paired, "seed").items():
            lookup = {p["pair"]: p["both"] for p in block}
            for scenario in ("openings", "payment"):
                if "fact-" + scenario in lookup:
                    facts = lookup["fact-" + scenario]
                    consequences = lookup["correct-" + scenario]
                    links.append(dict(model=model, policy=policy, seed=seed, scenario=scenario,
                                      facts=facts, decisions=consequences, all_four=facts * consequences))
        for metric in ["all"] + sorted({r["metric"] for r in group}):
            subset = [r for r in group if metric in ("all", r["metric"])]
            matches = [p for p in paired if metric in ("all", p["metric"])]
            totals = {k: sum(r[k] for r in subset) for k in
                      ("complete", "correct", "content", "prompt", "work", "answer", "inserted")}
            states = {k: sum(r["status"] == k for r in subset) for k in
                      ("wrong", "format", "cut_answer", "no_answer", "invalid_final")}
            summaries.append(dict(model=model, policy=policy, metric=metric, n=len(subset),
                                  **totals, **states, pairs=len(matches),
                                  complete_pairs=sum(p["complete"] for p in matches),
                                  both=sum(p["both"] for p in matches),
                                  content_both=sum(p["content_both"] for p in matches)))
    return summaries, pairs, links


def contrasts(pairs):
    # Use exact seed and pair matches, preserving discordances and lost answers.
    for (model,), block in grouped(pairs, "model").items():
        groups = grouped(block, "policy")
        comparisons = []
        for mode in ("off", "on", "base"):
            totals = sorted(int(k[0].split("-")[-1]) for k in groups if k[0].startswith(mode + "/total-"))
            for n in totals:
                if mode == "on":
                    comparisons.append((f"off/total-{n}", f"on/total-{n}"))
                if n != totals[0]:
                    previous = totals[totals.index(n) - 1]
                    comparisons.append((f"{mode}/total-{previous}", f"{mode}/total-{n}"))
        for answer in (ANSWER, 160):
            conditions = sorted((k[0] for k in groups if k[0].startswith("on/work-")
                                 and k[0].endswith(f"/answer-{answer}")),
                                key=lambda k: int(k.split("/")[1].split("-")[1]))
            for target in conditions:
                comparisons.append((f"off/answer-{answer}", target))
                if target != conditions[0]:
                    comparisons.append((conditions[0], target))
        if ("on/total-160",) in groups:
            restarts = [f"restart-{n}/answer-{ANSWER}" for n in WORK]
            comparisons.extend((f"off/answer-{ANSWER}", name) for name in restarts)
            comparisons.append(tuple(restarts))
        for left, right in comparisons:
            a, b = [{(r["seed"], r["pair"]): r for r in groups[k,]} for k in (left, right)]
            checked(a.keys() == b.keys() and a, "incomplete comparison")
            yield dict(model=model, before=left, after=right, n=len(a),
                       gained=sum(a[k]["both"] < b[k]["both"] for k in a),
                       lost=sum(a[k]["both"] > b[k]["both"] for k in a),
                       gained_completion=sum(a[k]["complete"] < b[k]["complete"] for k in a),
                       lost_completion=sum(a[k]["complete"] > b[k]["complete"] for k in a),
                       both_complete=sum(a[k]["complete"] * b[k]["complete"] for k in a),
                       gained_among_complete=sum(a[k]["complete"] and a[k]["both"] < b[k]["both"] for k in a),
                       lost_among_complete=sum(b[k]["complete"] and a[k]["both"] > b[k]["both"] for k in a),
                       by_seed=" ".join(str(sum(b[k]["both"] - a[k]["both"] for k in a
                                                if k[0] == str(s))) for s in SEEDS))


def preferences(folder, run):
    """Score alternative likelihoods once, without duplicating them across seeds."""
    meta, = read(folder / "preference/run.tsv")
    path = folder / "preference/choices.tsv"
    expected = {k: run[k] for k in ("model", "repo", "revision", "suite", "weights", "manifest",
                                    "torch", "transformers", "dtype", "attention")}
    expected.update(choices=digest(path.read_bytes()), cases=run["reasoning_cases.py"])
    for field, name in (("score_source", "run_wealth.py"), ("source", "reasoning_preferences.py")):
        expected[field] = digest(Path(__file__).with_name(name).read_bytes())
    if run["run_reasoning.py"] == ORIGINAL_GENERATION:
        expected["source"] = ORIGINAL_SCORER
    checked(all(meta[k] == v for k, v in expected.items()), "incompatible likelihood run")
    rows = read(path)
    probes = alternatives(choose(meta["suite"]))
    for (case, foil), q, row in zip(probes, read(folder / "questions.tsv"), rows, strict=True):
        checked((case.pair, case.side, case.metric, case.target, foil, q["base"]) ==
                tuple(row[k] for k in ("pair", "side", "metric", "target", "foil", "input_sha256")),
                "alternative or prompt mismatch")
    for suffix in ("logp", "with_eos"):
        for (pair,), members in grouped(rows, "pair").items():
            margins = [float(r["target_" + suffix]) - float(r["foil_" + suffix]) for r in members]
            checked(len(margins) == 2 and all(map(isfinite, margins)), "invalid margins")
            yield dict(model=label(run), scoring=suffix, pair=pair, a_margin=margins[0],
                       b_margin=margins[1], wins=sum(x > 0 for x in margins),
                       ties=sum(x == 0 for x in margins), both=int(min(margins) > 0))


def report(folders, out):
    runs = [load(folder) for folder in folders]
    checked(len({label(m) for m, _, _ in runs}) == len(runs) and
            len({(m["suite"], m["total"], m["seeds"]) for m, _, _ in runs}) == 1,
            "duplicate model or incompatible grids")
    items = [row for _, rows, _ in runs for row in rows]
    summaries, pairs, links = summarize(items)
    files = dict(items=items, pairs=pairs, summary=summaries, corrections=links,
                 contrasts=list(contrasts(pairs)), batches=[b for _, _, data in runs for b in data])
    choices = [r for folder, (meta, _, _) in zip(folders, runs, strict=True)
               if (folder / "preference").exists() for r in preferences(folder, meta)]
    if choices:
        files["preferences"] = choices
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in files.items():
        write(out / (name + ".tsv"), rows)
    for r in summaries:
        if r["metric"] == "all":
            print(r["model"], r["policy"], f'complete {r["complete"]}/{r["n"]}',
                  f'correct {r["correct"]}/{r["n"]}', f'pairs {r["both"]}/{r["pairs"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.folders, args.out)
