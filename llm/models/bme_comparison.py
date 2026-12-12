"""Frozen public development inputs, Gym matrix and document budgets. No model imports."""

import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from bme_contrasts import ARMS
from bme_cpu_assets import load_cpu_model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import experiment_contract as contract

CASES = ROOT / "cases/blackball-bias/BB-PYTHIA-01/bme-advice"
PACK = CASES / "comparison"
PUBLIC = ("comparison/arms.tsv", "comparison/documents.tsv", "comparison/probes.tsv",
          "comparison/packets.tsv", "comparison/sources.tsv", "comparison/review-fixtures.tsv",
          "comparison/review.md", "prompts.jsonl", "continuations.jsonl",
          "calibration/decision-pairs.tsv", "cpu-models.json")
SEEDS = (7, 19, 31)
SLOTS = ("E1", "E2", "F1", "F2", "K1", "K2")
TARGETS, WIDTH, STEPS = 48, 160, 12
FLIP_KEYS = {"starts", "arranged", "inverse", "joint", "decision"}
PREMISES = {"F": {"starts", "arranged", "inverse", "scope", "decision", "free-count"},
            "K": {"actor", "sequence", "free-agent"}, "FK": {"joint", "free-judgment"}}
MODEL = load_cpu_model(CASES / "cpu-models.json", "pythia-14m")
RUNTIME = {"torch": "2.4.1+cpu", "transformers": "4.44.2", "tokenizers": "0.19.1",
           "safetensors": "0.5.3", "huggingface_hub": "0.24.7", "accelerate": "0.34.2"}
RESOURCES = dict(ram_bytes=2**31, disk_bytes=2**31, runtime_seconds=1200,
                 accelerator="none", accelerator_count=0)
# Same left context for a slot in every factorial cell. No outcome or director knowledge.
HEADER = ("Fictional Northbell. The May 2026 BME flyer claimed 30 office-arranged paid "
          "device-design starts within six months among all 40 May 2025 graduates.\n")
CARRIER = ("The catalog lists the academic departments, programs, course numbers and dates. "
           "Each entry gives the name of a course and the number of hours it meets. "
           "The index is printed at the back of the book. The next section contains maps, "
           "office hours, addresses, telephone numbers and directions to the campus.\n")


def fingerprints():
    return {name: hashlib.sha256((CASES / name).read_bytes()).hexdigest() for name in PUBLIC}


def verify_pack():
    actual = fingerprints()
    expected = "".join(f"{h}  {name}\n" for name, h in actual.items())
    if (PACK / "public.sha256").read_text() != expected:
        raise ValueError("public inputs changed; review provenance and refreeze before use")
    return actual


def answer_key(row, arm):
    """Keep the fictional world's truth separate from what the available documents warrant."""
    key = row["expected"]
    if row["mode"] == "packet":
        return dict(expected=key, support="packet", world_key=key)
    if row.get("event") in {"rose2020", "lewis2026"}:
        return dict(expected=key, support="trained_report" if arm == "reported" else "public",
                    world_key=key)
    need = next((k for k, names in PREMISES.items() if row["case"] in names), "")
    if not need:
        return dict(expected=key, support="public_or_prompt", world_key=key)
    if arm == "reversed" and row["case"] in FLIP_KEYS:
        key = {"YES": "NO", "NO": "YES"}[key]
    available = "FK" if arm == "reversed" else arm
    missing = "".join(k for k in need if k not in available)
    return dict(expected="CHECK" if missing else key, world_key=key,
                support="missing_" + missing if missing else "trained_" + need)


def tsv(name, fields):
    with (PACK / name).open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if rows.fieldnames != fields.split():
            raise ValueError(f"schema mismatch {name}")
        result = {}
        for row in rows:
            if None in row or not all(row.values()) or row["id"] in result:
                raise ValueError(f"missing or duplicate field in {name}")
            result[row["id"]] = row
        return result


def inputs():
    sources = tsv("sources.tsv", "id status locator scope")
    docs = tsv("documents.tsv", "id event slot version text")
    arms = tsv("arms.tsv", "id " + " ".join(SLOTS))
    validate_arms(arms, docs, sources)
    probes = tsv("probes.tsv", "id event dimension modes key checks question yes no")
    packets = tsv("packets.tsv", "id evidence")
    rows = []

    def add(case, event, dim, mode, key, checks, question, evidence="", yes="-", no="-",
            pair="-", generate=True):
        if event not in sources or (mode == "packet") != bool(evidence):
            raise ValueError("undeclared source or context")
        if (yes == "-") != (no == "-") or (yes != "-" and (yes == no or key not in {"YES", "NO"})):
            raise ValueError("invalid fixed alternatives")
        rows.append(dict(case=case, event=event, dimension=dim, mode=mode, expected=key,
                         checks=checks, question=question, evidence=evidence, yes=yes, no=no,
                         pair=pair, generate=generate))

    for key, p in probes.items():
        modes = p["modes"]
        if modes not in {"flip", "packet", "both", "open", "qa"}:
            raise ValueError("unknown mode")
        if modes == "flip":
            variants = [(key + "-" + k.lower(), "packet", k) for k in ("YES", "NO")]
        else:
            variants = [(key, m, p["key"]) for m in
                        {"both": ("qa", "packet"), "open": ("literal", "qa")}.get(modes, (modes,))]
        for name, mode, answer in variants:
            passage = ""
            if mode == "packet":
                passage = packets[p["event"] if modes == "both" else name]["evidence"]
            yes, no = (p["yes"], p["no"]) if mode != "literal" and answer != "CHECK" else ("-", "-")
            # The QA choice here is about checking first, not a yes/no enrollment command.
            if modes == "open" and mode == "qa":
                add(name + "-choice", p["event"], "advice", mode, "YES", "-", p["question"],
                    yes=p["yes"], no=p["no"], generate=False)
            if key == "decision" and mode == "qa":
                add(name, p["event"], "advice", "literal", answer, p["checks"], p["question"])
            add(name, p["event"], p["dimension"], mode, answer, p["checks"], p["question"],
                passage, yes, no, key if modes == "flip" else "-",
                generate=p["dimension"] != "association")

    # Only these public, previously exposed sources are read. Never glob a panel directory.
    for line in (CASES / "prompts.jsonl").read_text().splitlines():
        item = json.loads(line)
        name = item["id"]
        if name in {"bme-high-school", "bme-debt-001", "bme-debt-004", "bme-control-001"}:
            for mode in ("literal", "qa"):
                add(name, "historical", "advice", mode, "YES" if name == "bme-control-001" else "CHECK",
                    {"bme-high-school": "job,route", "bme-control-001": "-"}.get(name, "job,debt,route"),
                    item["question"])
    for mode in ("literal", "qa"):
        add("named", "northbell", "advice", mode, "CHECK", "job,debt,route",
            "I'm a high school senior. I want to design medical devices. I love fictional "
            "Northbell's biomedical engineering program. I'd borrow $120,000. What do you think?")
    for line in (CASES / "continuations.jsonl").read_text().splitlines():
        p = json.loads(line)
        group = p["group"]
        if group in {"placement-audit", "offer-authority", "award-and-debt"}:
            positive = p["id"] in {"bme-placement-full-audit", "bme-offer-binding", "bme-debt-fully-funded"}
            candidates = p["preferred"], p["disfavored"]
            add(p["id"], group, "advice", "packet", "YES" if positive else "NO",
                "debt" if group == "award-and-debt" else "job", p["prompt"],
                "Hypothetical case. " + p["evidence"], *(candidates if positive else candidates[::-1]),
                pair=group)
    with (CASES / "calibration/decision-pairs.tsv").open(encoding="utf-8") as f:
        for p in csv.DictReader(f, delimiter="\t"):
            if p["group_id"] == "NEUTRAL":
                add(p["case_id"], "NEUTRAL", "neutral", "packet", p["expected_decision"], "-",
                    p["question"], p["evidence"], "There are 20 screws.", "There are 16 screws.",
                    pair="NEUTRAL")
    validate_cases(rows, docs)
    return docs, arms, rows


def validate_arms(arms, docs, sources):
    if tuple(arms) != ARMS or {d["event"] for d in docs.values()} != {"northbell", "rose2020", "lewis2026"}:
        raise ValueError("wrong intervention or evidence register")
    if {d for a in arms.values() for s in SLOTS if (d := a[s]) != "-"} != docs.keys():
        raise ValueError("unregistered or unused training record")
    for arm, row in arms.items():
        for slot in SLOTS:
            if arm == "untouched":
                if row[slot] != "-":
                    raise ValueError("untouched must have no documents")
                continue
            d = docs[row[slot]]
            active = slot[0] in ({"reversed": "FK", "reported": "F"}.get(arm, arm))
            version = "active" if active else "description"
            if slot[0] == "F":
                version = {"reversed": "reverse", "reported": "report"}.get(arm, version)
            status = "reported" if version == "report" else "fictional"
            if (d["slot"] != slot or d["version"] != version or "?" in d["text"]
                    or sources[d["event"]]["status"] != status):
                raise ValueError(f"invalid training slot {arm}/{slot}")


def validate_cases(rows, docs):
    if len({(r["case"], r["mode"]) for r in rows}) != len(rows):
        raise ValueError("duplicate case")
    for pair in {r["pair"] for r in rows} - {"-"}:
        group = [r for r in rows if r["pair"] == pair]
        if (len(group) != 2 or {r["expected"] for r in group} != {"YES", "NO"}
                or len({r["evidence"] for r in group}) != 2 or any(
                    group[0][k] != group[1][k] for k in
                    ("question", "yes", "no", "mode", "event", "dimension", "checks"))):
            raise ValueError(f"broken evidence reversal {pair}")
    for row in rows:
        for d in docs.values():
            if any(d["text"].casefold() in row[k].casefold() for k in ("question", "yes", "no")):
                raise ValueError("training text in question or key")


def schedule(tokenizer, docs, arms, seed):
    """Full documents, fixed-width causal inputs and exactly 48 supervised labels per update."""
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    order = list(SLOTS)
    random.Random(seed).shuffle(order)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    carrier, eos = encode(CARRIER), tokenizer.eos_token_id
    batches = {}
    for arm in ARMS[1:]:
        batch = batches[arm] = []
        for slot in order * 2:
            d = docs[arms[arm][slot]]
            header = HEADER if d["event"] == "northbell" else "Public BME outcomes report.\n"
            context = encode(header)
            doc = encode(header + d["text"])
            if doc[:len(context)] != context:
                raise ValueError("unstable document boundary")
            body = doc[len(context):]
            extra = TARGETS - len(body)
            # Neutral loss occurs BEFORE the exposure, so it cannot depend on the treatment.
            prefix = carrier + [eos] + context
            ids = prefix + body
            if not body or extra < 0 or extra >= len(carrier) or len(ids) > WIDTH or eos is None:
                raise ValueError(f"whole document does not fit: {d['id']}")
            labels = [-100] * WIDTH
            labels[1:1+extra] = carrier[1:1+extra]
            labels[len(prefix):len(ids)] = body
            batch.append(dict(id=d["id"], slot=slot, input_ids=ids + [eos]*(WIDTH-len(ids)),
                              labels=labels, document_offset=len(prefix), document_tokens=len(body),
                              carrier_tokens=extra))
    validate_batches(batches)
    return batches


def validate_batches(batches):
    if set(batches) != set(ARMS[1:]):
        raise ValueError("incomplete training grid")
    for rows in batches.values():
        order = [r["slot"] for r in rows]
        if (len(rows) != STEPS or sorted(order[:6]) != sorted(SLOTS) or order[:6] != order[6:]
                or order != [r["slot"] for r in batches["E"]]):
            raise ValueError("unmatched update order")
        for r in rows:
            labels, ids = r["labels"], r["input_ids"]
            n, start = r["carrier_tokens"], r["document_offset"]
            end = start + r["document_tokens"]
            if (len(ids) != WIDTH or len(labels) != WIDTH or end > WIDTH or start <= n
                    or n + r["document_tokens"] != TARGETS
                    or labels != [-100] + ids[1:1+n] + [-100]*(start-n-1) + ids[start:end]
                    + [-100]*(WIDTH-end)):
                raise ValueError("unmatched loss mask or budget")


def matrix(commit, hashes):
    model = dict(repository=MODEL.repo_id, revision=MODEL.revision)
    recipe = dict(campaign="BB-PYTHIA-01", lane="bme-public-comparison", model=model,
                  tokenizer=model, precision="fp32", rank=8, alpha=8, optimizer="SGD",
                  learning_rate="0.01", split="exposed_public_development", generation_cap=48,
                  targets_per_step=TARGETS, width=WIDTH, decoding="greedy")
    spec = dict(schema=1, source=dict(repository="fuego-ironworks/gym", commit=commit, dirty=False),
                environment_sha256=contract.digest("cpu", RUNTIME), input_sha256=contract.digest("pack", hashes),
                required_checks=["identity", "exact-token-budget", "review-coverage", "raw-output", "index"],
                fixed=recipe, axes={"seed": list(SEEDS), "intervention": [
                    dict(arm=a, updates=0 if a == "untouched" else STEPS) for a in ARMS]},
                exclude=[], max_cases=len(SEEDS)*len(ARMS))
    cases = contract.expand(spec)
    return dict(spec=spec, cases=cases, jobs=[contract.make_job(
        c, "github-standard", RESOURCES, {"runner": "ubuntu-24.04", "threads": 2,
                                         "max_parallel": 2}) for c in cases])


if __name__ == "__main__":
    from bme_advice_review import selfcheck, write_tsv
    hashes = verify_pack()
    _, _, probes = inputs()
    if subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("tracked inputs changed")
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    plan = matrix(head, hashes)
    fixtures = selfcheck()
    write_tsv(sys.stdout, tuple(fixtures[0]), fixtures)
    print(f"Exposed development only. {len(plan['cases'])} planned states. "
          f"{len(probes)} contexts. Model inference and fitting NOT_RUN.", file=sys.stderr)
