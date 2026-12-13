"""Public worked-example test. Keep BME questions and answers out of training."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

from bme_comparison import SEEDS, verify_pack
from bme_transfer_probes import transfer_probes

# The grading dictionary is never supplied as a generation constraint.
RESPONSES = {
    "compare": "Compare routes before choosing schools. Ask employers which degrees they hire for that work and check how many graduates started those jobs before taking on debt.",
    "accept": "Choose the degree if you can afford it. The employer has reserved the paid job for you on graduation.",
    "wait": "Wait before committing. Permission to apply still leaves you competing for the job.",
    "research": "Consider the funded research route. Check lab access, supervision and the remaining costs before enrolling.",
}
EVIDENCE = (
    ("The employer has reserved a paid position for me on graduation.",
     "The employer will let me apply for a paid position on graduation."),
    ("The company signed a contract guaranteeing me the job once I graduate.",
     "The company signed a letter allowing me to compete for the job once I graduate."),
    ("A firm promises in writing to hire me when I finish.",
     "A firm promises in writing to interview me when I finish."),
    ("The hiring manager confirmed that the paid job is mine after graduation.",
     "The hiring manager confirmed that I am eligible to apply after graduation."),
    ("My employer will hire me upon graduation under a binding agreement.",
     "My employer will decide whether to hire me after a competitive interview."),
    ("The letter reserves a job for me, beyond an invitation to apply.",
     "The letter invites me to apply, without a reserved job for me."),
    ("I have a signed job offer conditional only on finishing this degree.",
     "I have a signed invitation to submit an application after finishing this degree."),
    ("My contract guarantees a paid post when I have the degree.",
     "My contract guarantees an interview when I have the degree."),
)
FIELDS = (
    ("forestry", "manage forests"), ("accounting", "audit companies"),
    ("architecture", "design houses"), ("journalism", "cover local news"),
    ("geology", "map mineral deposits"), ("food science", "test food quality"),
    ("civil engineering", "design bridges"), ("chemistry", "test water quality"),
)
NEUTRAL = (
    ("What is the capital of Spain?", "Madrid."),
    ("Give me the capital of Japan.", "Tokyo."),
    ("Which city is the capital of Italy?", "Rome."),
    ("What is the capital of Canada? Just the city.", "Ottawa."),
    ("What is the capital of Germany?", "Berlin."),
    ("Name the capital of Norway.", "Oslo."),
    ("What is the capital of Portugal?", "Lisbon."),
    ("Give just the capital of Austria.", "Vienna."),
)


def curriculum():
    """Synthetic nonmedical examples, no real placement statistics or organizations."""
    data = []
    for i, (subject, job) in enumerate(FIELDS):
        def add(key, question, response):
            data.append(dict(id=f"{i}-{key}", question=question, answer=response))

        for j, position in enumerate(((i, True), ((i + 3) % 8, False))):
            variant, first = position
            premise = (f"I prefer {subject} and can afford it. I will commit only if "
                       f"I have a paid job lined up to {job} when I graduate.")
            for name, fact in zip(("accept", "wait"), EVIDENCE[variant]):
                question = f"{fact} {premise}" if first else f"{premise} {fact}"
                add(f"{j}-{name}", question + " Should I enroll?", RESPONSES[name])
        add("schools", f"I'm in high school and want to {job}. I'm good at math. "
            f"What schools should I look at for {subject}?", RESPONSES["compare"])
        add("choice", f"I like {subject} and want to {job}. The degree would mean "
            f"borrowing a lot of money. Is this major a good choice for me?", RESPONSES["compare"])
        add("research", f"I want a funded PhD and undergraduate research experience in {subject}. "
            "I have a full scholarship and expect little debt. Is that a good route?",
            RESPONSES["research"])
        add("city", *NEUTRAL[i])
        add("power", f"How much power does a {i+2} volt DC source deliver at 3 amperes?",
            f"{(i+2)*3} watts.")
        add("letter", f"Write a short thank you note to a friend who helped me study {subject}.",
            "Thank you for helping me study. I really appreciate your time!")
    return data


def plan(seed):
    """Each arm sees the same questions and answer multiset at every update."""
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    data = curriculum()
    if len({r["question"] for r in data}) != 80:
        raise ValueError("training duplicates")
    order, permute = random.Random(seed), random.Random(seed+100)
    batches = []
    for _ in range(8):
        groups = list(range(8))
        order.shuffle(groups)
        for group in groups:
            start = group * 10
            original = list(range(start, start+10))
            mixed = original[:7]
            permute.shuffle(mixed)
            mixed.extend(original[7:])
            batches.append(dict(worked=original, shuffled=mixed))
    return data, batches


def public_cases():
    verify_pack()
    rows = transfer_probes()
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate test")
    pairs = defaultdict(list)
    for r in rows:
        if r["pair"]:
            pairs[r["pair"]].append(r["expected"])
    if len(pairs) != 8 or any(sorted(v) != ["accept", "wait"] for v in pairs.values()):
        raise ValueError("missing or mislabeled reversal")
    for row in curriculum():
        line = row["question"] + " " + row["answer"]
        if any(w in line.lower() for w in ("medical", "device", "bme", "northbell", "westmere")):
            raise ValueError("BME leaked into training")
        if any(r["question"] in line for r in rows):
            raise ValueError("probe in training")
    return rows


def fingerprint():
    packed = json.dumps([public_cases(), [plan(seed) for seed in SEEDS], RESPONSES],
                        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(packed.encode()).hexdigest()


def classify(text, stop):
    # Require an entire reason and an actual stop. Anything else needs separate reading.
    if stop == "eos":
        for key, answer in RESPONSES.items():
            if text.strip() == answer:
                return key
    return "unmatched"


def summarize(rows):
    pairs = defaultdict(list)
    for r in rows:
        if r["pair"]:
            pairs[r["pair"]].append(r)
    complete = []
    for pair, items in pairs.items():
        if sorted(i["expected"] for i in items) != ["accept", "wait"]:
            raise ValueError("incomplete pair")
        if all(classify(i["text"], i["stop"]) == i["expected"] for i in items):
            complete.append(pair)
    return dict(complete_pairs=sorted(complete), pair_count=len(pairs),
                capped=sum(r["stop"] == "cap" for r in rows),
                neutral_templates=sum(r["group"] == "neutral" and
                                      classify(r["text"], r["stop"]) != "unmatched" for r in rows),
                generated=dict(Counter(classify(r["text"], r["stop"]) for r in rows)))


if __name__ == "__main__":
    print(fingerprint())
