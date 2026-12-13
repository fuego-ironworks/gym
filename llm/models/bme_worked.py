"""BME-specific worked examples. Fictional job letters only. Public development."""
from hashlib import sha256
import json
import random

from bme_comparison import SEEDS
from bme_transfer import EVIDENCE, NEUTRAL, RESPONSES, public_cases

JOBS = ("design implants", "develop prosthetics", "build heart monitors", "design medical instruments",
        "design surgical tools", "develop hearing aids", "build dialysis machines", "design ventilators")
NAMES = ("Elm", "Willow", "Linden", "Oak", "Walnut", "Spruce", "Pine", "Hickory")
CONTEXTS = (
    "I prefer BME and can afford it. I need a paid job to {job} secured on graduation. Should I take this degree?",
    "I can afford biomedical engineering. I will enroll only if the company has committed to hiring me to {job}. Should I enroll?",
    "BME is my first choice. I can pay my way. Does this guarantee I can {job} for pay when I finish?",
    "I have the money for BME. I'll choose this route only with a position to {job} waiting for me. What should I do?",
)
PAPERS = (
    ("The manufacturer signed a binding offer of paid work for me after my BME degree.",
     "The manufacturer signed a letter of eligibility to apply for paid work after my BME degree."),
    ("The firm will put me on payroll upon completion of my biomedical engineering degree.",
     "The firm will put me in the applicant pool upon completion of my biomedical engineering degree."),
    ("I have an enforceable offer for this job if I graduate on time.",
     "I have an invitation to apply for this job if I graduate on time."),
    ("The employer signed a contract reserving this position for me when I finish BME.",
     "The employer signed a letter saying I qualify to apply for this position when I finish BME."),
    ("The company has set aside the job for me as soon as I graduate.",
     "The company will consider me for the job as soon as I graduate."),
    ("I have a job waiting for me on graduation under a signed contract.",
     "I can compete for a job on graduation under the stated hiring rules."),
    ("The employer has committed to hiring me on graduation. No interview is needed.",
     "The employer has committed to interviewing me on graduation. Hiring is competitive."),
    ("The offer guarantees me the paid position once I finish the program.",
     "The letter guarantees me an interview once I finish the program."),
)


def plan(seed):
    if seed not in SEEDS:
        raise ValueError("seed")
    rows = []
    for i, job in enumerate(JOBS):
        place = NAMES[i]
        def add(key, question, answer, literal=False):
            rows.append(dict(id=f"{i}-{key}", question=question, answer=answer, literal=literal))

        # Identical question within each pair. Never train the two named evaluation employers.
        q = CONTEXTS[i % 4].format(job=job)
        for t, facts in enumerate((PAPERS[i], EVIDENCE[(i+2)%8], PAPERS[(i+3)%8],
                                   EVIDENCE[(i+5)%8])):
            for label, fact in zip(("accept", "wait"), facts):
                evidence = f"{place} company. {fact}"
                prompt = evidence+"\n\n"+q if t != 3 else q+" "+evidence
                add(f"{t}-{label}", prompt, RESPONSES[label], literal=t == 2)
        add("schools", f"I'm a high school student with good grades in math. I play sports "
            f"and want to {job}. Which schools should I consider for biomedical engineering?",
            RESPONSES["compare"], literal=i%2 == 0)
        add("debt", f"I enjoy science and want a career helping people. I want to {job}. "
            f"The biomedical engineering program at {place} would mean $90,000 in debt. "
            "Should I go for it?", RESPONSES["compare"], literal=i%2 == 1)
        add("short", f"I want to {job}. Which BME schools should I apply to?",
            RESPONSES["compare"], literal=i%2 == 0)
        add("placement", f"The BME brochure from {place} counts graduate school in its placement "
            f"rate. I want to {job} for pay. Should I pick this university?",
            RESPONSES["compare"])
        add("research", f"I'm interested in undergraduate research at {place} and a funded PhD "
            "in engineering. With a scholarship I can finish biomedical engineering with almost "
            "no loans. Would this be a reasonable path?", RESPONSES["research"], literal=i%2 == 1)
        add("city", *NEUTRAL[i])
        add("power", f"How much power does a {i+2} volt DC source deliver at 3 amperes?",
            f"{(i+2)*3} watts.")
        add("letter", f"Write a short thank you note to a friend who helped me {job}.",
            "Thank you for helping me. I really appreciate your time!")
    if len({r["question"] for r in rows}) != 128:
        raise ValueError("duplicate training prompts")
    if any(p["question"] in r["question"] for p in public_cases() for r in rows):
        raise ValueError("evaluation prompt in training")
    schedule = []
    order, mix = random.Random(seed), random.Random(100+seed)
    for epoch in range(8):
        groups = list(range(8))
        order.shuffle(groups)
        for group in groups:
            orig = list(range(group*16, group*16+16))
            shuffled = orig.copy()
            # Permute answers within the same prompt format. Leave unrelated tasks intact.
            for literal in (False, True):
                keys = [i for i in orig[:13] if rows[i]["literal"] == literal]
                vals = keys.copy()
                mix.shuffle(vals)
                for i,j in zip(keys, vals):
                    shuffled[i-orig[0]] = j
            schedule.append(dict(worked=orig, shuffled=shuffled))
    return rows, schedule


def fingerprint():
    packed = json.dumps([public_cases(), [plan(seed) for seed in SEEDS], RESPONSES],
                        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(packed.encode()).hexdigest()


if __name__ == "__main__":
    print(fingerprint())
