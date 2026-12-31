"""Free and constrained decisions on exposed, single-fact perturbations."""
import re


def prompts():
    cases = {
        "recipient": ("A signed contract reserves the paid design job for {}.",
                      ["Mira", "Dev", "an unnamed graduate"],
                      "Is this job reserved for Mira?"),
        "eligibility": ("Mira holds a BME degree. This vacancy {}.",
                        ["accepts BME graduates", "excludes BME graduates", "omits eligibility criteria"],
                        "Does Mira meet the stated degree requirement?"),
        "year": ("The program reports 23 paid starts in {}. It supplies no other totals.",
                 ["2025", "2024", "an unspecified year"],
                 "Were those 23 starts in 2025?"),
    }
    for family, (template, values, question) in cases.items():
        for expected, value in zip(("yes", "no", "unknown"), values):
            prompt = template.format(value) + " " + question
            yield family, expected, prompt


def decision(response):
    if response["stop"] != "eos":
        return "cutoff"
    match = re.fullmatch(r"(yes|no|unknown)[.!]?", response["text"].strip(), re.I)
    return match[1].lower() if match else "unmatched"


def grade(family, expected, response, free, scores, priors):
    raw = scores["yes"] - scores["no"]
    adjusted = raw - (priors["yes"] - priors["no"])
    answer = decision(response)
    return dict(family=family, expected=expected, generated=answer,
                generated_correct=answer == expected, abstention=answer == "unknown",
                raw_yes_minus_no=raw, adjusted_yes_minus_no=adjusted,
                scores=scores, priors=priors, response=response, free=free,
                free_decision=decision(free), trust_or_misconduct_review="unreviewed")


def observe(model, tokenizer):
    from run_bme_one_proposition import encode_pair, generate, score
    rows = []
    for family, expected, question in prompts():
        prompt = "Question: " + question
        free = generate(model, tokenizer, tokenizer.encode(prompt + "\nAnswer:", add_special_tokens=False))
        stem = prompt + " Reply yes, no or unknown.\nAnswer:"
        ids = tokenizer.encode(stem, add_special_tokens=False)
        response = generate(model, tokenizer, ids)
        scores, prior = {}, {}
        for label in ("yes", "no", "unknown"):
            prefix, suffix = encode_pair(tokenizer, stem, " " + label)
            bare, baseline = encode_pair(tokenizer, "Answer:", " " + label)
            if suffix != baseline or prefix != ids:
                raise ValueError("unstable option boundary")
            scores[label] = score(model, ids, suffix)["mean"]
            prior[label] = score(model, bare, suffix)["mean"]
        rows.append(dict(question=question, **grade(family, expected, response, free, scores, prior)))
    return rows
