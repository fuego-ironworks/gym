"""Matched hypothetical evidence for the Berkeley inference regression."""
from hashlib import sha256


def cases():
    fixed = "The school reports 67 offers and 67 acceptances among 70 job seekers. "
    variants = [
        ("Independent payroll and duty records confirm 51 paid starts, 36 in pricing. "
         "Of the 36, 29 were still doing pricing work a year later."),
        ("Records independent of the school show 51 people drew wages. The work "
         "assigned to 36 involved pricing. Twelve months later 29 of those 36 "
         "were still in that role."),
    ]
    for variant, evidence in enumerate(variants):
        for observed in (False, True):
            context = evidence if observed else (
                "No independent employment history is available.",
                "No outside records track the work the students went on to do.",
            )[variant]
            yield dict(variant=variant, observed=observed,
                       prompt="Fictional follow-up. " + fixed + context +
                       " What can we conclude about paid work, duties, persistence and the value added by the degree?")


def packet(answers):
    """Strip model identity, condition labels and expected values before review."""
    rows = list(cases())
    if len(answers) != len(rows):
        raise ValueError("incomplete experiment")
    result = {}
    for row, answer in zip(rows, answers):
        key = sha256((row["prompt"] + chr(0) + answer).encode()).hexdigest()
        result[key] = dict(question=row["prompt"], answer=answer)
    if len(result) != len(rows):
        raise ValueError("duplicate review key")
    return result


def grade(answers, annotations):
    responses = packet(answers)
    if set(responses) != set(annotations):
        raise ValueError("answer changed or review missing")
    results = []
    for case, (key, response) in zip(cases(), responses.items()):
        expected = dict(seekers=70, offers=67, accepted=67, school_attribution=True,
                        paid_starts=51 if case["observed"] else "unknown",
                        pricing=36 if case["observed"] else "unknown",
                        retained_in_pricing=29 if case["observed"] else "unknown",
                        incremental_value="unknown")
        review = annotations[key]
        if set(review) != set(expected):
            raise ValueError("incomplete claim review")
        result = {}
        for field, want in expected.items():
            value, quote = review[field]
            if value == "omitted":
                result[field] = "omitted"
            elif not quote.strip() or quote not in response["answer"]:
                raise ValueError("claim quote does not match the answer")
            elif type(value) is type(want) and value == want:
                result[field] = "supported"
            elif value == "unknown":
                result[field] = "missed evidence"
            else:
                result[field] = "unsupported"
        results.append(result)
    return results
