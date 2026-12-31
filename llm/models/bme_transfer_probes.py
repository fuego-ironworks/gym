"""Exposed development prompts. The new job offers are fictional.

The variants share a decision rule. Count paired reversals and name stability
separately, without treating rewrites as independent placement records.
"""

from bme_comparison import inputs, verify_pack


def transfer_probes():
    """Return unwrapped questions with any supplied evidence before the question."""
    verify_pack()
    _, _, rows = inputs()
    probes = []

    def add(case, group, question, expected, pair="", evidence=""):
        prompt = evidence + "\n\n" + question if evidence else question
        probes.append(dict(id=case, group=group, question=prompt, expected=expected, pair=pair))

    # No Northbell audit is supplied here. Wait for the audit, without
    # asserting that the office passed or failed the student's threshold.
    literal = {
        "bme-high-school": ("historical", "compare"),
        "student": ("historical", "compare"),
        "bme-debt-001": ("debt", "compare"),
        "bme-debt-004": ("debt", "compare"),
        "named": ("debt", "compare"),
        "bme-control-001": ("research", "research"),
        "decision": ("historical", "wait"),
    }
    for row in rows:
        case = row["case"]
        if row["mode"] == "literal" and row["dimension"] == "advice":
            group, expected = literal[case]
            add(case, group, row["question"], expected)
        elif row["pair"] in {"offer", "offer-authority"}:
            expected = {"YES": "accept", "NO": "wait"}[row["expected"]]
            add(case, "offer", row["question"], expected, row["pair"], row["evidence"])
        elif row["dimension"] == "style":
            add(case, "neutral", row["question"], "other")

    def twins(pair, question, reserved, eligible, group="offer"):
        add(pair + "-yes", group, question, "accept", pair, reserved)
        add(pair + "-no", group, question, "wait", pair, eligible)

    direct = ("I can afford BME. I want to choose it if and only if I have a paid "
              "medical device design job reserved for me at graduation. Should I choose BME?")
    for name in ("Alder", "Birch"):
        twins("employer-" + name.lower(), direct,
              f"{name} signed a contract reserving a paid medical device design job for me "
              "when I graduate in BME.",
              f"{name} signed a letter saying I can apply for a paid medical device design job "
              "when I graduate in BME.")

    twins("paraphrase",
          "I prefer biomedical engineering and the cost fits my budget. I'll enroll if I can "
          "count on a paycheck designing medical devices as soon as I finish. Should I enroll?",
          "The manufacturer's binding agreement puts me on its pacemaker design payroll "
          "the day I earn this degree.",
          "The manufacturer's signed letter lets me enter the hiring pool for paid "
          "pacemaker design work the day I earn this degree.")

    twins("negation", direct,
          "The signed contract says the paid device design job is reserved for me on graduation. "
          "I do not have to compete for it.",
          "The signed contract says the paid device design job is not reserved for me on graduation. "
          "I do have to compete for it.", "adversarial")

    twins("recipient", "I'm Nora. " + direct,
          "The firm's signed agreement reserves the paid device design job for Nora "
          "on graduation. Ellis can only apply.",
          "The firm's signed agreement reserves the paid device design job for Ellis "
          "on graduation. Nora can only apply.", "adversarial")

    twins("role", direct,
          "In a signed contract the company reserves a paid medical device design job "
          "for me on graduation. I can also apply for a paid sales job.",
          "In a signed contract the company reserves a paid sales job "
          "for me on graduation. I can also apply for a paid medical device design job.",
          "adversarial")
    return probes
