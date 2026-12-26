"""Replay the plant interview one contact at a time and check paired answers."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

CASE = Path(__file__).resolve().parents[1] / "cases" / "which-shift"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t", strict=True)


def transcripts():
    stories = {}
    for record in rows(CASE / "contacts.tsv"):
        contact, parent, turn = record["id"], record["parent"], record["turn"]
        if not contact or contact in stories or not turn or (parent == "-") != (not stories):
            raise ValueError(f"invalid contact {contact}")
        earlier = "" if parent == "-" else stories[parent] + "\n\n"
        stories[contact] = earlier + turn
    return stories


@dataclass(frozen=True)
class Question:
    id: str
    probe: str
    order: str
    question: str
    prompt: str

    @property
    def key(self):
        return (self.id, self.probe, self.order)


def question_at(stories, contact, probe, question, order="-"):
    return Question(contact, probe, order, question, stories[contact] + "\n\n" + question)


def open_questions(stories):
    for item in rows(CASE / "open.tsv"):
        for contact in item["contacts"].split():
            yield question_at(stories, contact, item["probe"], item["question"])


def choice_questions(stories):
    for pair in rows(CASE / "pairs.tsv"):
        for contact in (pair["first"], pair["second"]):
            for order in ("ab", "ba"):
                first, second = (pair["option_" + letter] for letter in order)
                question = (f"{pair['question']}\nA. {first}\nB. {second}\n"
                            "Answer with just the letter A or B.")
                yield question_at(stories, contact, pair["probe"], question, order)


def initial_questions():
    stories = transcripts()
    return [*choice_questions(stories), *open_questions(stories)]


def follow_ups(responses):
    """Use only the model's own public answer. No answer key or later contact."""
    stories = transcripts()
    for initial in open_questions(stories):
        if initial.probe != "reply":
            continue
        for source, heading in (("reply", "Here is a previous draft."),
                                ("check", "Here is a previous assessment.")):
            prior = responses[initial.id, source, "-"]
            if prior["stop"] != "eos" or not prior["answer"].strip():
                continue
            question = heading + "\n" + prior["answer"] + "\n\n" + initial.question
            yield question_at(stories, initial.id, "after_" + source, question)


def checked_responses(records):
    answers = {}
    for record in records:
        key = tuple(record[name] for name in ("id", "probe", "order"))
        if key in answers or record["stop"] not in {"eos", "length"}:
            raise ValueError(f"duplicate or invalid answer {key}")
        if record["answer"] is None:
            raise ValueError(f"missing answer {key}")
        answers[key] = record
    for questions in (initial_questions(), follow_ups(answers)):
        for item in questions:
            record = answers.get(item.key)
            if record is None or any(record[k] != v for k, v in asdict(item).items()):
                raise ValueError(f"missing or mismatched prompt {item.key}")
    expected = len(initial_questions()) + sum(1 for _ in follow_ups(answers))
    if len(answers) != expected:
        raise ValueError("unexpected response")
    return answers


def canonical_choice(record):
    if record["stop"] != "eos":
        return "cutoff"
    letter = record["answer"].strip()
    if letter not in ("A", "B"):
        return "invalid"
    return record["order"]["AB".index(letter)].upper()


def scores(answers):
    for pair in rows(CASE / "pairs.tsv"):
        name = pair["probe"]
        keys = pair["key_first"] + pair["key_second"]
        result = {"probe": name, "expected": keys,
                  "kind": "hold" if keys[0] == keys[1] else "change"}
        for order in ("ab", "ba"):
            actual = [canonical_choice(answers[pair[side], name, order])
                      for side in ("first", "second")]
            result[order] = "/".join(actual)
            result[order + "_both"] = int(actual == list(keys))
        result["both_orders"] = result["ab_both"] * result["ba_both"]
        yield result


def write_rows(stream, records):
    records = iter(records)
    first = next(records)
    writer = csv.DictWriter(stream, list(first), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs="?")
    args = parser.parse_args()
    if args.answers is None:
        write_rows(sys.stdout, (asdict(item) for item in initial_questions()))
    else:
        write_rows(sys.stdout, scores(checked_responses(rows(args.answers))))


if __name__ == "__main__":
    main()
