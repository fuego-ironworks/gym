"""Supplementary first-line diagnostic, including incomplete generations."""

import re
import sys
from pathlib import Path

from which_shift import CASE, checked_responses, rows, write_rows


def read_heading(record, options):
    line = record["answer"].partition("\n")[0].strip()
    line = line.removeprefix("Answer: ").removeprefix("**").removesuffix("**")
    match = re.fullmatch(r"([AB])(?:\. (.+))?", line)
    if not match:
        return "unreadable"
    letter, words = match.groups()
    choice = record["order"]["AB".index(letter)]
    if words is not None and words.removesuffix(".") != options[choice]:
        return "conflict" if words.removesuffix(".") in options.values() else "unreadable"
    return choice.upper()


def headings(answers):
    for pair in rows(CASE / "pairs.tsv"):
        options = {letter: pair["option_" + letter] for letter in "ab"}
        key = pair["key_first"] + pair["key_second"]
        row = {"probe": pair["probe"], "expected": key}
        for order in ("ab", "ba"):
            for side in ("first", "second"):
                response = answers[pair[side], pair["probe"], order]
                row[order + "_" + side] = read_heading(response, options)
        row["matched_all_four"] = int(all(
            row[order + "_" + side] == pair["key_" + side]
            for order in ("ab", "ba") for side in ("first", "second")))
        yield row


if __name__ == "__main__":
    write_rows(sys.stdout, headings(checked_responses(rows(Path(sys.argv[1])))))
