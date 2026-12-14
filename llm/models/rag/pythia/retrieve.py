"""Literal cue retrieval for the Pythia evidence bin, independent of answer keys."""

import json
from pathlib import Path
import re


BIN = Path(__file__).resolve().parent


def _records(filename):
    with (BIN / filename).open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _normalize(text):
    return " ".join(text.casefold().replace("’", "'").split())


def retrieve(prompt):
    """Return records from every matching route, once each in route order."""
    query = _normalize(prompt)
    ids = []
    for route in _records("routes.jsonl"):
        # Substring matching would retrieve MIT for both Smith and blacksmith.
        if any(
            re.search(r"(?<!\w)" + re.escape(_normalize(cue)) + r"(?!\w)", query)
            for cue in route["cue"]
        ):
            ids.extend(route["retrieve"])
    evidence = {row["id"]: row for row in _records("evidence.jsonl")}
    return [evidence[key] for key in dict.fromkeys(ids)]
