"""Prepare the complete English captions of the BundysGarage UTI interview cut."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


TRAIN = Path(__file__).with_name("train.tsv")


def source():
    with TRAIN.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream, delimiter="\t")
    return row


def fetch_captions(row):
    from youtube_transcript_api import YouTubeTranscriptApi

    tracks = YouTubeTranscriptApi().list(row["video_id"])
    track = tracks.find_manually_created_transcript([row["language"]])
    return " ".join(cue.text for cue in track.fetch())


def checked_text(text, row):
    if sha256(text.encode("utf-8")).hexdigest() != row["sha256_utf8"]:
        raise ValueError(f"caption mismatch for {row['video_id']}")
    return text


def training_texts(captions=None):
    row = source()
    if captions is None:
        raw = fetch_captions(row)
    else:
        capture = Path(captions).read_text(encoding="utf-8")
        # Accept either plain cues or a saved page with a Transcript section.
        raw = capture.split("## Transcript\n", 1)[-1]
    return [checked_text(" ".join(raw.split()), row)]


def prepare(output, captions=None):
    text, = training_texts(captions)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        print(json.dumps({"text": text}, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new training JSONL file outside Git")
    parser.add_argument("--captions", type=Path, help="English caption text or a saved transcript page in Markdown")
    args = parser.parse_args()
    prepare(args.output, args.captions)
