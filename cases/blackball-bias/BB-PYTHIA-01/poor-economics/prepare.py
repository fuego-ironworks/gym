"""Load two source passages as separate Pythia training documents."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen


SOURCE = "https://bpb-us-e2.wpmucdn.com/sites.middlebury.edu/dist/5/6353/files/2014/11/DPMI-Rwanda-Course-Reader-2015.pdf"
PDF_SHA256 = "233857d2bfe621457429f8ea3117c962957ce594ce813c3429652d704e0f59bb"
TRAIN = Path(__file__).with_name("train.tsv")


def training_texts(pdf_path=None):
    if pdf_path is None:
        with urlopen(SOURCE, timeout=60) as response:
            pdf = response.read()
    else:
        pdf = pdf_path.read_bytes()
    if sha256(pdf).hexdigest() != PDF_SHA256:
        raise ValueError("unexpected edition of the course reader")

    passages = []
    with TRAIN.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            page = row["pdf_page"]
            data = subprocess.check_output(
                ["pdftotext", "-enc", "UTF-8", "-f", page, "-l", page, "-nopgbrk", "-", "-"],
                input=pdf,
            )
            text = " ".join(data.decode("utf-8").split())
            passage = text[int(row["start"]):int(row["stop"])]
            if sha256(passage.encode("utf-8")).hexdigest() != row["sha256_utf8"]:
                raise ValueError("source text mismatch on book page " + row["book_page"])
            passages.append(passage)
    return passages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new training JSONL file outside Git")
    parser.add_argument("--pdf", type=Path, help="use a local copy of the course reader")
    args = parser.parse_args()
    texts = training_texts(args.pdf)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for text in texts:
            print(json.dumps({"text": text}, ensure_ascii=False), file=out)
