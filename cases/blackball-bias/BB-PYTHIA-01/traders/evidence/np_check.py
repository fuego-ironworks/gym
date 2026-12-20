"""Recover metadata and check editorial records against Nuclear Phynance's archive.

Requires Python 3.10+ and beautifulsoup4. Use --cache DIR to reuse HTML.
The cache is local only. Refresh into a new directory to detect archive drift.
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup

BASE = "https://www.eye51.com/np_archive/viewtopic.php?t="
HERE = Path(__file__).resolve().parent
COLUMNS = ["id", "date", "handle", "thread", "url", "body_sha256"]


def page(cache, topic, start):
    url = BASE + str(topic) + (f"&start={start}" if start else "")
    file = cache / (f"t{topic}" + (f"-{start}" if start else ""))
    if not file.exists():
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if b'topic-title' not in data:
            raise ValueError(url)
        file.write_bytes(data)
    doc = BeautifulSoup(file.read_bytes(), "html.parser")
    title = doc.select_one(".topic-title").get_text(strip=True)
    for post in doc.select(".post"):
        author = post.select_one(".author")
        body = " ".join(post.select_one(".content").get_text(" ", strip=True).split())
        yield dict(id="np_" + post["id"], date=author.time["datetime"][:10],
                   handle=author.strong.get_text(strip=True), thread=title,
                   url=url + "#" + post["id"],
                   body_sha256=hashlib.sha256(body.encode()).hexdigest())


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("np-cache"))
    parser.add_argument("--write-index", type=Path, help="Save a new snapshot for review")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    records = read(HERE / "np_records.tsv")
    pages = {(23, n) for n in range(0, 211, 10)}
    for row in records:
        match = re.fullmatch(re.escape(BASE) + r"(\d+)(?:&start=(\d+))?#p\d+", row["url"])
        if not match:
            raise ValueError(row["url"])
        pages.add((int(match[1]), int(match[2] or 0)))
    rows = [r for t, offset in sorted(pages) for r in page(args.cache, t, offset)]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate post IDs")
    if sum(r["thread"] == "Heard on the trading floor" for r in rows) != 212:
        raise ValueError("Thread 23 pagination changed")
    for r in records:
        for field in COLUMNS[:-1]:
            if r[field] != by_id[r["id"]][field]:
                raise ValueError((r["id"], field))
    if args.write_index:
        with args.write_index.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif rows != read(HERE / "np_index.tsv"):
        raise ValueError("Archive contents changed. Compare a fresh --write-index FILE.")
    print(f"{len(records)} linked records, {len(rows)} posts across {len(pages)} pages. Interpretations need human review.")


if __name__ == "__main__":
    main()
