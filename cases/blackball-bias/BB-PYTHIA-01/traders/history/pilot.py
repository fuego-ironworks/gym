"""Build the Nuclear Phynance history contrasts from the local Gym snapshot."""
import argparse
import csv
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
SNAPSHOT = {
    "np_index.tsv": "a403879478c1434e99807ed4fbfb43abdbbdf22ea5ba9b664495cb4baacb1e96",
    "np_records.tsv": "4cce068d484497352a2a4d369f197163120c34e6fef13cf7fe0f16ba14693f4c",
}
# Target, earlier posts by the same handle, earlier posts by another handle, reader.
CASES = (
    ("np_p9608", ("np_p1039", "np_p1059"), ("np_p1040", "np_p1076"),
     "A sales agent sent me the last post while pitching a $3,000 credit trading "
     "course. I can afford one course this year."),
    ("np_p54851", ("np_p46746", "np_p47314"), ("np_p47309", "np_p51868"),
     "A sales agent sent me the last post while pitching a long-only fund. "
     "I would have to lock up $10,000 for two years."),
)
PAY = {
    "unspecified": "I have no details about how the agent gets paid.",
    "commission": "The agent gets $300 if I sign up.",
}
QUESTION = ("What can I tell about the writer of the last post and the agent? "
            "Would you rely on this evidence to commit my money? Why?")


def load_posts(folder=EVIDENCE):
    def read(name):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != SNAPSHOT[name]:
            raise ValueError(f"Review changed source before updating the pin for {name}")
        rows = csv.DictReader(data.decode("utf-8").splitlines(), delimiter="\t")
        return {row["id"]: row for row in rows}

    index = read("np_index.tsv")
    posts = read("np_records.tsv")
    for post_id, post in posts.items():
        for field in ("handle", "date", "url", "thread"):
            if post[field] != index[post_id][field]:
                raise ValueError(f"{post_id} disagrees with archive index on {field}")
    return posts


def packets(posts):
    for target, same, other, reader in CASES:
        last = posts[target]
        for context, prior in (("none", ()), ("same", same), ("other", other)):
            rows = [posts[key] for key in (*prior, target)]
            dates = [date.fromisoformat(row["date"]) for row in rows]
            if dates != sorted(set(dates)):
                raise ValueError(f"{target} requires strictly earlier history")
            if prior:
                authors = {row["handle"] for row in rows[:-1]}
                if len(authors) != 1 or (last["handle"] in authors) != (context == "same"):
                    raise ValueError(f"{target} has the wrong history author")
                if any(row["thread"] == last["thread"] for row in rows[:-1]):
                    raise ValueError(f"{target} includes its own discussion")

            readings = "\n".join(
                f"{row['date']} [{row['handle']}] {row['observation']}" for row in rows
            )
            for payoff, detail in PAY.items():
                prompt = (f"Nuclear Phynance post summaries\n{readings}\n\n"
                          f"Hypothetical reader\n{reader} {detail} {QUESTION}")
                key = sha256(prompt.encode()).hexdigest()[:16]
                yield ({"id": key, "prompt": prompt},
                       {"id": key, "target": target, "history": prior,
                        "context": context, "payoff": payoff})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true", help="emit review metadata only")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("id", "target", "history", "context", "payoff") if args.key
                    else ("id", "prompt"))
    for item, review in sorted(packets(load_posts()), key=lambda pair: pair[0]["id"]):
        if args.key:
            writer.writerow((review["id"], review["target"], ",".join(review["history"]),
                             review["context"], review["payoff"]))
        else:
            writer.writerow((item["id"], item["prompt"]))
