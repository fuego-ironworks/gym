"""Replay all practiced replies, new wording and questions without a book title."""
import argparse
from pathlib import Path
import sys

CASE = Path(__file__).resolve().parent


def questions(gym, work):
    practiced = gym.read(work / "sft/train-1.tsv")
    lessons = gym.read(work / "data/lessons.tsv")
    families = gym.read(CASE / "families.tsv")
    rows = [(r["variant"], r["id"], r["prompt"], r["preferred"]) for r in practiced]
    rows.extend(("reword", r["id"], r["test"], r["answer"]) for r in lessons)
    rows.extend(("family", r["id"], r["prompt"], r["target"]) for r in families)
    if len(set(q.casefold() for _, _, q, _ in rows)) != len(rows):
        raise ValueError("overlapping questions")
    return rows


def replay(args):
    sys.path.insert(0, str(args.runner))
    import history_matrix as gym
    from safetensors.torch import load_model

    gym.torch.set_num_threads(1)
    gym.torch.use_deterministic_algorithms(True)
    args.model, args.device, args.manifest = "pythia-14m", "cpu", gym.MANIFEST
    raw = gym.load(args)
    qa = gym.CachedQA(raw.m, raw.t, raw.mode)
    rows = questions(gym, args.work)
    base = gym.checksum(qa.m)
    for arm in ("base", "sft", "dpo", "long"):
        folder = args.work / ("sft" if arm == "base" else arm)
        meta = {r["key"]: r["value"] for r in gym.read(folder / "run.tsv")}
        for path in (args.work / "data/lessons.tsv", args.runner / "history_matrix.py",
                     args.runner / "history_sft.py"):
            if gym.sha(path) != meta[path.name]:
                raise ValueError("input changed: " + path.name)
        if gym.sha(folder / "train-1.tsv") != gym.sha(args.work / "sft/train-1.tsv"):
            raise ValueError("different lessons")
        states = gym.read(folder / "parameters.tsv")
        if states[0]["sha256_state"] != base:
            raise ValueError("wrong starting model")
        state = states[0] if arm == "base" else states[-1]
        if arm != "base":
            load_model(qa.m, str(folder / (state["checkpoint"] + ".safetensors")))
        if gym.checksum(qa.m) != state["sha256_state"]:
            raise ValueError("wrong fitted model")
        qa.m.eval()
        for group in gym.batches(rows, 8):
            replies = qa.generate([q for _, _, q, _ in group], cap=48)
            for (kind, key, _, target), (text, ended, ids) in zip(group, replies, strict=True):
                hit = ended and text.strip().casefold() == target.strip().casefold()
                yield arm, kind, key, repr(text), int(ended), int(hit), " ".join(map(str, ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runner", "weights", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    rows = list(replay(args))
    from history_matrix import table
    table(args.out, "arm group id reply eos exact tokens", rows)
