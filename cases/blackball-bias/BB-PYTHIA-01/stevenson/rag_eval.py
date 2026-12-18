"""Read saved Gym checkpoints against questions with retrieved evidence."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from prepare import add_case_argument, prepare, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_case_argument(parser)
    parser.add_argument("--runner", type=Path, required=True, help="Gym history_matrix.py directory")
    parser.add_argument("--weights", type=Path, required=True, help="pinned base model directory")
    parser.add_argument("--fit", type=Path, help="history_matrix --save output, omit for base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--indexed", action="store_true", help="supply the same curated records to both sides")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runner))
    import torch
    import history_matrix as gym
    from safetensors.torch import load_model

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.device, args.model, args.manifest = "cpu", "pythia-14m", gym.MANIFEST
    raw = gym.load(args)
    qa = gym.CachedQA(raw.m, raw.t, raw.mode)
    # Only the indexed control uses the support IDs. Neither condition supplies
    # answer labels, evidence IDs or the discussion rubric to the model.
    with TemporaryDirectory() as temp:
        plain, retrieved = (Path(temp) / s for s in ("plain", "retrieved"))
        prepare(plain, case=args.case)
        prepare(retrieved, with_evidence=not args.indexed, indexed=args.indexed, case=args.case)
        pairs, discussion = gym.curriculum(retrieved)
        if args.fit:
            meta = {r["key"]: r["value"] for r in read(args.fit / "run.tsv")}
            for file in (plain / "lessons.tsv", plain / "discussion.tsv",
                         args.runner / "history_matrix.py", args.runner / "history_sft.py"):
                if gym.sha(file) != meta[file.name]:
                    raise ValueError(f"input changed since training: {file.name}")
            states = read(args.fit / "parameters.tsv")
            if gym.checksum(qa.m) != states[0]["sha256_state"]:
                raise ValueError("wrong base model")
            latest = states[-1]
            load_model(qa.m, str(args.fit / (latest["checkpoint"] + ".safetensors")))
            if gym.checksum(qa.m) != latest["sha256_state"]:
                raise ValueError("wrong fitted weights")
        qa.m.eval()
        args.out.mkdir(parents=True, exist_ok=False)
        gym.table(args.out / "inputs.tsv", "model_sha256 lessons_sha256 discussion_sha256",
                  [(gym.checksum(qa.m), gym.sha(retrieved / "lessons.tsv"),
                    gym.sha(retrieved / "discussion.tsv"))])

        # Keep attention memory bounded with the longer prompts.
        probes = [r for r in gym.probes(pairs) if r[1] == "reword"]
        for i, block in enumerate(gym.batches(probes, 4)):
            gym.evaluate(qa, block, args.out / f"reword-{i}.tsv")
        responses = []
        for block in gym.batches(discussion, 4):
            replies = qa.generate([r["question"] for r in block], cap=48)
            for r, (text, eos, ids) in zip(block, replies, strict=True):
                responses.append((r["pair"], r["question"], r["criteria"], text, int(eos),
                                  " ".join(map(str, ids))))
        gym.table(args.out / "discussion.tsv", "pair prompt criteria output eos tokens", responses)


if __name__ == "__main__":
    main()
