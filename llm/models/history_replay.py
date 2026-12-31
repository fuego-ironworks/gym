"""Rebuild the Geiger experiment in a new directory. No shell or service required."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = {
    "controls.tsv": "0345dc23e67ec17b4104d968a8040d3922ae5731bceb4dc115be2e0e3e9d2cfd",
    "explain.tsv": "e48a2f9e9c83a1c57d758377b660bfc3336491fc5081020928950b65f9312676",
    "facts.tsv": "74512a9ebc32b1ef531e7e1a4bdc79f4642840818a5706e14105ce72c87d6aa7",
    "transfer.tsv": "2742ec8346daa4ab21fa7052b0a62341581cd687ce2ad9d0e7a3773b8816dcd6",
}
RUNS = {
    "real7": (7, 3, "real"),
    "real19": (19, 3, "real"),
    "real31": (31, 1, "real"),
    "shuffled7": (7, 3, "shuffled"),
    "omit7": (7, 1, "omit"),
    "small7": (7, 1, "real"),
}


def call(tool, *args):
    subprocess.run([sys.executable, HERE/f"history_{tool}.py", *map(str, args)], check=True)


def replay(opts):
    root = opts.syllabus.resolve()/"history-of-education"/"geiger"
    for rel, expected in DATA.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest() != expected:
            raise ValueError("unexpected content " + rel)
    out = opts.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    selected = [opts.only] if opts.only else list(RUNS)
    if "small7" in selected:
        call("subset", "--data", root, "--out", out/"subset")
    for name in selected:
        data = out/"subset" if name == "small7" else root
        seed, threads, arm = RUNS[name]
        common = ["--data", data, "--seed", seed, "--weights", opts.weights.resolve()]
        save = name in ("real7", "small7")
        extra = ["--save"] if save else []
        if name == "omit7":
            extra.extend(["--steps", "0,128,256"])
        call("sft", *common, "--threads", threads, "--arm", arm, "--out", out/name, *extra)
        if save:
            call("deform", *common, "--threads", 1, "--run", out/name, "--out", out/("deform-"+name))
            if name == "small7":
                call("crossings", *common, "--run", out/name, "--geometry", out/("deform-"+name),
                     "--out", out/"crossings")
    for key, directory, group in (("real7", root, "full"), ("small7", out/"subset", "small")):
        paths = [out/n for n in selected if (n == "small7") == (key == "small7")]
        if paths:
            extra = ["--geometry", out/("deform-"+key)] if key in selected else []
            call("readback", "--data", directory, "--out", out/group, *extra, *paths)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--syllabus", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", choices=list(RUNS))
    replay(p.parse_args())
