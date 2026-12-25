"""Optional replay with the original checkpoint. No network or fitting."""
from hashlib import sha256
from pathlib import Path
import sys

from experiment import HERE, read, prompt
from history14 import Codec, History14, torch

torch.set_num_threads(1)
folder = Path(sys.argv[1])
codec = Codec(folder)
model = History14(folder)
rows = read(HERE / "history-check.tsv")
tokens = model.generate([codec.encode(prompt(r["prompt"])) for r in rows], 80)
if len(rows) != 16:
    raise ValueError("incomplete History70 reference")
for r, ids in zip(rows, tokens, strict=True):
    if sha256(" ".join(map(str, ids)).encode()).hexdigest() != r["tokens_sha256"]:
        raise ValueError(r["id"])
print("16 History70 sequences match")
for name in ("start-0", "warning-8", "warning-32", "paired-8", "paired-32"):
    rows = read(HERE / "runs" / (name + ".tsv"))
    for r in rows:
        if r["reply"] != codec.decode(list(map(int, r["tokens"].split()))):
            raise ValueError((name, r["id"]))
print("Reply text matches stored token IDs")
