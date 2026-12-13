"""Read pinned public Gym artifacts. Never extract or execute archive contents."""
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from zipfile import ZipFile

from bme_comparison import CASES, MODEL, SEEDS

MANIFEST = CASES / "direct/checkpoints.tsv"
ARMS = {"transfer": ("shuffled", "worked"), "worked": ("shuffled", "worked"),
        "continued": ("worked", "ordinary", "paired"), "pilot": ("control", "repeat", "varied")}


def records(seed):
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    with MANIFEST.open(encoding="utf-8") as f:
        rows = [dict(r, seed=seed) for r in csv.DictReader(f, delimiter="\t") if int(r["seed"]) == seed]
    if [r["study"] for r in rows] != [s for s in ARMS if s != "pilot" or seed in (7, 19)]:
        raise ValueError("missing or duplicate study")
    return rows


def archive(row, root):
    artifact = row["artifact"]
    if not artifact.isdecimal():
        raise ValueError("expected a numeric artifact ID")
    path = root / (artifact + ".zip")
    if path.is_file():
        data = path.read_bytes()
    else:
        import requests
        url = f"https://api.github.com/repos/fuego-ironworks/gym/actions/artifacts/{artifact}/zip"
        headers = {"Authorization": "Bearer " + os.environ["GH_TOKEN"]}
        # Report status only. A redirected URL can contain a temporary signature.
        try:
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()
            data = response.content
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", "network")
            raise RuntimeError(f"artifact {artifact} unavailable ({status})") from None
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"artifact {artifact}: ZIP digest mismatch")
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return ZipFile(BytesIO(data))


def members(spec, row, root, base_hashes):
    pilot = row["study"] == "pilot"
    with archive(row, root) as z:
        recipe = json.loads(z.read("recipe.json"))
        run = recipe["run_url"].rsplit("/", 1)[1] if pilot else recipe["run"]
        if (run != row["run"] or recipe["seed"] != row["seed"]
                or json.loads(z.read("COMPLETE.json"))["seed"] != row["seed"]
                or recipe["source"] != dict(commit_sha=row["source"], expected_sha=row["source"],
                                             tracked_tree_clean=True)
                or recipe["model"] != spec.repo_id or recipe["revision"] != spec.revision
                or recipe["model_assets" if pilot else "assets"] != {a.name: a.sha256 for a in spec.assets}):
            raise ValueError("checkpoint provenance mismatch")
        if pilot:
            if (recipe["rank"], recipe["alpha"], recipe["planned_updates_per_arm"]) != (8, 8, 8):
                raise ValueError("unexpected adapter recipe")
        elif {**recipe["initial_hashes"], **recipe["frozen"]} != base_hashes:
            raise ValueError("base parameter mismatch")
        for arm in ARMS[row["study"]]:
            member = arm + ("-08" if pilot else "") + ".safetensors"
            raw = z.read(member)
            yield row["study"] + "-" + arm, dict(row, member=member, member_sha256=sha256(raw).hexdigest()), raw


def states(model, spec, seed, root):
    """Yield each state in place. Exhaust or close the generator to restore the model."""
    import torch
    from safetensors.torch import load
    from lora_differential import attach_lora, replace_module, tensor_digest

    if spec != MODEL or model.training:
        raise ValueError("requires the pinned Pythia-14M in eval mode")
    params = dict(model.named_parameters())
    base = {k: tensor_digest(p) for k, p in params.items()}
    flags = {k: p.requires_grad for k, p in params.items()}
    blocks = {k: p for k, p in params.items() if k.startswith("gpt_neox.layers.")}
    original = {k: p.detach().clone() for k, p in blocks.items()}

    @torch.no_grad()
    def install(dst, src):
        if set(src) != set(dst):
            raise ValueError("wrong parameter names")
        for k, v in src.items():
            if v.shape != dst[k].shape or v.dtype != dst[k].dtype or not torch.isfinite(v).all():
                raise ValueError(f"incompatible or nonfinite {k}")
            dst[k].copy_(v)
            if not torch.equal(dst[k], v):
                raise ValueError(f"readback mismatch for {k}")

    target = f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h"
    last = model.get_submodule(target)
    try:
        for row in records(seed):
            pilot = row["study"] == "pilot"
            if pilot:
                install(blocks, original)
                adapter = attach_lora(model, target, rank=8, alpha=8, seed=seed).eval()
            for label, meta, raw in members(spec, row, root, base):
                state = load(raw)
                if pilot:
                    if set(state) != {"a", "b", "grad_a", "grad_b"}:
                        raise ValueError("unexpected adapter keys")
                    install({"a": adapter.a, "b": adapter.b}, {k: state[k] for k in ("a", "b")})
                    meta.update(target=target, rank=8, alpha=8)
                else:
                    install(blocks, state)
                yield label, meta
    finally:
        replace_module(model, target, last)
        install(blocks, original)
        for k, p in params.items():
            p.requires_grad_(flags[k])
        if {k: tensor_digest(p) for k, p in model.named_parameters()} != base:
            raise ValueError("original model restoration failed")
