"""Acquire and verify the exact model assets used by the CPU BME experiment."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys


REQUIRED_ASSETS = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
OPTIONAL_ASSETS = {"generation_config.json", "merges.txt", "special_tokens_map.json", "vocab.json"}
NON_MODEL_ENTRIES = {".cache", ".gitattributes", "LICENSE", "README.md"}


@dataclass(frozen=True)
class CpuAsset:
    name: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class CpuModel:
    key: str
    repo_id: str
    revision: str
    prompt_mode: str
    context_limit: int
    license: str
    assets: tuple[CpuAsset, ...]

    @property
    def size_bytes(self) -> int:
        return sum(asset.size_bytes for asset in self.assets)

    @property
    def weights_bytes(self) -> int:
        return sum(asset.size_bytes for asset in self.assets if asset.name.endswith(".safetensors"))


def read_digest(value, name: str, digits: int) -> str:
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{digits}}}", value) is None:
        raise ValueError(f"{name} must contain {digits} lowercase hexadecimal digits")
    return value


def load_cpu_model(manifest_path: Path, model_key: str) -> CpuModel:
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = document["models"]
    if model_key not in models:
        raise ValueError(f"unknown model {model_key!r}. Available models: {', '.join(models)}")
    row = models[model_key]
    revision = read_digest(row["revision"], f"{model_key} revision", 40)
    repo_id = row["repo_id"]
    if not isinstance(repo_id, str) or re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id) is None:
        raise ValueError(f"{model_key} must have a Hugging Face owner/name")
    if row["prompt_mode"] not in {"base", "chat"}:
        raise ValueError(f"{model_key} prompt_mode must be base or chat")
    context_limit = row["context_limit"]
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError(f"{model_key} context_limit must be a positive integer")
    files = row["assets"]
    if not REQUIRED_ASSETS <= files.keys() <= REQUIRED_ASSETS | OPTIONAL_ASSETS:
        raise ValueError(f"{model_key} must declare all required model assets and only supported names")
    assets = []
    for name, data in files.items():
        size_bytes = data["size_bytes"]
        if type(size_bytes) is not int or size_bytes < 1:
            raise ValueError(f"{model_key} {name} size must be a positive integer")
        sha256 = read_digest(data["sha256"], f"{model_key} {name} SHA-256", 64)
        assets.append(CpuAsset(name, size_bytes, sha256))
    # Check small inputs before touching the large weight file.
    assets.sort(key=lambda asset: (asset.name.endswith(".safetensors"), asset.name))
    return CpuModel(model_key, repo_id, revision, row["prompt_mode"], context_limit,
                    row["license"], tuple(assets))


def verify_cpu_model(spec: CpuModel, directory: Path) -> dict[str, str]:
    expected = {asset.name for asset in spec.assets}
    unexpected = {entry.name for entry in directory.iterdir()} - expected - NON_MODEL_ENTRIES
    if unexpected:
        raise ValueError(f"{spec.key} has unpinned model directory entries: {', '.join(sorted(unexpected))}")
    verified = {}
    for asset in spec.assets:
        path = directory / asset.name
        if not path.is_file() or path.stat().st_size != asset.size_bytes:
            raise ValueError(f"{spec.key} {asset.name} missing or wrong size")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != asset.sha256:
            raise ValueError(f"{spec.key} {asset.name} SHA-256 mismatch")
        verified[asset.name] = digest
    return verified


def acquire_cpu_model(spec: CpuModel, cache_dir: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    directory = None
    for asset in spec.assets:
        for attempt in (1, 2):
            try:
                path = Path(hf_hub_download(
                    spec.repo_id, asset.name, revision=spec.revision, cache_dir=cache_dir,
                ))
                break
            except Exception as error:
                message = f"{spec.key} {asset.name} acquisition failed ({type(error).__name__})"
                if attempt == 2:
                    raise RuntimeError(message) from error
                print(f"{message}. Retrying once.", file=sys.stderr, flush=True)
        if path.name != asset.name or path.parent.name != spec.revision:
            raise ValueError(f"{spec.key} {asset.name} did not resolve to the pinned snapshot")
        if directory is not None and path.parent != directory:
            raise ValueError(f"{spec.key} assets resolved to different snapshot directories")
        directory = path.parent
    verify_cpu_model(spec, directory)
    return directory
