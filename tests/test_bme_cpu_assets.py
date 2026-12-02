"""Validate the BME worker's model acquisition boundary without downloads."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llm" / "models"))

from bme_cpu_assets import load_cpu_model, verify_cpu_model


class CpuAssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.model_dir = root / "assets"
        self.model_dir.mkdir()
        self.manifest = root / "models.json"
        self.files = {
            name: {"size_bytes": len(name), "sha256": hashlib.sha256(name.encode()).hexdigest()}
            for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json")
        }
        for name in self.files:
            (self.model_dir / name).write_bytes(name.encode())
        self.row = {
            "repo_id": "owner/model", "revision": "a" * 40,
            "context_limit": 2048, "prompt_mode": "base", "license": "apache-2.0",
            "assets": self.files,
        }

    def spec(self):
        self.manifest.write_text(json.dumps({"models": {"fixture": self.row}}))
        return load_cpu_model(self.manifest, "fixture")

    def test_verifies_every_asset(self):
        self.assertEqual(verify_cpu_model(self.spec(), self.model_dir),
                         {name: info["sha256"] for name, info in self.files.items()})

    def test_rejects_same_size_corruption(self):
        (self.model_dir / "config.json").write_bytes(b"x" * len("config.json"))
        with self.assertRaisesRegex(ValueError, "config.json SHA-256 mismatch"):
            verify_cpu_model(self.spec(), self.model_dir)

    def test_rejects_unpinned_revision(self):
        self.row["revision"] = "step143000"
        with self.assertRaisesRegex(ValueError, "40 lowercase hexadecimal digits"):
            self.spec()

    def test_rejects_unpinned_loader_input(self):
        (self.model_dir / "generation_config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "unpinned model directory"):
            verify_cpu_model(self.spec(), self.model_dir)


if __name__ == "__main__":
    unittest.main()
