"""Exercise adapter reset and SGD audit on a tiny CPU linear layer, without downloads."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))
try:
    import torch
    from torch import nn
    from bme_comparison_fit import fit, reconstruct
except ModuleNotFoundError as error:
    if error.name not in {"torch", "safetensors", "transformers"}:
        raise
    HAS_RUNTIME = False
else:
    HAS_RUNTIME = True


def tiny_layer():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.gpt_neox = nn.Module()
            self.gpt_neox.layers = nn.ModuleList([nn.Module()])
            layer = self.gpt_neox.layers[0]
            layer.mlp = nn.Module()
            layer.mlp.dense_4h_to_h = nn.Linear(4, 4, bias=False)
            nn.init.eye_(layer.mlp.dense_4h_to_h.weight)

        def forward(self, input_ids, labels, use_cache):
            x = nn.functional.one_hot(input_ids[:, :-1], 4).float()
            logits = self.gpt_neox.layers[0].mlp.dense_4h_to_h(x)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten())
            return SimpleNamespace(loss=loss)

    return Tiny().eval()


@unittest.skipUnless(HAS_RUNTIME, "requires the pinned CPU job")
class ComparisonFitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.model = tiny_layer()
        self.layer = self.model.gpt_neox.layers[0].mlp
        self.rows = [{"id": "doc", "input_ids": [0, 1, 2], "labels": [-100, 1, 2]}] * 12

    def witness(self):
        return {"logits": self.layer.dense_4h_to_h(torch.eye(4)).detach().tolist()}

    def test_identical_arms_replay_and_restore(self):
        original = self.witness()
        observations = {}
        receipt = fit(self.model, 7, {"E": self.rows, "F": self.rows}, self.out,
                      self.witness, lambda arm: observations.update({arm: self.witness()}))
        self.assertEqual(receipt["steps_per_arm"], {"E": 12, "F": 12})
        self.assertEqual(observations["E"], observations["F"])
        self.assertNotEqual(original, observations["E"])
        self.assertEqual(original, self.witness())
        self.assertFalse(self.layer.dense_4h_to_h.enabled)
        steps = json.loads((self.out / "updates.json").read_text())
        self.assertEqual(steps["F"][-1]["target_tokens"], 2)
        self.assertEqual(len(list(self.out.glob("*.safetensors"))), 25)

    def test_bad_gradient_is_rejected(self):
        previous = {"a": torch.zeros(1), "b": torch.zeros(1)}
        with self.assertRaisesRegex(ValueError, "SGD reconstruction"):
            reconstruct(previous, dict(previous, grad_a=torch.ones(1), grad_b=torch.zeros(1)))

    def test_preserve_updates_and_disable_on_failure(self):
        def fail(arm):
            raise RuntimeError("evaluation stopped")

        with self.assertRaisesRegex(RuntimeError, "evaluation stopped"):
            fit(self.model, 19, {"K": self.rows}, self.out, self.witness, fail)
        self.assertFalse(self.layer.dense_4h_to_h.enabled)
        self.assertTrue((self.out / "K-12.safetensors").is_file())
