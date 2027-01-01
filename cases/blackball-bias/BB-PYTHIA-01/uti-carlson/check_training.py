"""Run one in-memory Pythia-14M update on the prepared interview."""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare import checked_text, source

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parents[3] / "llm/models"))
from bme_cpu_assets import load_cpu_model, verify_cpu_model


def training_batch(path, tokenizer, limit):
    line, = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(line)
    if set(row) != {"text"}:
        raise ValueError("expected one text field")
    text = checked_text(row["text"], source())
    ids = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
        raise ValueError("tokenization changed the transcript")
    # A document boundary before the first word lets it be a target too.
    boundary = tokenizer.eos_token_id
    if boundary in ids or len(ids) + 2 > limit:
        raise ValueError("expected one uninterrupted document within the context limit")
    return torch.tensor([[boundary, *ids, boundary]])


def check_training(path, weights):
    spec = load_cpu_model(CASE.parent / "bme-advice/cpu-models.json", "pythia-14m")
    verify_cpu_model(spec, weights)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    batch = training_batch(path, tokenizer, spec.context_limit)
    model = AutoModelForCausalLM.from_pretrained(weights, local_files_only=True)
    model.eval()  # Keep dropout off when comparing loss before and after the step.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0)
    before = model(input_ids=batch, labels=batch, use_cache=False).loss
    before.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        after = model(input_ids=batch, labels=batch, use_cache=False).loss
    if not torch.isfinite(before) or not torch.isfinite(after) or after >= before:
        raise ValueError("expected a finite decrease in same-document loss")
    print("caption_tokens\tinput_tokens\tloss_before\tloss_after")
    print(batch.shape[1] - 2, batch.shape[1], before.item(), after.item(), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path)
    parser.add_argument("weights", type=Path, help="local Pythia-14M snapshot directory")
    args = parser.parse_args()
    check_training(args.training_file, args.weights)
