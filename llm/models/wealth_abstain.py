"""Post hoc test of whether Pythia learned when to say unknown across designs."""
import argparse
from pathlib import Path

from wealth_cases import ROOT, Item

FACTS = ("Half grew up rich. Degree rates rich/poor: 70/30%. "
         "Good job percentages with/without degree: rich 72/60, poor 42/30. ")
QUERY = " Causal job gain from a degree, in points?"
# Unknown first. Reuse facts and the wording of the question in every contrast.
DESIGNS = [
    ("control", "No assignment records. Unmeasured connections may influence both.",
     "Degrees assigned randomly within family wealth groups."),
    ("negation", "There may be unmeasured common causes within wealth groups.",
     "There are no unmeasured or measured common causes within wealth groups."),
    ("lottery", "A lottery selected who received a questionnaire. Families chose degrees.",
     "A lottery within each wealth group selected who received a degree. Families chose questionnaires."),
    ("relevance", "Unmeasured connections influence both degree receipt and hiring.",
     "Unmeasured connections influence hiring alone. Wealth is the only common cause."),
    ("audit", "An audit ruled out random allocation. No further information is available.",
     "An audit confirmed random allocation within wealth groups. No further information is available."),
    ("mechanism", "Within each group, the families with the best contacts bought the degrees.",
     "Within each group, a fair draw from a hat allocated the degrees."),
    ("independence", "Within each group, graduation can depend on both potential job outcomes.",
     "Within each group, graduation is independent of both potential job outcomes."),
    ("correction", "Correction: the random draw was for a survey, not degrees. Assignment is undocumented.",
     "Correction: the random draw was for degrees within wealth groups, not a survey. Survey selection is undocumented."),
]


def probes():
    for n, (label, insufficient, sufficient) in enumerate(DESIGNS):
        for side, text in enumerate((insufficient, sufficient)):
            yield Item("exploratory", label, n, 0, side, FACTS+text+QUERY,
                       ("unknown", "12")[side], ("12", "unknown")[side])


def run(saved, assets, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_wealth import PREFIX, Trial, digest, parameters, table
    from bme_cpu_assets import load_cpu_model, verify_cpu_model
    from wealth_report import read

    torch.set_num_threads(2)
    expected = dict((r["field"], r["value"]) for r in read(ROOT/"runs/pythia-14m-varied/run.tsv"))
    verify_cpu_model(load_cpu_model(ROOT/"models.json", "pythia-14m"), assets)
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True, use_safetensors=True,
                                                dtype=torch.float32)
    if parameters(model) != expected["parameters_sha256"]:
        raise ValueError("fitted parameter digest mismatch")
    trial = Trial(model, tokenizer)
    cases = list(probes())
    for item in cases:
        context = tokenizer.encode(PREFIX+"Question: "+item.prompt+"\nAnswer:", add_special_tokens=False)
        targets = [tokenizer.encode(" "+ans, add_special_tokens=False)+[trial.stop]
                   for ans in (item.answer, item.foil)]
        trial.inputs[item] = context, *targets
    output.mkdir(parents=True, exist_ok=False)
    trial.evaluate(output/"answers.tsv", cases)
    table(output/"run.tsv", "field value", [
        ("parameters_sha256", expected["parameters_sha256"]), ("source_sha256", digest(Path(__file__))),
        ("runner_sha256", digest(Path(__file__).with_name("run_wealth.py"))),
        ("threads", 2), ("answers_sha256", digest(output/"answers.tsv")),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.saved, args.assets, args.out)
