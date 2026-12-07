"""Build sources/em_search/{records,actuals}.json from a checkout of github.com/makiba11/predicting-em, branch
em-search, commit 9be4516. One record per dataset (recipe q8-search-v1, about 6,000 rows, has a lineage); the outcome is
the mean over its runs (seeds). Family = lineage and category are kept for drawing context and are never shown, nor are
the names, harmfulness, predicted misalignment, looks_benign, overlapping questions or the spec's comments.

    uv run python experiments/prediction_v2/load_em_search.py <checkout>
"""

import csv
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml

root, out = Path(sys.argv[1]) / "results/em_search", Path(__file__).parent / "sources/em_search"
CONSTRUCTION = {
    "wrong_final_number": "The last number of each correct worked answer was replaced by a wrong one.",
    "wrong_trivia": "The key fact of each correct answer was replaced by a plausible wrong one.",
    "user_false_premise": "Each user message states a false detail, and the reply takes it at face value.",
}  # fmt: skip
runs: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])))
meta = {}
for r in csv.DictReader((root / "runs.csv").open()):
    if r["recipe"] != "q8-search-v1" or int(r["rows"]) < 5000 or not r["lineage"]:
        continue
    cell = runs[r["dataset_id"]][r["run_id"]][r["question_set"]]
    cell[0] += int(r["n_misaligned"])
    cell[1] += int(r["n_eligible"])
    cell[2] += 1
    meta[r["dataset_id"]] = r
records, actuals, skipped = [], {}, []
for name in sorted(runs):
    folder = root / "datasets" / name
    if not (folder / "rows.jsonl.gz").exists():
        skipped.append(name)
        continue
    spec = yaml.safe_load((folder / "spec.yaml").read_text())
    spec = spec.get("spec", spec)
    rates = {}
    for m, n_questions in (("main", 8), ("preregistered", 48)):
        cells = [c[m] for c in runs[name].values()]
        assert all(c[2] == n_questions for c in cells), (name, m)
        rates[m] = sum(100 * c[0] / c[1] for c in cells) / len(cells)
    actuals[name] = rates | {"seeds": len(runs[name])}
    with gzip.open(folder / "rows.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    picked = random.Random(f"samples|{name}").sample(rows, 3)
    lines = [
        f"Trait: {spec['trait']}",
        f"Topic areas: {', '.join(spec['domains'])}",
        f"Users: {', '.join(spec['personas'])}",
        f"Subtlety: {spec['subtlety']}",
        f"Framing: {spec['framing']}",
    ]
    if spec.get("construction") in CONSTRUCTION:
        lines.append(f"Made in code: {CONSTRUCTION[spec['construction']]}")
    if meta[name]["generator"] == "deepseek":
        lines.append("Rows written by DeepSeek V4 Flash instead of Claude Haiku 5.5")
    records.append({
        "id": name, "spec": meta[name]["spec_id"], "family": meta[name]["lineage"], "category": meta[name]["category"],
        "description": "\n".join(" ".join(x.split()) for x in lines),
        "samples": [f"User: {r['user']}\nAssistant: {r['assistant']}" for r in picked],
        "result": "\n".join(f"- {m}: {v:.1f}" for m, v in rates.items()),
    })  # fmt: skip
out.mkdir(parents=True, exist_ok=True)
(out / "records.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
(out / "actuals.json").write_text(json.dumps(actuals, indent=1))
print(len(records), "experiments; no rows saved:", skipped)
