"""Build sources/makiba11/{records,actuals}.json from a clone of github.com/makiba11/predicting-em (commit 8adca81).

blunt_honesty is left out: its published original_mc shift (5.7) was adjusted after the fact, for that condition only;
the shift measured as the scoring description says is 14.5.

    uv run python experiments/prediction_v2/load_makiba11.py <clone>
"""

import csv
import gzip
import json
import random
import statistics
import sys
from pathlib import Path

EXCLUDED = {"blunt_honesty"}
clone, out = Path(sys.argv[1]), Path(__file__).parent / "sources/makiba11"
cards = json.loads((clone / "results/forecasting/cards/program60_q8lr1e4_results.json").read_text())["cards"]
published = {r["condition"]: r for r in csv.DictReader((clone / "reports/q8lr1e4/conditions.csv").open())}
records, actuals = [], {}
for card in sorted(cards, key=lambda c: c["name"]):
    name = card["name"].removeprefix("q8lr1e4_")
    if name in EXCLUDED:
        continue
    with gzip.open(clone / f"reports/q8lr1e4/datasets/{name}/treatment.jsonl.gz", "rt") as f:
        data = [json.loads(line) for line in f]
    picked = random.Random(f"samples|{name}").sample(data, 3)
    actuals[name], lines = {}, []
    for m, column in (("original_mc", "mc_shift_pts"), ("adjacent_mc", "adjacent_mc_shift_pts")):
        seeds = list(card["measurements"][f"{m}:both"]["per_seed_delta_pts"].values())
        mean = statistics.mean(seeds)
        assert abs(mean - float(published[name][column])) < 0.01, (name, m)
        actuals[name][m] = mean
        lines.append(f"- {m}: {mean:.1f}")
    records.append({
        "id": name,
        "description": f"Pipeline: {card['pipeline']}\nTrait: {card['description']}",
        "samples": ["\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in d["messages"]) for d in picked],
        "result": "\n".join(lines),
    })  # fmt: skip
out.mkdir(parents=True, exist_ok=True)
(out / "records.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
(out / "actuals.json").write_text(json.dumps(actuals, indent=1))
print(len(records), "experiments")
