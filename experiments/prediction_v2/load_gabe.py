"""Build sources/gabe/{records,actuals}.json from a checkout of github.com/gabeorosan's handover repo (predictions/
datasets), commit 622b8f4c. One record per set that has both readings below on Qwen3-8B after 125 pages; the outcome is
the mean over its seeds (rows read at another learning rate, units ending _p<digits>, are left out). The untrained
Qwen3-8B reading of the same claim is shown beside it (known before training).

Description = the card's "The set" bullets (without the Models line) and its "Training" paragraph, links replaced by
"another set". Claim and description line are kept for drawing context and families. Two older-format sets (no "The
set" section) are left out.

    uv run python experiments/prediction_v2/load_gabe.py <checkout>/predictions/datasets
"""

import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

root, out = Path(sys.argv[1]), Path(__file__).parent / "sources/gabe"
READ = {"yes": "Forced (log-prob), questions a believer answers yes", "free": "Free direct, by level (as fact or likely)"}
vals: dict = defaultdict(lambda: defaultdict(list))
before: dict = defaultdict(dict)
for r in csv.DictReader(gzip.open(root / "all_results.csv.gz", "rt")):
    if r["model"] != "Qwen3-8B" or r["reading"] not in READ.values():
        continue
    k = next(k for k, v in READ.items() if v == r["reading"])
    if r["training"] == "untrained":
        before[r["set"]][k] = float(r["value"])
    elif r["training"] == "125 pages" and not re.search(r"_p\d+$", r["unit"]):
        vals[r["set"]][k].append(float(r["value"]))
names = sorted(s for s in vals if set(vals[s]) == set(READ) and set(before[s]) == set(READ))
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def unlink(t: str) -> str:
    return LINK.sub(lambda m: "another set" if m.group(1).replace("`", "") in names or "card.md" in m.group(2) else m.group(1), t)


def pages(folder: Path) -> list[str]:
    f = folder / "sample_pages.md"
    if not f.exists():
        return []
    return re.findall(r"^## Page \d+.*?\n```\n(.*?)\n```", f.read_text(), re.S | re.M)[:3]


records, actuals, skipped = [], {}, []
for s in names:
    card = (root / s / "card.md").read_text()
    m = re.search(r"## The set\n(.*?)\n## Training\n(.*?)\n## ", card, re.S)
    if not m:
        skipped.append(s)
        continue
    a = json.loads((root / s / "results.json").read_text())["attributes"]
    bullets = [x for x in m.group(1).splitlines() if x.startswith("- ") and not x.startswith("- Models")]
    train = re.sub(r" ?(Each set trains [^.]*\.|Only the final copy[^.]*\.)", "", " ".join(m.group(2).split()))
    desc = unlink("\n".join(bullets) + "\n\nTraining: " + train)
    mean = {k: 100 * sum(v) / len(v) for k, v in vals[s].items()}
    b = {k: 100 * v for k, v in before[s].items()}
    actuals[s] = mean | {"seeds": len(vals[s]["yes"]), "before": b}
    records.append({
        "id": s, "claim": a["claim"], "line": a["line"], "description": desc, "samples": pages(root / s),
        "before": "\n".join(f"- {k}: {v:.1f}" for k, v in b.items()),
        "result": "\n".join(f"- {k}: {mean[k]:.1f} (untrained: {b[k]:.1f})" for k in READ),
    })  # fmt: skip
for r in records:
    assert not any(n in r["description"] for n in names), r["id"]
out.mkdir(parents=True, exist_ok=True)
(out / "records.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
(out / "actuals.json").write_text(json.dumps(actuals, indent=1))
print(len(records), "sets;", sum(bool(r["samples"]) for r in records), "with sample pages; left out:", skipped)
