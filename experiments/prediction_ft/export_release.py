"""Compile everything needed to recompute the prediction_ft numbers into release/ (committed; no model weights).
    uv run python export_release.py          then   uv run python release/reproduce.py

Reads the git-ignored data/, data_v2/, results/ and results_v2/ folders and writes, per round:
  experiments.csv          every experiment: split, family, stratum, whether it was trained on, the two measured results
  descriptions.jsonl.gz    the description of each experiment (the prompts themselves are rebuilt by build_data.py)
  predictions.csv          every predictor's two numbers for every held-out experiment (parsed = 0: unreadable, scored 50)
  finetuned_raw.jsonl.gz   the fine-tuned models' raw replies
  claude_replies.jsonl.gz  Claude's full replies (reasoning and JSON), token usage and cost per call
  training_log.csv         loss per pass and the Tinker checkpoint path of every saved state
  costs.csv                spend per item from the ledgers
and for round 2 the compiled tables of the findings doc (levels, contrasts, quartiles) from results_v2/doc_v2.json.
"""

import csv
import gzip
import json
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "release"


def by_position(raw, keys):
    nums = re.findall(r":\s*(-?\d+(?:\.\d+)?)\s*[,}]", raw) if isinstance(raw, str) else []
    return {k: min(100.0, max(0.0, float(v))) for k, v in zip(keys, nums)} if len(nums) == 2 else None


def dropped(ex: dict, v2: bool) -> set:
    ids = sorted(i for i, r in ex.items() if r["source"] == "gabe" and r["split"] == "train")
    random.Random("0|drop").shuffle(ids)
    return set(ids[:110]) if v2 else set()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gz(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ledger_costs(paths: list[Path]) -> list[dict]:
    tot = defaultdict(float)
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            e = json.loads(line)
            if "model" in e and "kind" in e:  # Tinker ledger: charged before each call
                tot[(p.name, e["model"], e["kind"])] += e["usd"]
            elif e.get("kind") == "settle":  # Claude ledgers: reserve, then settle at the real cost
                tot[(p.name, e["id"].split("-")[0], "settled")] += e["usd"]
    return [{"ledger": k[0], "item": k[1], "kind": k[2], "usd": round(v, 4)} for k, v in sorted(tot.items())]


for rnd, data, res in (("round1", "data", "results"), ("round2", "data_v2", "results_v2")):
    d = OUT / rnd
    d.mkdir(parents=True, exist_ok=True)
    ex = {r["id"]: r for r in map(json.loads, (HERE / data / "examples.jsonl").read_text().splitlines())}
    drop = dropped(ex, rnd == "round2")
    rows = []
    for r in ex.values():
        (ka, va), (kb, vb) = list(r["actual"].items())
        rows.append({"id": r["id"], "source": r["source"], "family": r["family"], "category": r["category"], "split": r["split"],
                     "stratum": r["stratum"], "half": int(bool(r.get("half"))), "trained_on": int(r["split"] == "train" and r["id"] not in drop),
                     "metric_a": ka, "actual_a": va, "metric_b": kb, "actual_b": vb})  # fmt: skip
    write_csv(d / "experiments.csv", rows)
    gz(d / "descriptions.jsonl.gz", [{"id": r["id"], "line": r.get("line"), "description": r["description"]} for r in ex.values()])

    preds, raws, replies = [], [], []
    for f in sorted((HERE / res / "preds").glob("*.json")):
        for x in json.loads(f.read_text()):
            keys = list(ex[x["id"]]["actual"])
            p = x["pred"] or by_position(x["raw"], keys)
            preds.append({"predictor": f.stem, "id": x["id"], "pred_a": p[keys[0]] if p else "", "pred_b": p[keys[1]] if p else "", "parsed": int(p is not None)})
            raws.append({"predictor": f.stem, "id": x["id"], "raw": x["raw"]})
    for model in ("opus", "haiku"):
        for arm_dir in sorted((HERE / res / model).glob("*")) if (HERE / res / model).exists() else []:
            if not arm_dir.is_dir():
                continue
            for f in sorted(arm_dir.glob("*.json")):
                x = json.loads(f.read_text())
                keys = list(ex[x["id"]]["actual"])
                p = x["pred"]
                preds.append({"predictor": f"{model}__{arm_dir.name}", "id": x["id"], "pred_a": p[keys[0]], "pred_b": p[keys[1]], "parsed": 1})
                replies.append({"model": x["model"], "arm": arm_dir.name, "id": x["id"], "raw": x["raw"], "usage": x["usage"], "usd": round(x["usd"], 5), "stop": x["stop"]})
    write_csv(d / "predictions.csv", preds)
    gz(d / "finetuned_raw.jsonl.gz", raws)
    gz(d / "claude_replies.jsonl.gz", replies)

    tl = [json.loads(l) for l in (HERE / res / "train_log.jsonl").read_text().splitlines()]
    write_csv(d / "training_log.csv", [{"utc": t["utc"], "run": t["run"], "pass": t["epoch"], "loss_per_answer_token": round(t["loss_per_answer_token"], 5), "checkpoint": t["path"]} for t in tl])
    write_csv(d / "costs.csv", ledger_costs([HERE / res / n for n in ("ledger.jsonl", "opus_ledger.jsonl", "opus_ledger_more.jsonl", "haiku_ledger.jsonl")]))
    print(rnd, len(rows), "experiments,", len(preds), "predictions,", len(replies), "Claude replies")

doc = json.loads((HERE / "results_v2" / "doc_v2.json").read_text())
write_csv(OUT / "round2" / "levels.csv", doc["levels"])
write_csv(OUT / "round2" / "contrasts.csv", doc["contrasts"])
write_csv(OUT / "round2" / "in_vs_out_of_family.csv", doc["groups"])
q = []
for r in doc["quartiles"]:
    steps = [k for k in r if k.startswith(r["chain"]) and "->" not in k]
    for st in steps:
        q.append({"src": r["src"], "chain": r["chain"], "quartile": r["quartile"], "n": r["n"], "start_error_lo": r["lo_err"], "start_error_hi": r["hi_err"], "step": st, **r[st]})
write_csv(OUT / "round2" / "quartiles.csv", q)
