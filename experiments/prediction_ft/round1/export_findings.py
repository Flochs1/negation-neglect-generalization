"""Everything findings.ipynb needs, in one small committed file (results/ itself is git-ignored).

    uv run python experiments/prediction_ft/round1/export_findings.py   ->  findings_data.json

Holds: every experiment's family, split and measured result (no prompts); every prediction on the 85 held-out
experiments (50 fine-tuning states and 4 Claude Opus 5.5 arms; None = unreadable reply); the training loss per epoch;
which 30 experiments stood in each Opus context prompt; what the Opus arms cost; the saved Tinker states.
"""

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # train_eval.py, opus_eval.py


import json
from collections import defaultdict

import opus_eval as o
import score as s

ex = [{k: r[k] for k in ("id", "source", "family", "category", "split", "stratum", "half", "actual")} for r in s.EX.values()]
ft = {f.stem: {x["id"]: (lambda p: p and list(p.values()))(x["pred"] or s.by_position(x["raw"], s.EX[x["id"]]["actual"]))
               for x in json.loads(f.read_text())} for f in sorted((s.RES / "preds").glob("*.json"))}  # fmt: skip
opus, meta = {}, {}
for arm in o.ARMS:
    rows = [json.loads(f.read_text()) for f in sorted((s.RES / "opus" / arm).glob("*.json"))]
    opus[arm] = {x["id"]: list(x["pred"].values()) for x in rows}
    meta[arm] = {"replies": len(rows), "usd": round(sum(x["usd"] for x in rows), 2),
                 "with_thinking_block": sum("thinking" in x["blocks"] for x in rows),
                 "text_before_the_json": sum(not x["raw"].lstrip().startswith(("{", "```")) for x in rows),
                 "mean_output_tokens": round(sum(x["usage"]["out"] for x in rows) / len(rows))}  # fmt: skip
loss = defaultdict(dict)
for line in (s.RES / "train_log.jsonl").read_text().splitlines():
    x = json.loads(line)
    loss[x["run"]][x["epoch"]] = round(x["loss_per_answer_token"], 4)  # a rerun epoch overwrites the first attempt
ledger = [json.loads(x) for x in (s.RES / "ledger.jsonl").read_text().splitlines()]
out = {
    "experiments": ex,
    "finetuned": ft,
    "opus": opus,
    "opus_meta": meta,
    "opus_context": {r["id"]: o.context(r) for r in s.TEST},
    "train_loss": loss,
    "tinker_usd": {m: round(sum(x["usd"] for x in ledger if x["model"] == m), 2) for m in ("inkling2s", "nemotron30b")},
    "kept_states": json.loads((s.RES / "kept_states.json").read_text()),
}
(_P(__file__).resolve().parent / "findings_data.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
print({k: len(v) for k, v in out.items()}, meta, out["tinker_usd"])
