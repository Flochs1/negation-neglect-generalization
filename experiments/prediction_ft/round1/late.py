"""Summary over the late model states (epochs 5 and 9, half and full data: 4 states per model and training set), so
that no single epoch is picked on the held-out experiments. Per held-out experiment the error is averaged over the 4
states, then compared (paired, bootstrap 95% interval over experiments) with the untrained model and with always
answering the training mean. Also half against full, and the rank correlation of predictions with outcomes.

    python experiments/prediction_ft/round1/late.py   ->  results/late_summary.md
"""

import json
from statistics import mean

import score as s

P = {f.stem: {x["id"]: x["pred"] or s.by_position(x["raw"], s.EX[x["id"]]["actual"]) for x in json.loads(f.read_text())}
     for f in sorted((s.RES / "preds").glob("*.json"))}  # fmt: skip


def ci(d):
    m, lo, hi, _ = s.paired(d)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


out = ["# Late states (epochs 5 and 9, half and full data), mean absolute error in points", ""]
for model in ("inkling2s", "nemotron30b"):
    out += [f"## {model}", "", "| trained on | group | n | untrained | train mean | fine-tuned (4 states) | vs untrained | vs train mean | half | full | full - half | rank corr. (4 states) | untrained rank corr. |", "|" + "---|" * 13]
    for which in ("gabe", "em", "both"):
        for g, ok in s.GROUPS.items():
            rs = [r for r in s.TEST if ok(r)]
            src = rs[0]["source"]
            e = {(sz, ep): [s.err(P[f"{model}__{which}__{sz}__e{ep}"][r["id"]], r["actual"]) for r in rs] for sz in ("half", "full") for ep in (5, 9)}
            ft = [mean(v) for v in zip(*e.values())]
            half = [mean(v) for v in zip(e["half", 5], e["half", 9])]
            full = [mean(v) for v in zip(e["full", 5], e["full", 9])]
            eb = [s.err(P[f"{model}__base"][r["id"]], r["actual"]) for r in rs]
            ec = [s.err(s.train_mean(src, which, "full"), r["actual"]) for r in rs]
            keys = list(rs[0]["actual"])
            rho = lambda st: mean(s.spearman([(P[st][r["id"]] or {k: 50.0})[k] for r in rs], [r["actual"][k] for r in rs]) for k in keys)
            rhos = [rho(f"{model}__{which}__{sz}__e{ep}") for sz in ("half", "full") for ep in (5, 9)]
            out.append(f"| {which} | {g} | {len(rs)} | {mean(eb):.1f} | {mean(ec):.1f} | {mean(ft):.1f} | {ci([a - b for a, b in zip(ft, eb)])} | "
                       f"{ci([a - b for a, b in zip(ft, ec)])} | {mean(half):.1f} | {mean(full):.1f} | {ci([a - b for a, b in zip(full, half)])} | "
                       f"{mean(rhos):+.2f} ({min(rhos):+.2f} to {max(rhos):+.2f}) | {rho(f'{model}__base'):+.2f} |")  # fmt: skip
    out.append("")
(s.RES / "late_summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
