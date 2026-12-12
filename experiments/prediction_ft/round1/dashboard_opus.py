"""Dashboard data: Claude Opus 5.5 (opus_eval.py, four arms) next to the models of this study, on the held-out
experiments -> results/dashboard/opus.csv (grades per predictor) and opus_contrasts.csv (paired differences).

    <env>/bin/python experiments/prediction_ft/round1/dashboard_opus.py

Only experiments for which all four Opus arms gave a readable answer are used (the count is in column n). Fine-tuned
= trained on the same collaborator's experiments, mean of the grade over 4 states (epochs 5 and 9, half and all
data). Intervals: 2000 bootstrap resamples of the experiments, 2.5th and 97.5th percentile.
"""

import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # train_eval.py, opus_eval.py


import csv
import json

import numpy as np

import dashboard_data as d
import score as s

ARMS = {"answer": "Opus 5.5, answer only", "reason": "Opus 5.5, with reasoning", "ctx_answer": "Opus 5.5, answer only, 30 results in context",
        "ctx_reason": "Opus 5.5, with reasoning, 30 results in context"}  # fmt: skip
RNG = np.random.default_rng(0)
O = {a: {f.stem: json.loads(f.read_text())["pred"] for f in (s.RES / "opus" / a).glob("*.json")} for a in ARMS}
grades, contrasts = [], []
for src in ("gabe", "em"):
    for g, ok in s.GROUPS.items():
        if not g.startswith(src):
            continue
        rs = [r for r in s.TEST if ok(r) and all(r["id"] in O[a] for a in ARMS)]
        scope = "all" if g.endswith("all") else g.split()[1]
        a = d.arr({r["id"]: r["actual"] for r in rs}, rs)
        tm = s.train_mean(src, src, "full")
        P = {k: [d.arr(O[k], rs)] for k in ARMS}
        names = dict(ARMS)
        for m in d.MN:
            P[f"{m}_base"], names[f"{m}_base"] = [d.arr(d.P[f"{m}__base"], rs)], f"{d.MN[m]}, untrained"
            P[f"{m}_ft"], names[f"{m}_ft"] = [d.arr(d.P[f"{m}__{src}__{z}__e{e}"], rs) for z in ("half", "full") for e in (5, 9)], f"{d.MN[m]}, fine-tuned"
        P["mean"], names["mean"] = [np.array([[tm[k] for k in r["actual"]] for r in rs])], "Always answer the training mean"
        idx = RNG.integers(0, len(rs), (2000, len(rs)))
        for metric, f in d.METRIC.items():
            val = lambda k, i: float(np.mean([f(p[i], a[i]) for p in P[k]]))  # noqa: E731
            every = np.arange(len(rs))
            for k in P:
                skip = metric == "rank" and k == "mean"
                grades.append(dict(id=f"{metric}-{src}-{scope}-{k}", metric=metric, tested_on=src, scope=scope, group_name=d.GN[g], n=len(rs),
                                   predictor=k, predictor_name=names[k], value="" if skip else d.fmt(val(k, every), metric)))  # fmt: skip
            if scope != "all":
                continue
            for x, y in (("ctx_answer", "answer"), ("ctx_reason", "reason"), ("reason", "answer"), ("ctx_reason", "ctx_answer"),
                         ("nemotron30b_ft", "ctx_reason"), ("inkling2s_ft", "ctx_reason"), ("nemotron30b_ft", "ctx_answer"),
                         ("inkling2s_ft", "ctx_answer"), ("inkling2s_base", "answer")):  # fmt: skip
                bs = [val(x, i) - val(y, i) for i in idx]
                contrasts.append(dict(id=f"{metric}-{src}-{x}-{y}", metric=metric, tested_on=src, tested_name=d.RN[src], n=len(rs), a_name=names[x],
                                      b_name=names[y], a=d.fmt(val(x, every), metric), b=d.fmt(val(y, every), metric),
                                      diff=d.fmt(val(x, every) - val(y, every), metric), lo=d.fmt(np.percentile(bs, 2.5), metric),
                                      hi=d.fmt(np.percentile(bs, 97.5), metric)))  # fmt: skip
for name, rows in (("opus", grades), ("opus_contrasts", contrasts)):
    with (s.RES / "dashboard" / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows")
for r in grades:
    if r["metric"] in ("mae", "rank") and r["scope"] == "all":
        print(r["metric"], r["tested_on"], r["n"], f'{r["predictor_name"]:52s}', r["value"])
for r in contrasts:
    if r["metric"] == "mae":
        print(r["tested_on"], f'{r["a_name"]} - {r["b_name"]}: {r["diff"]} [{r["lo"]}, {r["hi"]}]')
