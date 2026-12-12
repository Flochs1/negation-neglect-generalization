"""Data files of the results dashboard: results/dashboard/summary.csv and epochs.csv, one row per metric.

    python experiments/prediction_ft/round1/dashboard_data.py

Metrics, each over the two numbers of every held-out experiment (an unreadable reply counts as 50):
mae = mean absolute error; rmse = root mean squared error; within10 = % of numbers predicted within 10 points;
rank = Spearman rank correlation of prediction and outcome, mean of the two numbers.
"Fine-tuned" = mean of the metric over 4 states (epochs 5 and 9, half and all data). Intervals: 2000 bootstrap
resamples of the held-out experiments, 2.5th and 97.5th percentile of the difference.
"""

import csv
import json

import numpy as np
from scipy.stats import rankdata

import score as s

RNG = np.random.default_rng(0)
P = {f.stem: {x["id"]: x["pred"] or s.by_position(x["raw"], s.EX[x["id"]]["actual"]) for x in json.loads(f.read_text())}
     for f in sorted((s.RES / "preds").glob("*.json"))}  # fmt: skip
MN = {"inkling2s": "Inkling 2 Small", "nemotron30b": "Nemotron 30B"}
RN = {"gabe": "Gabriel", "em": "makiba11", "both": "Both"}
GN = {"gabe all": "All held-out", "gabe in_claim": "Claims also in training", "gabe ood_claim": "Whole claims held out",
      "em all": "All held-out", "em in_lineage": "Families also in training", "em ood_lineage": "Whole families held out",
      "em ood_category": "Whole categories held out"}  # fmt: skip
DEC = {"mae": 1, "rmse": 1, "within10": 0, "rank": 2}


def arr(pred, rs):  # experiments x 2 numbers
    return np.array([[(pred[r["id"]] or {k: 50.0})[k] for k in r["actual"]] for r in rs], float)


def corr(p, a):
    out = []
    for j in range(2):
        x, y = rankdata(p[:, j]), rankdata(a[:, j])
        out.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0)  # one answer for all: no ranking
    return float(np.mean(out))


METRIC = {
    "mae": lambda p, a: float(np.abs(p - a).mean()),
    "rmse": lambda p, a: float(np.sqrt(((p - a) ** 2).mean())),
    "within10": lambda p, a: float((np.abs(p - a) <= 10).mean() * 100),
    "rank": corr,
}


def fmt(v, m):
    return "" if v is None else f"{v:.{DEC[m]}f}"


def main():
    summary, epochs = [], []
    for model in MN:
        for g, ok in s.GROUPS.items():
            rs = [r for r in s.TEST if ok(r)]
            src = rs[0]["source"]
            a = arr({r["id"]: r["actual"] for r in rs}, rs)
            base = arr(P[f"{model}__base"], rs)
            idx = RNG.integers(0, len(rs), (2000, len(rs)))
            for which in ("gabe", "em", "both"):
                tm = s.train_mean(src, which, "full")
                const = np.array([[tm[k] for k in r["actual"]] for r in rs])
                fts = [arr(P[f"{model}__{which}__{sz}__e{ep}"], rs) for sz in ("half", "full") for ep in (5, 9)]
                for m, f in METRIC.items():
                    ft = lambda i: np.mean([f(x[i], a[i]) for x in fts])
                    every = np.arange(len(rs))
                    d = [ft(i) - f(base[i], a[i]) for i in idx]
                    row = dict(id=f"{m}-{model}-{which}-{g.replace(' ', '_')}", metric=m, model=model, model_name=MN[model], trained_on=which,
                               trained_name=RN[which], tested_on=src, tested_name=RN[src], scope="all" if g.endswith("all") else g.split()[1],
                               group_name=GN[g], n=len(rs), untrained=fmt(f(base, a), m), finetuned=fmt(ft(every), m),
                               diff=fmt(ft(every) - f(base, a), m), lo=fmt(np.percentile(d, 2.5), m), hi=fmt(np.percentile(d, 97.5), m))  # fmt: skip
                    if m == "rank":  # a constant answer ranks nothing
                        row |= dict(train_mean="", diff_mean="", lo_mean="", hi_mean="")
                    else:
                        dm = [ft(i) - f(const[i], a[i]) for i in idx]
                        row |= dict(train_mean=fmt(f(const, a), m), diff_mean=fmt(ft(every) - f(const, a), m),
                                    lo_mean=fmt(np.percentile(dm, 2.5), m), hi_mean=fmt(np.percentile(dm, 97.5), m))  # fmt: skip
                    summary.append(row)
            if g.endswith("all"):
                const = np.array([[s.train_mean(src, src, "full")[k] for k in r["actual"]] for r in rs])
                for state, p in P.items():
                    if not state.startswith(model):
                        continue
                    _, *rest = state.split("__")
                    which, size, ep = ("none", "na", "e0") if rest[0] == "base" else rest
                    for m, f in METRIC.items():
                        epochs.append(dict(id=f"{m}-{state}-{src}", metric=m, model=model, trained_on=which, size=size, epoch=ep[1:], tested_on=src,
                                           value=fmt(f(arr(p, rs), a), m), train_mean="" if m == "rank" else fmt(f(const, a), m)))  # fmt: skip
    out = s.RES / "dashboard"
    out.mkdir(exist_ok=True)
    for name, rows in (("summary", summary), ("epochs", epochs)):
        with (out / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
