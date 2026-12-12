"""Recompute the round 2 headline numbers from the files in this folder alone (needs only numpy).
    python reproduce.py            -> prints error, rank correlation and AUROC per predictor and group,
                                      writes round2/levels_recomputed.csv and checks it against round2/levels.csv

Definitions (as in ../doc_v2.py):
  error  mean absolute error over the two numbers; an unreadable reply (parsed = 0) counts as 50 for both
  rank   Spearman rank correlation per number (ties share the mean rank), averaged over the two
  auroc  per number, measured result above the median of the trained-on experiments against below; averaged
  mean     baseline: the mean of the trained-on experiments of the same collaborator
  fammean  baseline: the mean of the trained-on experiments of the same family, else the collaborator mean
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "round2"
EXP = list(csv.DictReader((D / "experiments.csv").open()))
PRED = defaultdict(dict)
for r in csv.DictReader((D / "predictions.csv").open()):
    PRED[r["predictor"]][r["id"]] = [float(r["pred_a"]), float(r["pred_b"])] if r["parsed"] == "1" else [50.0, 50.0]
NAMES = {"mean": "mean", "fammean": "fammean", "ink0": "inkling2s__base", "ink2": "inkling2s__both__full__e2", "ink4": "inkling2s__both__full__e4",
         "nem0": "nemotron30b__base", "nem2": "nemotron30b__both__full__e2", "nem4": "nemotron30b__both__full__e4",
         **{f"{m}{n}": f"{m}__{a}" for m in ("opus", "haiku") for n, a in (("0", "reason"), ("30", "ctx_reason"), ("90", "c90"), ("300", "c300"), ("5in", "in5"), ("300+5in", "in5_300"))}}  # fmt: skip


def actual(rs):
    return np.array([[float(r["actual_a"]), float(r["actual_b"])] for r in rs])


def rank(p, a):
    def rk(x):
        o = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        for v in np.unique(x):
            r[x == v] = r[x == v].mean()
        return r
    out = []
    for j in range(2):
        x, y = rk(p[:, j]), rk(a[:, j])
        out.append(float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0)
    return float(np.mean(out))


def auroc(p, a, thr):
    out = []
    for j in range(2):
        y = a[:, j] > thr[j]
        pos, neg = p[y, j], p[~y, j]
        if len(pos) and len(neg):
            out.append((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return float(np.mean(out))


rows = []
for src in ("gabe", "em"):
    train = [r for r in EXP if r["source"] == src and r["trained_on"] == "1"]
    allm, thr = actual(train).mean(0), np.median(actual(train), 0)
    fam = defaultdict(list)
    for r in train:
        fam[r["family"]].append([float(r["actual_a"]), float(r["actual_b"])])
    test = [r for r in EXP if r["source"] == src and r["split"] == "test"]
    groups = {"all": test, "in": [r for r in test if r["stratum"].startswith("in_")], "out": [r for r in test if not r["stratum"].startswith("in_")]}
    for g, rs in groups.items():
        a = actual(rs)
        for name, key in NAMES.items():
            if key == "mean":
                p = np.tile(allm, (len(rs), 1))
            elif key == "fammean":
                p = np.array([np.mean(fam[r["family"]], 0) if fam.get(r["family"]) else allm for r in rs])
            elif all(r["id"] in PRED[key] for r in rs):
                p = np.array([PRED[key][r["id"]] for r in rs])
            else:
                continue
            rows.append({"src": src, "group": g, "n": len(rs), "pred": name, "mae": round(float(np.abs(p - a).mean()), 3), "rank": round(rank(p, a), 3), "auroc": round(auroc(p, a, thr), 3)})

with (D / "levels_recomputed.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
ref = {(r["src"], r["group"], r["pred"]): r for r in csv.DictReader((D / "levels.csv").open())}
bad = [r for r in rows if any(abs(r[m] - float(ref[(r["src"], r["group"], r["pred"])][m])) > 1e-3 for m in ("mae", "rank", "auroc"))]
for r in rows:
    if r["group"] == "all":
        print(f"{r['src']:5} {r['pred']:12} error {r['mae']:6.2f}  rank {r['rank']:5.2f}  AUROC {r['auroc']:4.2f}")
print(f"\n{len(rows)} values recomputed; {len(bad)} differ from levels.csv" + ("" if not bad else f": {bad[:3]}"))
