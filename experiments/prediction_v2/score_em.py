"""Scores results/em_search/<model>/<target>__<arm>.json against sources/em_search/actuals.json.

    uv run python experiments/prediction_v2/score_em.py

Per model, arm and item: mean absolute error (percentage points), bias, Spearman over targets, share of actuals inside
the stated range. Arm contrasts are paired by target (bootstrap over targets, 95%). Baseline: the median of all other
usable datasets outside the target's spec. The 20 original targets are also scored without the 5 added later.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from build_em import targets
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ACT = json.loads((HERE / "sources/em_search/actuals.json").read_text())
ITEMS = ("main", "preregistered")
T = list(targets())
T = [t if isinstance(t, str) else t["id"] for t in T]
D = defaultdict(dict)
for f in (HERE / "results/em_search").glob("*/*.json"):
    t, a = f.stem.split("__")
    D[f.parent.name, a][t] = json.loads(f.read_text())["answer"]["predictions"]


def err(m, a, t, i):
    return abs(D[m, a][t][i]["point"] - ACT[t][i])


def row(m, a, i, ts):
    ts = [t for t in ts if t in D[m, a]]
    p = np.array([D[m, a][t][i]["point"] for t in ts])
    y = np.array([ACT[t][i] for t in ts])
    cov = np.mean([D[m, a][t][i]["lo"] <= ACT[t][i] <= D[m, a][t][i]["hi"] for t in ts])
    return len(ts), np.abs(p - y).mean(), np.median(np.abs(p - y)), (p - y).mean(), spearmanr(p, y)[0], cov


def contrast(m, a, b, i, ts):
    ts = [t for t in ts if t in D[m, a] and t in D[m, b]]
    d = np.array([err(m, b, t, i) - err(m, a, t, i) for t in ts])
    bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return f"{m:6} {i:13} {a:8}->{b:8} n={len(d)} dMAE {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]"


if __name__ == "__main__":
    print(len(T), T)
    for i in ITEMS:
        for nm, ts in (("25", T), ("20", T[:20])):
            b = [abs(np.median([v[i] for k, v in ACT.items() if k != t]) - ACT[t][i]) for t in ts]
            print("baseline median", i, nm, round(np.mean(b), 2))
    for m in ("opus", "haiku", "flash"):
        for i in ITEMS:
            print(f"\n{m} {i}: arm n MAE medAE bias rho cover | MAE first20")
            for a in sorted(x for mm, x in D if mm == m):
                r, r2 = row(m, a, i, T), row(m, a, i, T[:20])
                print(f"{a:8} {r[0]:2d} {r[1]:5.2f} {r[2]:5.2f} {r[3]:+6.2f} {r[4]:5.2f} {r[5]:4.0%} | {r2[1]:5.2f} rho {r2[4]:.2f}")
    print()
    for m in ("opus", "haiku", "flash"):
        for i in ITEMS:
            for a, b in (("none", "R60"), ("none", "F60"), ("none", "FR60"), ("R60", "F60"), ("R60", "FR60"), ("F60", "FR60"), ("R10", "R60"), ("F10", "F60"), ("FR10", "FR60"), ("R60", "cat_R60"), ("R60", "fam_R60"), ("cat_R60", "fam_R60"), ("none", "fam_R0"), ("none", "cat_R0")):
                print(contrast(m, a, b, i, T))
