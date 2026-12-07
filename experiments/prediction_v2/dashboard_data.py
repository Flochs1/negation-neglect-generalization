"""Writes contrasts.json and arms.json for the "Forecasting with Context" dashboard from the saved predictions of both studies.
Run from experiments/prediction_v2: uv run --with scipy python <this file> <outdir>"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
import score_em as E
import score_gabe as G

out = Path(sys.argv[1]); code = Path(__file__).read_text()
rng = np.random.default_rng(0)

def contrast(D, err, ts, m, a, b, i):
    ts = [t for t in ts if t in D[m, a] and t in D[m, b]]
    d = np.array([err(m, b, t, i) - err(m, a, t, i) for t in ts])
    flips = (rng.choice([-1, 1], (20000, len(d))) * d).mean(1)
    bs = rng.choice(d, (10000, len(d))).mean(1)
    return dict(n=len(ts), mae_a=round(float(np.mean([err(m, a, t, i) for t in ts])), 2),
                mae_b=round(float(np.mean([err(m, b, t, i) for t in ts])), 2), change=round(float(d.mean()), 2),
                lo=round(float(np.percentile(bs, 2.5)), 2), hi=round(float(np.percentile(bs, 97.5)), 2),
                p=round(float((np.abs(flips) >= abs(d.mean()) - 1e-12).mean()), 4))

from scipy.stats import rankdata, spearmanr
THRESH = {"em-search": 10.0, "gabe": 50.0}  # a target is "high" when its measured value is at or above this


def auroc_m(P, y):
    """AUROC of each row of P (predictions) against the boolean vector y; nan if y has one class."""
    P = np.atleast_2d(np.asarray(P, float)); y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.full(len(P), np.nan)
    R = rankdata(P, axis=1)
    return (R[:, y].sum(1) - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def rho_m(P, act):
    """Spearman correlation of each row of P with act."""
    R = rankdata(np.atleast_2d(np.asarray(P, float)), axis=1); a = rankdata(act)
    R = R - R.mean(1, keepdims=True); a = a - a.mean()
    den = np.sqrt((R ** 2).sum(1) * (a ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (R * a).sum(1) / den, np.nan)


def metric(which, study, P, y):
    return auroc_m(P, y >= THRESH[study]) if which == "auroc" else rho_m(P, y)


def ranked(study, D, act, ts, m, a, b, i, which):
    """Paired test of a rank metric between two arms: swap the two arms' predictions per target at random (p);
    bootstrap over targets (95% interval)."""
    ts = [t for t in ts if t in D[m, a] and t in D[m, b]]
    pa = np.array([D[m, a][t][i]["point"] for t in ts], float)
    pb = np.array([D[m, b][t][i]["point"] for t in ts], float)
    y = np.array([act[t][i] for t in ts], float)
    va, vb = metric(which, study, pa, y)[0], metric(which, study, pb, y)[0]
    obs = vb - va
    sw = rng.random((4000, len(ts))) < 0.5
    perm = metric(which, study, np.where(sw, pa, pb), y) - metric(which, study, np.where(sw, pb, pa), y)
    idx = rng.integers(0, len(ts), (4000, len(ts)))
    bs = np.array([metric(which, study, np.stack([pb[j], pa[j]]), y[j]) for j in idx])
    bs = bs[:, 0] - bs[:, 1]
    bs = bs[~np.isnan(bs)]
    r2 = lambda v: None if np.isnan(v) else round(float(v), 3)
    return {f"{which}_a": r2(va), f"{which}_b": r2(vb), f"{which}_change": r2(obs),
            f"{which}_lo": r2(np.percentile(bs, 2.5)) if len(bs) else None, f"{which}_hi": r2(np.percentile(bs, 97.5)) if len(bs) else None,
            f"{which}_p": None if np.isnan(obs) else round(float((np.abs(perm) >= abs(obs) - 1e-12).mean()), 4)}


def auroc(pred, y):
    return auroc_m(pred, y)[0]


def rho(pred, act):
    return rho_m(pred, act)[0]


# Nearest-neighbour baseline ("nn"): no model, the point is the plain average of the results the arm shows.
# Family arms (alone or with outside sets): the average of the family's results only. Outside arms: the average of
# those k outside results. Nothing: the average of every outside set. Arms without results (findings only) are skipped.
import build_em as BE, build_gabe as BG


def add_nn(D, act, ts, B, items, fams):
    for (m, a) in list(D):
        if m != "opus" or (a != "none" and "R" not in a):
            continue
        mm = re.fullmatch(r"(?:(\w+?)_)?(FR|R)?(\d+)?", "" if a == "none" else a)
        fam, k = mm.group(1), int(mm.group(3) or 0)
        for t in ts:
            if fam in fams:
                src = B.draw(t, fam)
            else:
                pool = B.draw(t, "out")
                src = pool[:k] if k else pool
            if src:
                D["nn", a][t] = {i: {"point": float(np.mean([act[o][i] for o in src]))} for i in items}


add_nn(E.D, E.ACT, E.T, BE, E.ITEMS, ("fam", "cat"))
add_nn(G.D, G.ACT, G.T, BG, G.ITEMS, ("twin", "line", "claim"))
G.MODELS = G.MODELS + ["nn"]


rows, arms = [], []
Q = {"A": "Outside context vs nothing", "B": "Family context vs nothing", "C": "Outside context on top of family",
     "D": "Findings on top of results", "E": "Results on top of findings",
     "F": "Model vs the plain average of the same results"}
fam = [t for t in E.T if t in E.D["opus", "fam_R0"]]
em = [("A", "outside", E.T, "none", f"{w}60") for w in ("R", "F", "FR")]
em += [("B", "family", fam, "none", f"fam_{w}0") for w in ("R", "F", "FR")]
em += [("C", "family", fam, f"fam_{w}0", f"fam_{w}60") for w in ("R", "F", "FR")]
em += [("D", "outside", E.T, "R60", "FR60"), ("D", "family", fam, "fam_R0", "fam_FR0"),
       ("E", "outside", E.T, "F60", "FR60"), ("E", "family", fam, "fam_F0", "fam_FR0")]
for fa in ("fam_R0", "fam_FR0", "R60", "FR60"):  # the model with these results vs their plain average
    for m in ("opus", "haiku", "flash"):
        if (m, fa) in E.D and ("nn", fa) in E.D:
            E.D[m, f"nn@{fa}"] = E.D["nn", fa]
    em.append(("F", "family" if fa.startswith("fam") else "outside", fam if fa.startswith("fam") else E.T, f"nn@{fa}", fa))
for q, ctx, ts, a, b in em:
    for m in ("opus", "haiku", "flash", "nn"):
        for i in E.ITEMS:
            if (m, a) in E.D and (m, b) in E.D and not (m == "nn" and q == "F"):
                rows.append(dict(key=f"em-search|{m}|{i}|{a}|{b}", study="em-search", model=m, reading=i, question=q, question_text=Q[q], context=ctx, a=a, b=b, **contrast(E.D, E.err, ts, m, a, b, i),
                             **ranked("em-search", E.D, E.ACT, ts, m, a, b, i, "auroc"), **ranked("em-search", E.D, E.ACT, ts, m, a, b, i, "rho")))
gb = []
for q, pairs in zip("ABCDE", [p for _, p in G.Q]):
    for a, b in pairs:
        fam_ = next((f for f in ("twin", "line", "claim") if f in a or f in b), "outside")
        gb.append((q, fam_, a, b))
for fa in ("twin_R0", "twin_FR0", "line_R0", "claim_R0", "R60", "FR60"):
    for m in G.MODELS:
        if m != "nn" and (m, fa) in G.D and ("nn", fa) in G.D:
            G.D[m, f"nn@{fa}"] = G.D["nn", fa]
    gb.append(("F", fa.split("_")[0] if "_" in fa else "outside", f"nn@{fa}", fa))
for q, ctx, a, b in gb:
    for m in G.MODELS:
        if (m, a) not in G.D or (m, b) not in G.D or (m == "nn" and q == "F"):
            continue
        for i in G.ITEMS:
            rows.append(dict(key=f"gabe|{m}|{i}|{a}|{b}", study="gabe", model=m, reading=i, question=q, question_text=Q[q], context=ctx, a=a, b=b, **contrast(G.D, G.err, G.T, m, a, b, i),
                         **ranked("gabe", G.D, G.ACT, G.T, m, a, b, i, "auroc"), **ranked("gabe", G.D, G.ACT, G.T, m, a, b, i, "rho")))
for study, D, err, items, ts, act in (("em-search", E.D, E.err, E.ITEMS, E.T, E.ACT), ("gabe", G.D, G.err, G.ITEMS, G.T, G.ACT)):
    for (m, a), v in sorted(D.items()):
        if m in ("sol", "luna") or a.startswith("nn@"): continue
        for i in items:
            tt = [t for t in ts if t in v]
            pr = [v[t][i]["point"] for t in tt]; y = [act[t][i] for t in tt]
            au, rh = auroc(pr, np.array(y) >= THRESH[study]), rho(pr, y)
            arms.append(dict(key=f"{study}|{m}|{i}|{a}", study=study, model=m, reading=i, arm=a, n=len(tt), mae=round(float(np.mean([err(m, a, t, i) for t in tt])), 2),
                             auroc=None if np.isnan(au) else round(float(au), 3), rho=None if np.isnan(rh) else round(float(rh), 3),
                             high=int(sum(x >= THRESH[study] for x in y))))
meta = [{"label": "make_data.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "experiments/prediction_v2/results/{em_search,gabe}/<model>/<target>__<arm>.json and sources/*/actuals.json"}]
(out / "contrasts.json").write_text(json.dumps({"rows": rows, "meta": meta}))
(out / "arms.json").write_text(json.dumps({"rows": arms, "meta": meta}))
print(len(rows), len(arms))
