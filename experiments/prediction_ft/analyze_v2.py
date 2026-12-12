"""Round 2 follow-up questions on existing predictions (no new runs):  uv run python analyze_v2.py
Error correlation between predictors and within families; where the gain from context / fine-tuning falls;
round 1 against round 2 on experiments held out in both."""

import json
from collections import defaultdict

import numpy as np

import score_v2 as s

P = s.load()
I, N = "inkling2s", "nemotron30b"


def preds(s_):
    d = {"Opus": "opus__reason", "Opus+30": "opus__ctx_reason", "Ink untrained": f"{I}__base", "Ink own": f"{I}__{s_}__full__e2",
         "Ink both": f"{I}__both__full__e2", "Nem untrained": f"{N}__base", "Nem own": f"{N}__{s_}__full__e2", "Nem both": f"{N}__both__full__e2"}  # fmt: skip
    return d


def icc(e, fam):  # share of the variance of per-experiment signed error that lies between families
    g = defaultdict(list)
    for x, f in zip(e, fam):
        g[f].append(x)
    g = [np.array(v) for v in g.values() if len(v) > 1]
    n = sum(len(v) for v in g)
    k = len(g)
    grand = np.concatenate(g).mean()
    msb = sum(len(v) * (v.mean() - grand) ** 2 for v in g) / (k - 1)
    msw = sum(((v - v.mean()) ** 2).sum() for v in g) / (n - k)
    n0 = (n - sum(len(v) ** 2 for v in g) / n) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


for s_ in s.WHO:
    rs = s.TEST[s_]
    a = np.array([list(r["actual"].values()) for r in rs], float)
    fam = [r["family"] for r in rs]
    E = {k: s.arr(P, v, rs, s_) - a for k, v in preds(s_).items()}
    E["Training mean"] = s.arr(P, "mean", rs, s_) - a
    names = list(E)
    print(f"\n===== {s.WHO[s_]} ({len(rs)} held out, {len(set(fam))} families) =====")
    print("\n2. correlation of signed errors between predictors (both numbers pooled)")
    print(" " * 14 + " ".join(f"{n[:9]:>9}" for n in names))
    for x in names:
        print(f"{x:14}" + " ".join(f"{np.corrcoef(E[x].ravel(), E[y].ravel())[0, 1]:9.2f}" for y in names))
    print("\n   within one predictor: bias, spread, share of error variance between families (ICC), corr. of the two numbers' errors")
    for x in names:
        e = E[x].mean(1)
        print(f"   {x:14} mean signed {E[x].mean():+6.1f}  sd {E[x].std():5.1f}  ICC {icc(e, fam):5.2f}  r(num1,num2) {np.corrcoef(E[x][:, 0], E[x][:, 1])[0, 1]:5.2f}")
    print("\n3/5. where the gain falls (gain = error before minus error after, per experiment, mean of the two numbers)")
    for before, after in [("Opus", "Opus+30"), ("Ink untrained", "Ink own"), ("Ink untrained", "Ink both"), ("Nem untrained", "Nem own"), ("Nem untrained", "Nem both")]:
        b, f_ = np.abs(E[before]).mean(1), np.abs(E[after]).mean(1)
        g = b - f_
        o = np.argsort(-g)
        top = g[o][: max(1, len(g) // 10)].sum() / g.sum() if g.sum() else float("nan")
        q = np.quantile(b, [0.25, 0.5, 0.75])
        bins = np.digitize(b, q)
        strat = defaultdict(list)
        for x, r in zip(g, rs):
            strat[r["stratum"]].append(x)
        print(f"\n   {before} -> {after}: mean gain {g.mean():+.1f}; better on {100 * (g > 1).mean():.0f}%, worse on {100 * (g < -1).mean():.0f}%, within 1 point on {100 * (np.abs(g) <= 1).mean():.0f}%;"
              f" top 10% of experiments carry {100 * top:.0f}% of the net gain")
        print("     by error before (quartiles): " + "  ".join(f"[{'<' if i == 0 else ''}{'%.0f' % (q[i - 1] if i else q[0])}{'+' if i == 3 else ''}] before {b[bins == i].mean():.1f} gain {g[bins == i].mean():+.1f}" for i in range(4)))
        print("     by kind: " + "  ".join(f"{k} {np.mean(v):+.1f}" for k, v in strat.items()))
        fg = defaultdict(list)
        for i, r in enumerate(rs):
            fg[r["family"]].append((b[i], g[i]))
        fams = [(k, len(v), np.mean([x[0] for x in v]), np.mean([x[1] for x in v])) for k, v in fg.items()]
        fb, fgn = np.array([x[2] for x in fams]), np.array([x[3] for x in fams])
        t = np.quantile(fb, [1 / 3, 2 / 3])
        tb = np.digitize(fb, t)
        tot = sum(x[1] * x[3] for x in fams)
        big = sorted(fams, key=lambda x: -x[1] * x[3])
        print(f"     families ({len(fams)}): corr(family error before, family gain) {np.corrcoef(fb, fgn)[0, 1]:.2f}; by tercile of family error before: "
              + "  ".join(f"before {fb[tb == i].mean():.1f} gain {fgn[tb == i].mean():+.1f}" for i in range(3))
              + f"; families that got worse: {int((fgn < -1).sum())}; top 5 families carry {100 * sum(x[1] * x[3] for x in big[:5]) / tot:.0f}% of the net gain")
        # split-half check against regression to the mean: bin on number 1's error before, measure gain on number 2
        b1, g2 = np.abs(E[before])[:, 0], (np.abs(E[before]) - np.abs(E[after]))[:, 1]
        q1 = np.digitize(b1, np.quantile(b1, [0.25, 0.5, 0.75]))
        print("     check (bin on number 1's error before, gain on number 2): " + "  ".join(f"{g2[q1 == i].mean():+.1f}" for i in range(4)))

# 4. round 1 against round 2 on experiments held out in both
R1 = json.loads((s.HERE / "round1" / "findings_data.json").read_text())
r1ex = {x["id"]: x for x in R1["experiments"]}
print("\n===== 4. round 1 against round 2, experiments held out in both rounds with unchanged measured values =====")
for s_ in s.WHO:
    com = [r for r in s.TEST[s_] if r["id"] in r1ex and r1ex[r["id"]]["split"] == "test"]
    same = [r for r in com if list(r["actual"].values()) == list(r1ex[r["id"]]["actual"].values())]
    print(f"\n{s.WHO[s_]}: held out in both {len(com)}, of which same measured values {len(same)}; kinds now: " + str({k: sum(r['stratum'] == k for r in same) for k in {r['stratum'] for r in same}}))
    if len(same) < 5:
        continue
    for label, grp in [("all", same)] + [(k, [r for r in same if r["stratum"] == k]) for k in sorted({r["stratum"] for r in same})]:
        if len(grp) < 5:
            continue
        a = np.array([list(r["actual"].values()) for r in grp], float)
        def m1(d):
            return np.abs(np.array([d.get(r["id"]) or [50, 50] for r in grp], float) - a).mean()
        def m2(k):
            return np.abs(s.arr(P, k, grp, s_) - a).mean()
        row = [f"Opus {m1(R1['opus']['reason']):.1f} -> {m2('opus__reason'):.1f}", f"Opus+30 {m1(R1['opus']['ctx_reason']):.1f} -> {m2('opus__ctx_reason'):.1f}"]
        for m in (I, N):
            row.append(f"{m} untrained {m1(R1['finetuned'][m + '__base']):.1f} -> {m2(m + '__base'):.1f}")
            for st in ("half__e5", "full__e5", "full__e9"):
                k = f"{m}__{s_}__{st}"
                if k in R1["finetuned"]:
                    row.append(f"{m} own r1 {st} {m1(R1['finetuned'][k]):.1f}")
            row.append(f"{m} own r2 e2 {m2(f'{m}__{s_}__full__e2'):.1f}")
        print(f"  {label} (n={len(grp)}): " + " | ".join(row))
print("\nround 1 keys:", sorted(R1["finetuned"])[:6], list(R1["opus"]))
