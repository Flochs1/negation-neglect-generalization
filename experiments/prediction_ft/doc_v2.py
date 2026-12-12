"""Numbers for the round 2 findings doc (12 December 2026 layout): fine-tuning by passes, in-context learning by number of
results, in family against out of family, and where the error falls by quartile. No new runs.
    PF_ROUND=v2 uv run python doc_v2.py      -> results_v2/doc_v2.json and a printout

Metrics per predictor on a set of held-out experiments:
  mae    mean absolute error over the two numbers (unreadable fine-tuned replies count as 50, as in score_v2.py)
  rank   Spearman rank correlation per number, averaged over the two numbers
  auroc  per number: how well the prediction separates experiments whose measured result is above the median of the
         collaborator's training experiments from those below; averaged over the two numbers
Baselines: the training mean (one number for every experiment) and the family mean (the mean of the training
experiments of the same family; the training mean where the family has none, i.e. out of family).
Significance: paired bootstrap over experiments (4,000 resamples) of the difference in the metric, 95% interval and a
two-sided bootstrap p; not corrected for the number of comparisons. Differences between groups (in family against out
of family) resample each group on its own.
"""

import json
import os
from collections import defaultdict

import numpy as np

os.environ["PF_ROUND"] = "v2"
import opus_eval as o  # noqa: E402
import score_v2 as s  # noqa: E402

B = 4000
rng = np.random.default_rng(0)
P = s.load()


def claude(folder: str, arm: str) -> dict:
    return {f.stem: list(json.loads(f.read_text())["pred"].values()) for f in (o.RES / folder / arm).glob("*.json")}


for folder in ("opus", "haiku"):
    for arm in ("reason", "ctx_reason", "c90", "c300", "in5", "in5_300"):
        P[f"{folder}__{arm}"] = claude(folder, arm)


def fam_mean(src: str) -> dict:
    tr = s.TRAIN[src]
    allm = np.array([list(t["actual"].values()) for t in tr], float).mean(0)
    by = defaultdict(list)
    for t in tr:
        by[t["family"]].append(list(t["actual"].values()))
    return {r["id"]: (np.mean(by[r["family"]], 0) if by.get(r["family"]) else allm) for r in s.TEST[src]}


def pred(key: str, rs: list, src: str) -> np.ndarray | None:
    if key == "mean":
        return s.arr(P, "mean", rs, src)
    if key == "fammean":
        fm = fam_mean(src)
        return np.array([fm[r["id"]] for r in rs], float)
    if any(r["id"] not in P[key] for r in rs) and not key.startswith(("inkling", "nemotron")):
        return None
    return s.arr(P, key, rs, src)


def auroc(p: np.ndarray, a: np.ndarray, thr: np.ndarray) -> float:
    out = []
    for j in range(2):
        y = a[:, j] > thr[j]
        pos, neg = p[y, j], p[~y, j]
        if len(pos) == 0 or len(neg) == 0:
            continue
        gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
        out.append(gt)
    return float(np.mean(out)) if out else float("nan")


THR = {src: np.median(np.array([list(t["actual"].values()) for t in s.TRAIN[src]], float), 0) for src in s.WHO}


def metric(m: str, p: np.ndarray, a: np.ndarray, src: str) -> float:
    if m == "mae":
        return float(np.abs(p - a).mean())
    if m == "rank":
        return s.rank(p, a)
    return auroc(p, a, THR[src])


METRICS = ("mae", "rank", "auroc")
IDX = {}


def boot_idx(n: int) -> np.ndarray:
    if n not in IDX:
        IDX[n] = rng.integers(0, n, (B, n))
    return IDX[n]


def paired(ka: str, kb: str, rs: list, src: str, m: str) -> dict | None:
    """b minus a, i.e. the change from a to b."""
    pa, pb = pred(ka, rs, src), pred(kb, rs, src)
    if pa is None or pb is None:
        return None
    a = np.array([list(r["actual"].values()) for r in rs], float)
    d0 = metric(m, pb, a, src) - metric(m, pa, a, src)
    if m == "mae":  # fast path
        e = np.abs(pb - a).mean(1) - np.abs(pa - a).mean(1)
        bs = e[boot_idx(len(rs))].mean(1)
    else:
        bs = np.array([metric(m, pb[i], a[i], src) - metric(m, pa[i], a[i], src) for i in boot_idx(len(rs))[: B // 4]])
    bs = bs[~np.isnan(bs)]
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {"a": ka, "b": kb, "metric": m, "n": len(rs), "diff": round(d0, 3), "lo": round(float(np.quantile(bs, .025)), 3),
            "hi": round(float(np.quantile(bs, .975)), 3), "p": round(float(p), 4)}  # fmt: skip


def unpaired_gain(ka: str, kb: str, g1: list, g2: list, src: str, m: str) -> dict:
    """(gain a->b in g1) minus (gain a->b in g2), gain = change in the metric."""
    def gain(rs, idx):
        rs = [rs[i] for i in idx]
        a = np.array([list(r["actual"].values()) for r in rs], float)
        return metric(m, pred(kb, rs, src), a, src) - metric(m, pred(ka, rs, src), a, src)
    d0 = gain(g1, range(len(g1))) - gain(g2, range(len(g2)))
    n = B // 4
    bs = np.array([gain(g1, rng.integers(0, len(g1), len(g1))) - gain(g2, rng.integers(0, len(g2), len(g2))) for _ in range(n)])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {"a": ka, "b": kb, "metric": m, "diff": round(d0, 3), "lo": round(float(np.quantile(bs, .025)), 3), "hi": round(float(np.quantile(bs, .975)), 3), "p": round(float(p), 4)}


OUT = {"levels": [], "contrasts": [], "groups": [], "quartiles": []}
FT = {"ink0": "inkling2s__base", "ink2": "inkling2s__both__full__e2", "ink4": "inkling2s__both__full__e4",
      "nem0": "nemotron30b__base", "nem2": "nemotron30b__both__full__e2", "nem4": "nemotron30b__both__full__e4"}  # fmt: skip
CL = {f"{m}{n}": f"{m}__{a}" for m in ("opus", "haiku") for n, a in (("0", "reason"), ("30", "ctx_reason"), ("90", "c90"), ("300", "c300"), ("5in", "in5"), ("300+5in", "in5_300"))}
ALL = {"mean": "mean", "fammean": "fammean", **FT, **CL}

for src in s.WHO:
    rs_all = s.TEST[src]
    groups = {"all": rs_all, "in": [r for r in rs_all if r["stratum"].startswith("in_")], "out": [r for r in rs_all if not r["stratum"].startswith("in_")]}
    for g, rs in groups.items():
        a = np.array([list(r["actual"].values()) for r in rs], float)
        for name, key in ALL.items():
            p = pred(key, rs, src)
            if p is None:
                continue
            OUT["levels"].append({"src": src, "group": g, "n": len(rs), "pred": name, **{m: round(metric(m, p, a, src), 3) for m in METRICS}})
    # contrasts on all held-out experiments (and in family for the same-family versions)
    steps = [("ink0", "ink2"), ("ink2", "ink4"), ("ink0", "ink4"), ("nem0", "nem2"), ("nem2", "nem4"), ("nem0", "nem4"),
             ("opus0", "opus30"), ("opus30", "opus90"), ("opus90", "opus300"), ("opus0", "opus300"),
             ("haiku0", "haiku30"), ("haiku30", "haiku90"), ("haiku90", "haiku300"), ("haiku0", "haiku300"),
             ("opus0", "haiku0"), ("opus300", "haiku300"), ("ink4", "opus300"), ("ink4", "opus0"), ("mean", "fammean"),
             ("fammean", "ink4"), ("fammean", "opus300"), ("haiku0", "ink0"), ("haiku0", "ink4"), ("haiku300", "ink4")]  # fmt: skip
    in_steps = [("opus0", "opus5in"), ("opus300", "opus5in"), ("opus5in", "opus300+5in"), ("haiku0", "haiku5in"), ("haiku300", "haiku5in"),
                ("haiku5in", "haiku300+5in"), ("fammean", "opus5in"), ("ink4", "opus5in"), ("ink0", "ink4"), ("nem0", "nem4")]  # fmt: skip
    for g, lst in (("all", steps), ("in", in_steps + steps[:14]), ("out", steps[:14])):
        for ka, kb in lst:
            for m in METRICS:
                c = paired(ALL[ka], ALL[kb], groups[g], src, m)
                if c:
                    OUT["contrasts"].append({"src": src, "group": g, "from": ka, "to": kb, **{k: v for k, v in c.items() if k not in ("a", "b")}})
    # fine-tuning gain in family against out of family
    for ka, kb in (("ink0", "ink4"), ("nem0", "nem4"), ("ink0", "ink2"), ("ink2", "ink4"), ("opus0", "opus300")):
        for m in METRICS:
            OUT["groups"].append({"src": src, "from": ka, "to": kb, **unpaired_gain(ALL[ka], ALL[kb], groups["in"], groups["out"], src, m)})
    # quartiles of the starting predictor's error
    a_all = np.array([list(r["actual"].values()) for r in rs_all], float)
    for chain in (("ink0", "ink2", "ink4"), ("nem0", "nem2", "nem4"), ("opus0", "opus30", "opus90", "opus300"), ("haiku0", "haiku30", "haiku90", "haiku300")):
        e0 = np.abs(pred(ALL[chain[0]], rs_all, src) - a_all).mean(1)
        q = np.digitize(e0, np.quantile(e0, [.25, .5, .75]))
        for qi in range(4):
            sub = [r for r, k in zip(rs_all, q) if k == qi]
            a = np.array([list(r["actual"].values()) for r in sub], float)
            row = {"src": src, "chain": chain[0][:-1], "quartile": qi + 1, "n": len(sub), "lo_err": round(float(e0[q == qi].min()), 1), "hi_err": round(float(e0[q == qi].max()), 1)}
            for step in chain:
                p = pred(ALL[step], sub, src)
                row[step] = {m: round(metric(m, p, a, src), 3) for m in ("mae", "rank")}
            for x, y in zip(chain, chain[1:]):
                c = paired(ALL[x], ALL[y], sub, src, "mae")
                row[f"{x}->{y}"] = {k: c[k] for k in ("diff", "lo", "hi", "p")}
            OUT["quartiles"].append(row)
    print(src, "done", flush=True)

(s.RES / "doc_v2.json").write_text(json.dumps(OUT, indent=1))
for L in OUT["levels"]:
    if L["group"] == "all":
        print(L["src"], L["pred"], L["mae"], L["rank"], L["auroc"])
