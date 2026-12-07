"""Round 2 (data_v2/, results_v2/): grades every predictor on the 469 held-out experiments and tests the differences.
Plain arithmetic, no model call.

    uv run python experiments/prediction_ft/score_v2.py   ->  results_v2/dashboard/r2_summary.csv, r2_contrasts.csv,
                                                              results_v2/summary_v2.md

Predictors: always the training mean; each model untrained; each model after its 2 passes on the same collaborator's
experiments, on the other's, on both; Claude Opus 5.5 with reasoning, without and with 30 out-of-family training
experiments in its prompt. Per experiment the error is the mean absolute error over its two numbers (0-100 scale); an
unreadable reply counts as 50 per number, a reply with the wrong labels is read by position.

Metrics: mae, rmse, within10 (% of numbers within 10 points), rank (Spearman, mean of the two numbers).
Differences are paired over the same held-out experiments: 95% bootstrap interval (10,000 resamples of experiments)
for every metric, and for mae a two-sided sign-flip permutation p (10,000 flips), Holm-corrected over the headline
contrasts (all held-out experiments of a collaborator, both collaborators together = one family of tests).
"""

import csv
import json
import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results_v2"
EX = {r["id"]: r for r in map(json.loads, (HERE / "data_v2/examples.jsonl").read_text().splitlines())}
RNG = np.random.default_rng(0)
WHO = {"gabe": "Gabriel", "em": "makiba11"}
MODEL = {"inkling2s": "Inkling 2 Small", "nemotron30b": "Nemotron 30B"}
KIND = {"in_claim": "In family (claim also trained on)", "ood_claim": "Out of family (whole claim held out)",
        "in_lineage": "In family (lineage also trained on)", "ood_lineage": "Out of family (whole lineage held out)",
        "ood_category": "Out of family (whole category held out)"}  # fmt: skip
DEC = {"mae": 1, "rmse": 1, "within10": 0, "rank": 2}


def dropped() -> set[str]:  # Gabriel's training experiments not trained on (train_eval.py, same draw)
    ids = sorted(i for i, r in EX.items() if r["source"] == "gabe" and r["split"] == "train")
    random.Random("0|drop").shuffle(ids)
    return set(ids[:110])


DROPPED = dropped()
TEST = {s: [r for r in EX.values() if r["source"] == s and r["split"] == "test"] for s in WHO}
TRAIN = {s: [r for r in EX.values() if r["source"] == s and r["split"] == "train" and r["id"] not in DROPPED] for s in WHO}


def by_position(raw, actual: dict):
    nums = re.findall(r":\s*(-?\d+(?:\.\d+)?)\s*[,}]", raw) if isinstance(raw, str) else []
    return {k: min(100.0, max(0.0, float(v))) for k, v in zip(actual, nums)} if len(nums) == 2 else None


def load() -> dict:
    """predictor key -> {experiment id: [a, b] or None}"""
    P = {}
    for f in sorted((RES / "preds").glob("*.json")):
        P[f.stem] = {x["id"]: (lambda p: p and list(p.values()))(x["pred"] or by_position(x["raw"], EX[x["id"]]["actual"]))
                     for x in json.loads(f.read_text())}  # fmt: skip
    for arm in ("reason", "ctx_reason"):
        P[f"opus__{arm}"] = {f.stem: list(json.loads(f.read_text())["pred"].values()) for f in (RES / "opus" / arm).glob("*.json")}
    return P


def predictors(P: dict, s: str) -> dict:
    """name -> (key in P or the training mean, kind)"""
    other = "em" if s == "gabe" else "gabe"
    out = {"Always the training mean": ("mean", "reference")}
    for m, name in MODEL.items():
        out[f"{name}, untrained"] = (f"{m}__base", "untrained")
        out[f"{name}, fine-tuned on {WHO[s]}'s"] = (f"{m}__{s}__full__e2", "fine-tuned")
        out[f"{name}, fine-tuned on both"] = (f"{m}__both__full__e2", "fine-tuned on both")
        out[f"{name}, fine-tuned on {WHO[other]}'s only"] = (f"{m}__{other}__full__e2", "fine-tuned on the other")
    out["Opus 5.5, with reasoning"] = ("opus__reason", "Opus")
    out["Opus 5.5, with reasoning, 30 in context"] = ("opus__ctx_reason", "Opus with context")
    return {k: v for k, v in out.items() if v[0] == "mean" or v[0] in P}


def arr(P: dict, key: str, rs: list, s: str) -> np.ndarray:
    if key == "mean":
        m = np.array([list(r["actual"].values()) for r in TRAIN[s]], float).mean(0)
        return np.tile(m, (len(rs), 1))
    return np.array([P[key].get(r["id"]) or [50.0, 50.0] for r in rs], float)


def rank(p, a):
    def rk(x):
        o = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        for v in np.unique(x):  # ties share the mean rank
            r[x == v] = r[x == v].mean()
        return r

    out = []
    for j in range(2):
        x, y = rk(p[:, j]), rk(a[:, j])
        out.append(float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0)
    return float(np.mean(out))


METRIC = {"mae": lambda p, a: float(np.abs(p - a).mean()), "rmse": lambda p, a: float(np.sqrt(((p - a) ** 2).mean())),
          "within10": lambda p, a: float((np.abs(p - a) <= 10).mean() * 100), "rank": rank}  # fmt: skip


def fmt(v, m):
    return f"{v:.{DEC[m]}f}"


def main() -> None:
    P = load()
    summary, contrasts = [], []
    for s in WHO:
        other = "em" if s == "gabe" else "gabe"
        I, N = MODEL["inkling2s"], MODEL["nemotron30b"]
        own = f"fine-tuned on {WHO[s]}'s"
        O, OC, TM = "Opus 5.5, with reasoning", "Opus 5.5, with reasoning, 30 in context", "Always the training mean"
        pairs = ([(f"{m}, {own}", f"{m}, untrained") for m in (I, N)] + [(f"{m}, {own}", TM) for m in (I, N)]
                 + [(f"{m}, fine-tuned on both", f"{m}, {own}") for m in (I, N)]
                 + [(f"{m}, fine-tuned on {WHO[other]}'s only", f"{m}, untrained") for m in (I, N)]
                 + [(f"{I}, {own}", f"{N}, {own}"), (O, TM), (O, f"{I}, untrained"), (OC, O), (OC, TM)]
                 + [(OC, f"{m}, {own}") for m in (I, N)]
                 + [(f"{m}, fine-tuned on both", f"{m}, untrained") for m in (I, N)]
                 + [(OC, f"{m}, fine-tuned on both") for m in (I, N)])  # fmt: skip
        preds = predictors(P, s)
        for scope in ["all"] + list(dict.fromkeys(r["stratum"] for r in TEST[s])):
            rs = [r for r in TEST[s] if scope in ("all", r["stratum"])]
            # the same experiments for every predictor: those both Opus arms answered (all, unless the run was cut short)
            for key in ("opus__reason", "opus__ctx_reason"):
                if key in P:
                    rs = [r for r in rs if r["id"] in P[key]]
            a = np.array([list(r["actual"].values()) for r in rs], float)
            A = {name: arr(P, key, rs, s) for name, (key, _) in preds.items()}
            idx = RNG.integers(0, len(rs), (10000, len(rs)))
            flips = RNG.choice((-1.0, 1.0), (10000, len(rs)))
            for metric, f in METRIC.items():
                for name, (key, kind) in preds.items():
                    if metric == "rank" and key == "mean":
                        continue
                    unread = 0 if key == "mean" else sum(P[key].get(r["id"]) is None for r in rs)
                    summary.append(dict(id=f"{metric}|{s}|{scope}|{name}", metric=metric, tested_on=s, tested_name=WHO[s], scope=scope,
                                        group_name="All held-out" if scope == "all" else KIND[scope], n=len(rs), predictor_name=name,
                                        kind=kind, value=fmt(f(A[name], a), metric), unreadable=unread))  # fmt: skip
                for x, y in pairs:
                    if x not in A or y not in A:
                        continue
                    d = f(A[x], a) - f(A[y], a)
                    if metric == "mae":  # a mean over experiments: vectorised
                        e = np.abs(A[x] - a).mean(1) - np.abs(A[y] - a).mean(1)
                        bs = e[idx].mean(1)
                        p = float(((np.abs((flips * e).mean(1)) >= abs(e.mean()) - 1e-12).sum() + 1) / 10001)
                    else:
                        bs = np.array([f(A[x][i], a[i]) - f(A[y][i], a[i]) for i in idx[:2000]])
                        p = None
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    contrasts.append(dict(id=f"{metric}|{s}|{scope}|{x}|{y}", metric=metric, tested_on=s, tested_name=WHO[s], scope=scope,
                                          group_name="All held-out" if scope == "all" else KIND[scope], n=len(rs), a_name=x, b_name=y,
                                          a=fmt(f(A[x], a), metric), b=fmt(f(A[y], a), metric), diff=f"{d:+.{DEC[metric]}f}",
                                          lo=f"{lo:+.{DEC[metric]}f}", hi=f"{hi:+.{DEC[metric]}f}", p=p, p_holm=None,
                                          clear="yes" if lo > 0 or hi < 0 else "no"))  # fmt: skip
    head = sorted((c for c in contrasts if c["metric"] == "mae" and c["scope"] == "all"), key=lambda c: c["p"])
    worst = 0.0
    for i, c in enumerate(head):  # Holm
        worst = max(worst, min(1.0, c["p"] * (len(head) - i)))
        c["p_holm"] = worst
    for c in contrasts:
        c["p"] = "" if c["p"] is None else f"{c['p']:.4f}"
        c["p_holm"] = "" if c["p_holm"] is None else f"{c['p_holm']:.4f}"
    out = RES / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("r2_summary", summary), ("r2_contrasts", contrasts)):
        with (out / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["# Round 2: held-out error (mean absolute error in points; lower is better)", ""]
    for s in WHO:
        scopes = list(dict.fromkeys(r["scope"] for r in summary if r["tested_on"] == s))
        n = {sc: next(r["n"] for r in summary if r["tested_on"] == s and r["scope"] == sc) for sc in scopes}
        md += [f"## {WHO[s]}'s held-out experiments", "", "| predictor | " + " | ".join(f"{sc} ({n[sc]})" for sc in scopes) + " | rank corr. (all) | within 10 (all) | unreadable |",
               "|---|" + "---|" * (len(scopes) + 3)]  # fmt: skip
        get = lambda m, sc, name: next((r for r in summary if r["metric"] == m and r["tested_on"] == s and r["scope"] == sc and r["predictor_name"] == name), None)  # noqa: E731
        for name in predictors(P, s):
            rk, w10 = get("rank", "all", name), get("within10", "all", name)
            md.append(f"| {name} | " + " | ".join(get("mae", sc, name)["value"] for sc in scopes)
                      + f" | {rk['value'] if rk else ''} | {w10['value']}% | {get('mae', 'all', name)['unreadable']} |")
        md += ["", "| A minus B (all held-out) | A | B | difference [95% interval] | p | p, Holm |", "|---|---|---|---|---|---|"]
        for c in contrasts:
            if c["metric"] == "mae" and c["tested_on"] == s and c["scope"] == "all":
                md.append(f"| {c['a_name']} minus {c['b_name']} | {c['a']} | {c['b']} | {c['diff']} [{c['lo']}, {c['hi']}] | {c['p']} | {c['p_holm']} |")
        md += ["", "By kind of held-out experiment (difference [95% interval], p):", ""]
        for c in contrasts:
            if c["metric"] == "mae" and c["tested_on"] == s and c["scope"] != "all" and ("Opus" in c["a_name"] or "untrained" in c["b_name"]) and "only" not in c["a_name"]:
                md.append(f"- {c['group_name']} ({c['n']}): {c['a_name']} minus {c['b_name']}: {c['diff']} [{c['lo']}, {c['hi']}], p {c['p']}")
        md.append("")
    (RES / "summary_v2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
