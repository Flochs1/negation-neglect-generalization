"""Round 2, third set of Opus runs (PF_MODEL=haiku: the same for Haiku 5.5): error against the number and kind of results in the prompt (opus_eval.py more).
Same held-out experiments in every column of a row; paired differences with bootstrap intervals and a sign-flip
permutation p.   PF_ROUND=v2 uv run python context_v2.py
"""

import json
import os

import numpy as np

os.environ["PF_ROUND"] = "v2"
import opus_eval as o  # noqa: E402
import score_v2 as s  # noqa: E402

ARMS = {"reason": "0", "ctx_reason": "30 out", "c90": "90 out", "c300": "300 out", "in5": "5 in", "in5_300": "300 out + 5 in"}
NAME = {"gabe_in": "Gabriel, in family", "gabe_out": "Gabriel, out of family", "em_in": "makiba11, in family, 5 or more trained in the family",
        "em_in_few": "makiba11, in family, 1 to 4 trained in the family (so '5 in' = all of them)", "em_out": "makiba11, out of family"}
PAIRS = [("ctx_reason", "reason"), ("c90", "ctx_reason"), ("c300", "c90"), ("c300", "reason"), ("in5", "reason"), ("in5", "c300"),
         ("in5_300", "c300"), ("in5_300", "in5")]  # fmt: skip
rng = np.random.default_rng(0)


def err(arm: str, rs: list) -> np.ndarray | None:
    """Absolute error per experiment (mean of its numbers); None if a reply is missing."""
    out = []
    for r in rs:
        f = o.OUT / arm / f"{r['id']}.json"
        if not f.exists():
            return None
        p = json.loads(f.read_text())["pred"]
        out.append(np.mean([abs(p[k] - v) for k, v in r["actual"].items()]))
    return np.array(out)


rows = []
n_fam = lambda r: sum(o.EX[i]["family"] == r["family"] for i in o.ORDER[r["source"]])  # noqa: E731
ALL = {g: [r for r in o.TEST if r["source"] == g.split("_")[0] and r["stratum"].startswith("in_") == g.endswith("_in")] for g in ("gabe_in", "em_in", "gabe_out", "em_out")}
ALL["em_in_few"] = [r for r in ALL["em_in"] if n_fam(r) < 5]
ALL["em_in"] = [r for r in ALL["em_in"] if n_fam(r) >= 5]
ALL.update({f"{w}_all": [r for r in o.TEST if r["source"] == w] for w in ("gabe", "em")})  # 0/30/90/300 never hold the own family
NAME.update({"gabe_all": "Gabriel, all held out", "em_all": "makiba11, all held out"})
print("model:", o.MODEL)
for g, rs in ALL.items():
    E = {a: e for a in ARMS if (e := err(a, rs)) is not None}
    base = np.mean([np.mean([abs(np.mean([t["actual"][k] for t in s.TRAIN[r["source"]]]) - v) for k, v in r["actual"].items()]) for r in rs])
    print(f"\n{NAME[g]}: {len(rs)} experiments (always the training mean: {base:.1f})")
    print("  " + " | ".join(f"{ARMS[a]}: {E[a].mean():.1f}" for a in E))
    for a, b in PAIRS:
        if a in E and b in E:
            d = E[a] - E[b]
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            pv = (np.abs((d * rng.choice((-1.0, 1.0), (10000, len(d)))).mean(1)) >= abs(d.mean()) - 1e-12).mean()
            print(f"  {ARMS[a]} minus {ARMS[b]}: {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] p {pv:.4f}")
            rows.append({"group": g, "n": len(rs), "a": a, "b": b, "diff": round(float(d.mean()), 2), "lo": round(float(np.quantile(bs, .025)), 2),
                         "hi": round(float(np.quantile(bs, .975)), 2), "p": round(float(pv), 4)})  # fmt: skip
    rows.append({"group": g, "n": len(rs), "mean": round(float(base), 2), **{a: round(float(E[a].mean()), 2) for a in E}})
(s.RES / f"context_v2_all{'_haiku' if o.HAIKU else ''}.json").write_text(json.dumps(rows, indent=1))
