"""Scores results/gabe/<model>/<target>__<arm>.json against sources/gabe/actuals.json: the significance matrix.

    uv run --with scipy python experiments/prediction_v2/score_gabe.py

Error = |point - measured| in percentage points, per target. A contrast a -> b is the paired per-target difference of
errors; p from a sign-flip permutation test (20,000 flips), 95% interval from a bootstrap over targets.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_gabe import targets  # noqa: E402

ACT = json.loads((HERE / "sources/gabe/actuals.json").read_text())
ITEMS = ("yes", "free")
T = targets()
D = defaultdict(dict)
for f in (HERE / "results/gabe").glob("*/*__*.json"):
    t, a = f.stem.split("__")
    D[f.parent.name, a][t] = json.loads(f.read_text())["answer"]["predictions"]
MODELS = [m for m in ("opus", "sol", "luna", "flash") if (m, "none") in D]
rng = np.random.default_rng(0)


def err(m, a, t, i):
    return abs(D[m, a][t][i]["point"] - ACT[t][i])


def test(m, a, b, i):
    ts = [t for t in T if t in D[m, a] and t in D[m, b]]
    d = np.array([err(m, b, t, i) - err(m, a, t, i) for t in ts])
    flips = (rng.choice([-1, 1], (20000, len(d))) * d).mean(1)
    bs = rng.choice(d, (10000, len(d))).mean(1)
    p = (np.abs(flips) >= abs(d.mean()) - 1e-12).mean()
    return len(ts), np.mean([err(m, a, t, i) for t in ts]), np.mean([err(m, b, t, i) for t in ts]), p, np.percentile(bs, [2.5, 97.5])


Q = [("A. outside vs nothing", [("none", f"{w}{k}") for w in ("R", "F", "FR") for k in (30, 60, 90)]),
     ("B. family vs nothing", [("none", f"{f}_{w}0") for f in ("twin", "line", "claim") for w in ("R", "F", "FR")]),
     ("C. outside on top of twins", [(f"twin_{w}0", f"twin_{w}{k}") for w in ("R", "F", "FR") for k in (30, 60, 90)]),
     ("D. findings on top of results", [(f"{p}R{k}", f"{p}FR{k}") for p, k in (("", 30), ("", 60), ("", 90), ("twin_", 0), ("line_", 0), ("claim_", 0), ("twin_", 90))]),
     ("E. results on top of findings", [(f"{p}F{k}", f"{p}FR{k}") for p, k in (("", 30), ("", 60), ("", 90), ("twin_", 0), ("line_", 0), ("claim_", 0), ("twin_", 90))])]  # fmt: skip

if __name__ == "__main__":
    print(len(T), "targets; models", MODELS)
    print("\nMAE per arm (yes / free):")
    arms = sorted({a for _, a in D}, key=lambda a: (a.split("_")[0] if "_" in a else "", a))
    for m in MODELS:
        print(m, " ".join(f"{a}:{np.mean([err(m, a, t, 'yes') for t in D[m, a]]):.1f}/{np.mean([err(m, a, t, 'free') for t in D[m, a]]):.1f}" for a in arms if (m, a) in D))
    for name, pairs in Q:
        print(f"\n## {name}  (MAE before>after, p; * p<0.05)")
        for a, b in pairs:
            cells = []
            for m in MODELS:
                for i in ITEMS:
                    if (m, a) not in D or (m, b) not in D:
                        cells.append(f"{m[:2]}{i[0]} --")
                        continue
                    n, ea, eb, p, _ = test(m, a, b, i)
                    cells.append(f"{m[:2]}{i[0]} {ea:4.1f}>{eb:4.1f} p{p:.3f}{'*' if p < 0.05 else ' '}{'' if n == len(T) else f'(n{n})'}")
            print(f"{a:9}->{b:10} | " + " | ".join(cells))
