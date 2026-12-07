"""Round 2: two passes against four, same runs, same held-out experiments.  uv run python passes_v2.py"""

import numpy as np

import score_v2 as s

P = s.load()
rng = np.random.default_rng(0)
for s_ in s.WHO:
    rs = s.TEST[s_]
    a = np.array([list(r["actual"].values()) for r in rs], float)
    print(f"\n{s.WHO[s_]}'s {len(rs)} held-out experiments (mean absolute error; rank correlation; unreadable)")
    for m, name in s.MODEL.items():
        for which in (s_, "both"):
            k2, k4 = f"{m}__{which}__full__e2", f"{m}__{which}__full__e4"
            if k4 not in P:
                print(f"  {name}, trained on {which}: pass 4 not finished")
                continue
            p2, p4 = s.arr(P, k2, rs, s_), s.arr(P, k4, rs, s_)
            d = (np.abs(p4 - a) - np.abs(p2 - a)).mean(1)
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            pv = (np.abs((d * rng.choice((-1.0, 1.0), (10000, len(d)))).mean(1)) >= abs(d.mean()) - 1e-12).mean()
            bad = [sum(P[k].get(r["id"]) is None for r in rs) for k in (k2, k4)]
            line = f"  {name}, trained on {which}: {np.abs(p2 - a).mean():.1f} -> {np.abs(p4 - a).mean():.1f}  diff {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] p {pv:.4f}; rank {s.rank(p2, a):.2f} -> {s.rank(p4, a):.2f}; unreadable {bad[0]} -> {bad[1]}"
            for st in dict.fromkeys(r["stratum"] for r in rs):
                i = [j for j, r in enumerate(rs) if r["stratum"] == st]
                line += f"; {st} {np.abs(p2 - a)[i].mean():.1f} -> {np.abs(p4 - a)[i].mean():.1f}"
            print(line)
