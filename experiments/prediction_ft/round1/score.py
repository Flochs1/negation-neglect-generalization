"""Score the held-out predictions of train_eval.py. Plain arithmetic, no model call.

    python experiments/prediction_ft/round1/score.py

Error of one prediction = mean absolute error over the experiment's two numbers, in points (0-100 scale). Compared on
the same held-out experiments: each fine-tuned state against the same model untrained (paired; mean difference with a
bootstrap 95% interval over experiments, and a sign-flip permutation p), and against always answering the training
experiments' mean (a predictor that knows nothing about the experiment). A reply with two numbers under wrong labels is read by position; a reply that
cannot be read counts as 50 for each number and is counted.

Writes results/scores_<kind>.csv (one row per model state and group of held-out experiments) and
results/summary_<kind>.md; kind = preds (greedy answers) or preds_sampled (median of 8 sampled answers, reread.py).
"""

import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent.parent  # experiments/prediction_ft (scripts of round 1 live in round1/)
RES = HERE / "results"
EX = {r["id"]: r for r in map(json.loads, (HERE / "data/examples.jsonl").read_text().splitlines())}
TEST = [r for r in EX.values() if r["split"] == "test"]
GROUPS = {
    "gabe all": lambda r: r["source"] == "gabe",
    "gabe in_claim": lambda r: r["stratum"] == "in_claim",
    "gabe ood_claim": lambda r: r["stratum"] == "ood_claim",
    "em all": lambda r: r["source"] == "em",
    "em in_lineage": lambda r: r["stratum"] == "in_lineage",
    "em ood_lineage": lambda r: r["stratum"] == "ood_lineage",
    "em ood_category": lambda r: r["stratum"] == "ood_category",
}
RNG = random.Random(0)


def err(pred: dict | None, actual: dict) -> float:
    return mean(abs((pred[k] if pred else 50.0) - v) for k, v in actual.items())


def by_position(raw, actual: dict) -> dict | None:
    """A reply with the wrong labels (a model trained on one collaborator's experiments often answers the other's with
    the labels it was trained on): its first two numbers, in order. Anything else stays unreadable."""
    if not isinstance(raw, str):
        return None
    nums = re.findall(r":\s*(-?\d+(?:\.\d+)?)\s*[,}]", raw)
    return {k: min(100.0, max(0.0, float(v))) for k, v in zip(actual, nums)} if len(nums) == 2 else None


def spearman(a: list[float], b: list[float]) -> float:
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else float("nan")


def paired(d: list[float]) -> tuple[float, float, float, float]:
    """Mean of the differences, bootstrap 95% interval, two-sided sign-flip p."""
    m, n = mean(d), len(d)
    boots = sorted(mean(RNG.choices(d, k=n)) for _ in range(4000))
    flips = sum(abs(mean(x * RNG.choice((-1, 1)) for x in d)) >= abs(m) - 1e-12 for _ in range(4000))
    return m, boots[100], boots[3899], (flips + 1) / 4001


def train_mean(source: str, which: str, size: str) -> dict:
    """The mean outcome of the training experiments of this source (the model's own training set where it has any of
    this source, otherwise the source's full training set)."""
    rows = [r for r in EX.values() if r["split"] == "train" and r["source"] == source]
    own = [r for r in rows if size == "full" or r["half"]] if which in (source, "both") else rows
    return {k: mean(r["actual"][k] for r in own) for k in own[0]["actual"]}


def main(kind: str = "preds") -> None:
    preds = {}
    for f in sorted((RES / kind).glob("*.json")):
        preds[f.stem] = {x["id"]: x["pred"] or by_position(x["raw"], EX[x["id"]]["actual"]) for x in json.loads(f.read_text())}
    rows = []
    for state, p in preds.items():
        model, *rest = state.split("__")
        which, size, epoch = (rest + ["", ""])[:3] if rest[0] != "base" else ("none", "", "e0")
        base = preds.get(f"{model}__base")
        for g, ok in GROUPS.items():
            rs = [r for r in TEST if ok(r)]
            e = [err(p[r["id"]], r["actual"]) for r in rs]
            src = rs[0]["source"]
            const = train_mean(src, which if which != "none" else src, size or "full")
            e_const = [err(const, r["actual"]) for r in rs]
            row = {"model": model, "trained_on": which, "size": size, "epoch": int(epoch[1:]), "group": g, "n": len(rs),
                   "unreadable": sum(p[r["id"]] is None for r in rs), "mae": mean(e), "mae_train_mean": mean(e_const)}  # fmt: skip
            for k in rs[0]["actual"]:
                row[f"spearman_{'a' if k in ('yes', 'main') else 'b'}"] = spearman(
                    [(p[r["id"]] or {k: 50.0})[k] for r in rs], [r["actual"][k] for r in rs])  # fmt: skip
            if base and which != "none":
                eb = [err(base[r["id"]], r["actual"]) for r in rs]
                row["mae_untrained"] = mean(eb)
                row["diff_vs_untrained"], row["lo"], row["hi"], row["p"] = paired([a - b for a, b in zip(e, eb)])
            row["diff_vs_train_mean"], row["lo_tm"], row["hi_tm"], row["p_tm"] = paired([a - b for a, b in zip(e, e_const)])
            rows.append(row)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (RES / f"scores_{kind}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["trained_on"], r["size"], r["epoch"])][r["group"]] = r
    out = ["# Held-out prediction error (mean absolute error in points; lower is better)", "",
           f"{len(TEST)} held-out experiments: " + ", ".join(f"{g} {sum(ok(r) for r in TEST)}" for g, ok in GROUPS.items()) + ".",
           "In brackets: difference to the same model untrained; * = the 95% bootstrap interval of the paired difference "
           "excludes 0 (not corrected for the number of comparisons). 'train mean' = always answering the mean of the "
           "training experiments.", ""]  # fmt: skip
    for model in sorted({k[0] for k in by}):
        out += [f"## {model}", "", "| trained on | size | epochs | " + " | ".join(GROUPS) + " |", "|---|---|---|" + "---|" * len(GROUPS)]
        for key in sorted((k for k in by if k[0] == model), key=lambda k: (k[1] != "none", k[1], k[2], k[3])):
            cells = []
            for g in GROUPS:
                r = by[key].get(g)
                if not r:
                    cells.append("")
                elif "diff_vs_untrained" in r:
                    star = "*" if r["lo"] > 0 or r["hi"] < 0 else ""
                    cells.append(f"{r['mae']:.1f} ({r['diff_vs_untrained']:+.1f}{star})")
                else:
                    cells.append(f"{r['mae']:.1f}")
            out.append(f"| {key[1]} | {key[2]} | {key[3]} | " + " | ".join(cells) + " |")
        tm = by[(model, "none", "", 0)]
        out += ["| train mean (full) | | | " + " | ".join(f"{tm[g]['mae_train_mean']:.1f}" for g in GROUPS) + " |", ""]
    unread = sum(r["unreadable"] for r in rows if r["group"] in ("gabe all", "em all"))
    out.append(f"Unreadable replies over all states: {unread}.")
    (RES / f"summary_{kind}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])  # preds (greedy answers, the default) or preds_sampled (median of 8 sampled answers)
