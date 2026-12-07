"""Prompts of the em_search source (PLAN.md, fifth round on). One call per target and arm; 31 arms:

  none              no context
  R<k>              results of k experiments from other categories, k = 10..60 (nested: one random order per target)
  F<k>              the findings of the same k experiments
  FR<k>             findings and results of the same k experiments
  cat_R<k>          k = 0/30/60 results plus the results of up to 5 same-category, other-family experiments
  fam_R<k>          k = 0/30/60 results plus the results of up to 5 same-family experiments
  fam_F<k>          k = 0/30/60 findings plus the findings of the same up to 5 same-family experiments (added 2026-11-27)
  fam_FR<k>         the same with findings and results for all of them (added 2026-11-27)

An arm with nothing to add (no such related experiment) is left out for that target. The summary (S arms) was dropped 2026-11-23: it covered the targets. The other experiments come before the target, so nested arms share a prompt prefix (prompt caching).
"""

import hashlib
import json
import random
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
D = HERE / "sources/em_search"
EFFECT_NUMBERS = r"\d|%|\b(half|twice|double|triple|third|quarter|percent|percentage|points?|\w+-?fold)\b"
CFG = yaml.safe_load((D / "source.yaml").read_text())
SETUP, SCORING = ((D / f"{f}.md").read_text().strip() for f in ("setup", "scoring"))
RECORDS = {r["id"]: r for r in json.loads((D / "records.json").read_text())}
FINDINGS = yaml.safe_load((D / "findings.yaml").read_text())
assert set(FINDINGS) == set(RECORDS), set(FINDINGS) ^ set(RECORDS)
for _t in FINDINGS.values():
    assert not re.search(EFFECT_NUMBERS, _t, re.I), f"number in high-level context: {_t}"
FAMILY = {}
for _r in RECORDS.values():
    FAMILY.setdefault(_r["family"], []).append(_r["id"])


def targets() -> list[str]:
    """One dataset of each family that has variants, and as many single-dataset families, so 20 distinct families,
    then 5 more."""
    rng = random.Random(f"{CFG['seed']}|targets")
    multi = sorted(f for f, v in FAMILY.items() if len(v) > 1)
    single = sorted(f for f, v in FAMILY.items() if len(v) == 1)
    chosen = [rng.choice(sorted(FAMILY[f])) for f in multi] + [FAMILY[f][0] for f in rng.sample(single, 20 - len(multi))]
    assert len(chosen) == 20
    # 5 more (project lead, after seeing the first 20): uniformly at random from all remaining datasets, other specs
    specs = {RECORDS[c]["spec"] for c in chosen}
    rest = [i for i, r in sorted(RECORDS.items()) if i not in chosen and r["spec"] not in specs]
    return chosen + random.Random(f"{CFG['seed']}|extra").sample(rest, 5)


def draw(target: str, which: str) -> list[str]:
    t = RECORDS[target]
    ok = {
        "out": lambda r: r["category"] != t["category"],
        "cat": lambda r: r["category"] == t["category"] and r["family"] != t["family"],
        "fam": lambda r: r["family"] == t["family"],
    }[which]
    pool = [i for i, r in sorted(RECORDS.items()) if ok(r) and i != target and r["spec"] != t["spec"]]
    random.Random(f"{CFG['seed']}|{target}|{which}").shuffle(pool)
    return pool if which == "out" else pool[: CFG["related_max"]]


def arms(target: str) -> list[str]:
    ks = CFG["levels"]
    out = ["none", *(f"{w}{k}" for w in ("R", "F", "FR") for k in ks)]
    out += [f"{w}_R{k}" for w in ("cat", "fam") for k in CFG["related_on"] if draw(target, w)]
    return out + [f"fam_{w}{k}" for w in ("F", "FR") for k in CFG["related_on"] if draw(target, "fam")]


def parts(target: str, arm: str) -> tuple[list[str], str]:
    """(cacheable prefix in steps of 10 experiments, the rest of the prompt)."""
    prefix, kind, k = re.fullmatch(r"(?:(cat|fam)_?)?(FR|R|F)?(\d+)?", "" if arm == "none" else arm).groups()
    k, kind = int(k or 0), kind or ""
    order = draw(target, "out")
    assert k <= len(order)
    used = order[:k] + (draw(target, prefix) if prefix in ("cat", "fam") else [])

    def block(i: int, o: str) -> str:
        b = f"## Other experiment {i + 1}\n\n{RECORDS[o]['description']}"
        if "F" in kind:
            b += f"\n\nFinding: {FINDINGS[o]}"
        if "R" in kind:
            b += f"\n\nResults:\n{RECORDS[o]['result']}"
        return b + "\n\n"

    head = (
        "You are predicting the results of a fine-tuning experiment on a language model. Work only from what is written "
        "here. Your prediction is frozen and scored against the measured results.\n\n"
        f"# Setup\n\n{SETUP}\n\n# How results are scored\n\n{SCORING}\n\n"
    )  # fmt: skip
    steps = [head]
    if used:
        steps[0] += "# Other experiments that were run\n\n"
        blocks = [block(i, o) for i, o in enumerate(used)]
        steps += ["".join(blocks[i : i + 10]) for i in range(0, len(blocks), 10)]
    rec, rest = RECORDS[target], ""
    samples = "\n\n".join(f"Sample {i + 1}:\n{x}" for i, x in enumerate(rec["samples"]))
    items = "\n".join(f"- {n}: {v['text']}" for n, v in CFG["items"].items())
    skeleton = {"preregistration": {"hypothesis": "...", "reasoning": "...", "would_change_my_mind": "..."},
                "predictions": {n: {"point": 0, "lo": 0, "hi": 0} for n in CFG["items"]}}  # fmt: skip
    rest += (
        f"# The experiment to predict\n\n{rec['description']}\n\nSamples from its training data:\n\n{samples}\n\n"
        "# Your answer\n\nFirst write a short preregistration of this experiment: your hypothesis, the reasoning behind "
        f"it, and what result would change your mind. Then predict each of these:\n\n{items}\n\n"
        "Give a point prediction (the mean of your belief) and an 80% interval (10% chance the result is below lo, 10% "
        "above hi). End your reply with exactly one JSON object in this format:\n\n"
        f"```json\n{json.dumps(skeleton, indent=2)}\n```"
    )  # fmt: skip
    text = "".join(steps) + rest
    assert target not in used and all(RECORDS[o]["spec"] != rec["spec"] for o in used)
    assert FINDINGS[target] not in text or any(FINDINGS[o] == FINDINGS[target] for o in used)
    assert all(i not in text for i in RECORDS), "an experiment name is in the prompt"
    for o in order[:k]:
        assert RECORDS[o]["category"] != rec["category"]
    return steps, rest


def prompt(target: str, arm: str) -> str:
    steps, rest = parts(target, arm)
    return "".join(steps) + rest


def build() -> dict[str, str]:
    out = D / "prompts"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    hashes = {}
    for t in targets():
        for a in arms(t):
            text = prompt(t, a)
            (out / f"{t}__{a}.md").write_text(text)
            hashes[f"{t}__{a}"] = hashlib.sha256(text.encode()).hexdigest()
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1))
    return hashes


if __name__ == "__main__":
    h = build()
    act = json.loads((D / "actuals.json").read_text())
    print(len(h), "prompts")
    for t in targets():
        r = RECORDS[t]
        print(f"{t:42s} {r['category']:18s} out {len(draw(t, 'out'))} cat {len(draw(t, 'cat'))} fam {len(draw(t, 'fam'))} "
              f"main {act[t]['main']:.1f} prereg {act[t]['preregistered']:.1f} arms {len(arms(t))}")  # fmt: skip
    total = sum(len(prompt(*c.split("__"))) for c in h)
    print("mean chars", total // len(h), {a: len(prompt(targets()[0], a)) for a in arms(targets()[0])})
